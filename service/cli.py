"""The ``story-engine`` command: control the installed service.

Layout of an installation (``$STORY_ENGINE_HOME``, default ``~/.story-engine``)::

    app/<version>/   released code      app/current -> app/<version>
    .venv*/          Python environments shared by all versions
    models/          model weights      vendor/  MiniMax-H3 runtime sources
    logs/            story-engine.log (operations), launchd.log
    bin/story-engine the CLI wrapper (linked from ~/.local/bin)
    config.json      optional {"host": "127.0.0.1", "port": 8000}
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Run as a script, sys.path[0] is service/; make the repo root importable instead.
if sys.path and Path(sys.path[0]).resolve() == ROOT / "service":
    sys.path[0] = str(ROOT)

from generators.common import DATA_DIR  # noqa: E402
from service import version  # noqa: E402

REPO = "edgarberlinck/story-engine"
LABEL = "io.github.edgarberlinck.story-engine"
HOME = DATA_DIR
APP_DIR = HOME / "app"
CURRENT = APP_DIR / "current"
BIN = HOME / "bin" / "story-engine"
USER_BIN = Path.home() / ".local" / "bin" / "story-engine"
# man finds pages in ../share/man of each PATH directory, so this follows ~/.local/bin.
USER_MAN = Path.home() / ".local" / "share" / "man" / "man1" / "story-engine.1"
LOG_DIR = HOME / "logs"
LOG_FILE = LOG_DIR / "story-engine.log"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
VENV_PYTHON = HOME / ".venv" / "bin" / "python"
KEEP_VERSIONS = 2
SERVICE_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def fail(message: str) -> None:
    raise SystemExit(f"story-engine: {message}")


# --- configuration ---------------------------------------------------------

def config() -> dict:
    path = HOME / "config.json"
    values = {"host": "127.0.0.1", "port": 8000}
    if path.is_file():
        values.update(json.loads(path.read_text()))
    return values


def service_url() -> str:
    cfg = config()
    return f"http://{cfg['host']}:{cfg['port']}"


def installed() -> bool:
    return ROOT.parent == APP_DIR.resolve() or ROOT.parent == APP_DIR


def installed_version() -> str | None:
    if not CURRENT.is_symlink():
        return None
    path = CURRENT.resolve() / "VERSION"
    return path.read_text().strip() if path.is_file() else None


def require_installed() -> None:
    if not PLIST.is_file():
        fail(f"the service is not installed (no {PLIST}). Run install.sh first.")


# --- launchd ---------------------------------------------------------------

def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(*args, check: bool = False) -> subprocess.CompletedProcess:
    result = subprocess.run(["launchctl", *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        fail(f"launchctl {' '.join(args)} failed: {(result.stderr or result.stdout).strip()}")
    return result


def launchd_state() -> dict:
    result = _launchctl("print", f"{_domain()}/{LABEL}")
    if result.returncode != 0:
        return {"loaded": False}
    state = {"loaded": True}
    for line in result.stdout.splitlines():
        key, _, value = line.strip().partition(" = ")
        if key in ("state", "pid", "last exit code") and key not in state:
            state[key] = value
    return state


def plist_xml() -> str:
    def string(value) -> str:
        text = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return f"<string>{text}</string>"

    program = [VENV_PYTHON, CURRENT / "service" / "cli.py", "serve"]
    env = {
        "STORY_ENGINE_HOME": HOME,
        "PATH": SERVICE_PATH,
        "PYTHONUNBUFFERED": "1",
    }
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">',
        '<plist version="1.0">',
        "<dict>",
        f"  <key>Label</key>{string(LABEL)}",
        "  <key>ProgramArguments</key>",
        "  <array>",
        *(f"    {string(arg)}" for arg in program),
        "  </array>",
        "  <key>EnvironmentVariables</key>",
        "  <dict>",
        *(f"    <key>{key}</key>{string(value)}" for key, value in env.items()),
        "  </dict>",
        f"  <key>WorkingDirectory</key>{string(HOME)}",
        "  <key>RunAtLoad</key><true/>",
        "  <key>KeepAlive</key><true/>",
        "  <key>ThrottleInterval</key><integer>10</integer>",
        f"  <key>ProcessType</key>{string('Interactive')}",
        f"  <key>StandardOutPath</key>{string(LOG_DIR / 'launchd.log')}",
        f"  <key>StandardErrorPath</key>{string(LOG_DIR / 'launchd.log')}",
        "</dict>",
        "</plist>",
        "",
    ]
    return "\n".join(lines)


def write_plist() -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    content = plist_xml()
    if PLIST.is_file() and PLIST.read_text() == content:
        return False
    PLIST.write_text(content)
    return True


def health(timeout: float = 2) -> dict | None:
    try:
        with urllib.request.urlopen(f"{service_url()}/health", timeout=timeout) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def wait_for_health(seconds: float = 30) -> dict | None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        info = health(timeout=1)
        if info:
            return info
        time.sleep(0.5)
    return None


def start_service(quiet: bool = False) -> None:
    require_installed()
    if launchd_state()["loaded"]:
        _launchctl("kickstart", f"{_domain()}/{LABEL}", check=True)
    else:
        _launchctl("bootstrap", _domain(), str(PLIST), check=True)
    _report_started(quiet)


def stop_service() -> bool:
    if not launchd_state()["loaded"]:
        return False
    _launchctl("bootout", f"{_domain()}/{LABEL}", check=True)
    deadline = time.monotonic() + 15
    while launchd_state()["loaded"] and time.monotonic() < deadline:
        time.sleep(0.3)
    return True


def restart_service(quiet: bool = False) -> None:
    require_installed()
    if launchd_state()["loaded"]:
        _launchctl("kickstart", "-k", f"{_domain()}/{LABEL}", check=True)
        time.sleep(1)
    else:
        _launchctl("bootstrap", _domain(), str(PLIST), check=True)
    _report_started(quiet)


def _report_started(quiet: bool) -> None:
    info = wait_for_health()
    if info is None:
        fail(f"the service did not answer on {service_url()}. See `story-engine log`.")
    if not quiet:
        print(f"Story Engine {info.get('version')} running on {service_url()}")


def _busy() -> str | None:
    info = health()
    jobs = (info or {}).get("jobs") or {}
    if jobs.get("running") or jobs.get("queued"):
        running = jobs.get("running") or {}
        return f"{running.get('operation', 'a job')} running, {jobs.get('queued', 0)} queued"
    return None


# --- commands ----------------------------------------------------------------

def cmd_status(args) -> None:
    state = launchd_state()
    info = health()
    print(f"Story Engine {installed_version() or version()}")
    if not PLIST.is_file():
        print("service:  not installed")
    elif not state["loaded"]:
        print("service:  stopped (starts again at login, or run `story-engine start`)")
    else:
        pid = state.get("pid")
        print(f"service:  {state.get('state', 'loaded')}" + (f" (pid {pid})" if pid else ""))
    if info:
        print(f"api:      {service_url()} ok (version {info.get('version')})")
        jobs = info.get("jobs") or {}
        running = jobs.get("running")
        if running:
            print(
                f"job:      {running['operation']} {running['job_id']} "
                f"stage={running.get('stage')} {running.get('elapsed_seconds')}s"
            )
        else:
            print("job:      idle")
        print(f"queued:   {jobs.get('queued', 0)}")
    else:
        print(f"api:      {service_url()} not responding")
    print(f"home:     {HOME}")
    print(f"log:      {LOG_FILE}")
    if info is None and state["loaded"]:
        raise SystemExit(1)


def cmd_start(args) -> None:
    start_service()


def cmd_stop(args) -> None:
    require_installed()
    busy = _busy()
    if busy and not args.force:
        fail(f"busy ({busy}). Use --force to stop anyway.")
    print("Stopped" if stop_service() else "Already stopped")


def cmd_restart(args) -> None:
    busy = _busy()
    if busy and not args.force:
        fail(f"busy ({busy}). Use --force to restart anyway.")
    restart_service()


def _tail(path: Path, count: int) -> list[str]:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        block, data = 8192, b""
        while size > 0 and data.count(b"\n") <= count:
            step = min(block, size)
            size -= step
            handle.seek(size)
            data = handle.read(step) + data
    return data.decode(errors="replace").splitlines()[-count:]


def cmd_log(args) -> None:
    path = LOG_FILE
    if not path.exists() and not args.watch:
        fail(f"no log yet at {path}")
    if path.exists() and args.lines > 0:
        for line in _tail(path, args.lines):
            print(line)
    if not args.watch:
        return
    sys.stdout.flush()
    handle, inode, first = None, None, True
    try:
        while True:
            if handle is None and path.exists():
                handle = path.open("r", errors="replace")
                inode = os.fstat(handle.fileno()).st_ino
                if first:
                    handle.seek(0, os.SEEK_END)
                first = False
            if handle is None:
                time.sleep(0.5)
                continue
            line = handle.readline()
            if line:
                sys.stdout.write(line)
                sys.stdout.flush()
                continue
            try:
                stat = path.stat()
            except FileNotFoundError:
                stat = None
            if stat is None or stat.st_ino != inode or stat.st_size < handle.tell():
                handle.close()
                handle = None
                first = False  # a rotated or new file is read from the start
                continue
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass


def build_models_ui() -> Path:
    """Compile the Rust model manager into <code>/bin/models-ui (once per version)."""
    binary = ROOT / "bin" / "models-ui"
    if binary.is_file():
        return binary
    cargo = shutil.which("cargo") or next(
        (str(path) for path in (Path.home() / ".cargo/bin/cargo", Path("/opt/homebrew/bin/cargo"))
         if path.is_file()),
        None,
    )
    if cargo is None:
        fail("Rust is required to build the model manager: brew install rust")
    print("Building the model manager (models-ui)", flush=True)
    # A shared target dir makes rebuilds after updates incremental.
    target = HOME / ".cache" / "models-ui-target" if installed() else ROOT / "dev" / "models-ui" / "target"
    subprocess.run(
        [cargo, "build", "--quiet", "--release", "--locked",
         "--manifest-path", str(ROOT / "dev" / "models-ui" / "Cargo.toml")],
        env=dict(os.environ, CARGO_TARGET_DIR=str(target)), check=True,
    )
    binary.parent.mkdir(exist_ok=True)
    shutil.copy2(target / "release" / "models-ui", binary)
    return binary


def cmd_models(args) -> None:
    command = [str(build_models_ui()), str(ROOT), *args.extra]
    env = dict(os.environ, STORY_ENGINE_HOME=str(HOME))
    hf = Path(sys.executable).parent / "hf"
    if hf.is_file():
        env.setdefault("HF_BIN", str(hf))
    os.execvpe(command[0], command, env)


def cmd_serve(args) -> None:
    from api import server

    cfg = config()
    server.main([
        "--host", str(args.host or cfg["host"]),
        "--port", str(args.port or cfg["port"]),
        "--log-file", str(args.log_file or LOG_FILE),
    ])


def cmd_mcp(args) -> None:
    os.environ.setdefault("STORY_ENGINE_URL", service_url())
    import logging

    logging.getLogger("httpx").setLevel(logging.WARNING)
    from api.mcp_server import run_stdio

    run_stdio()


# --- versions and updates ----------------------------------------------------

def parse_version(text: str) -> tuple[int, int, int, bool]:
    """Semver core as a sortable tuple; a pre-release sorts before its release."""
    core, _, pre = text.strip().lstrip("v").partition("-")
    parts = (core.split(".") + ["0", "0"])[:3]
    return (*(int(part) for part in parts), not pre)


def _github(path: str) -> dict:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/{path}",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "story-engine"},
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            fail("no release published yet")
        fail(f"GitHub API error {exc.code}: {exc.reason}")
    except OSError as exc:
        fail(f"could not reach GitHub: {exc}")


def _download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "story-engine"})
    with urllib.request.urlopen(request, timeout=60) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out)


def source_url(release_version: str) -> str:
    return f"https://github.com/{REPO}/archive/refs/tags/v{release_version}.tar.gz"


def extract_release(tarball: Path, release_version: str) -> Path:
    """Unpack a source tarball into app/<version>, stamp its version, return it."""
    target = APP_DIR / release_version
    APP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=APP_DIR) as tmp:
        with tarfile.open(tarball) as archive:
            archive.extractall(tmp, filter="data")
        entries = list(Path(tmp).iterdir())
        unpacked = entries[0] if len(entries) == 1 else Path(tmp)
        if not (unpacked / "service" / "cli.py").is_file():
            fail(f"{tarball.name} is not a Story Engine source archive")
        (unpacked / "VERSION").write_text(release_version + "\n")
        if target.exists():
            shutil.rmtree(target)
        unpacked.rename(target)
    return target


def cmd_update(args) -> None:
    current = installed_version() or version()
    wanted = args.version.lstrip("v") if args.version else None
    release = _github(f"releases/tags/v{wanted}" if wanted else "releases/latest")
    latest = release["tag_name"].lstrip("v")
    newer = parse_version(latest) > parse_version(current)
    if args.check or (not newer and not args.version and not args.force):
        if newer:
            print(f"Update available: {current} -> {latest}. Run `story-engine update`.")
        else:
            print(f"Story Engine {current} is up to date (latest release: {latest}).")
        return
    busy = _busy()
    if busy and not args.force:
        fail(f"busy ({busy}). Try again later or use --force.")

    print(f"Updating Story Engine {current} -> {latest}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tarball = Path(tmp) / f"story-engine-{latest}.tar.gz"
        try:
            _download(source_url(latest), tarball)
        except OSError as exc:
            fail(f"could not download {source_url(latest)}: {exc}")
        target = extract_release(tarball, latest)
    env = dict(os.environ, STORY_ENGINE_HOME=str(HOME))
    result = subprocess.run(
        [str(VENV_PYTHON), str(target / "service" / "cli.py"), "setup", "--activate"], env=env
    )
    if result.returncode != 0:
        fail(f"setup of {latest} failed; still running {current}")


# --- setup -------------------------------------------------------------------

WRAPPER = """#!/bin/sh
# Story Engine CLI (generated by `story-engine setup`).
export STORY_ENGINE_HOME="{home}"
exec "{python}" "{cli}" "$@"
"""


def _write_wrapper() -> None:
    BIN.parent.mkdir(parents=True, exist_ok=True)
    BIN.write_text(WRAPPER.format(home=HOME, python=VENV_PYTHON, cli=CURRENT / "service" / "cli.py"))
    BIN.chmod(0o755)
    if USER_BIN.is_symlink() or not USER_BIN.exists():
        USER_BIN.parent.mkdir(parents=True, exist_ok=True)
        USER_BIN.unlink(missing_ok=True)
        USER_BIN.symlink_to(BIN)
    else:
        print(f"warning: {USER_BIN} exists and is not a link; not replacing it")
    if USER_MAN.is_symlink() or not USER_MAN.exists():
        USER_MAN.parent.mkdir(parents=True, exist_ok=True)
        USER_MAN.unlink(missing_ok=True)
        USER_MAN.symlink_to(CURRENT / "docs" / "story-engine.1")
    path_dirs = os.environ.get("PATH", "").split(os.pathsep)
    if str(USER_BIN.parent) not in path_dirs:
        print(
            f"note: add {USER_BIN.parent} to your PATH, e.g.\n"
            f"  echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.zshrc"
        )


def _activate() -> None:
    link = APP_DIR / ".current.tmp"
    link.unlink(missing_ok=True)
    link.symlink_to(ROOT.name, target_is_directory=True)
    os.replace(link, CURRENT)


def prune_versions(keep: int = KEEP_VERSIONS) -> list[Path]:
    active = CURRENT.resolve() if CURRENT.exists() else None
    releases = [
        path for path in APP_DIR.iterdir()
        if path.is_dir() and not path.is_symlink() and not path.name.startswith(".")
    ]
    releases.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    removed = []
    for path in releases[keep:]:
        if path.resolve() != active:
            shutil.rmtree(path)
            removed.append(path)
    return removed


def cmd_setup(args) -> None:
    from service import environments, integrate

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        fail("Story Engine requires macOS on Apple Silicon")
    environments.setup_all()
    if not args.activate:
        return
    build_models_ui()
    if not installed():
        fail(f"--activate only works for releases installed under {APP_DIR}")
    busy = _busy()
    _activate()
    _write_wrapper()
    changed = write_plist()
    if launchd_state()["loaded"]:
        if busy:
            print(f"Service busy ({busy}); the new version starts on the next restart.")
        else:
            if changed:
                stop_service()
                _launchctl("bootstrap", _domain(), str(PLIST), check=True)
            else:
                _launchctl("kickstart", "-k", f"{_domain()}/{LABEL}", check=True)
            _report_started(quiet=False)
    else:
        start_service()
    if not args.no_integrate:
        integrate.install(CURRENT / ".agents" / "skills", [str(BIN), "mcp"])
    for path in prune_versions():
        print(f"removed old version {path.name}")
    print(f"Story Engine {version()} installed. Download models with `story-engine models`.")


def cmd_uninstall(args) -> None:
    from service import integrate

    stop_service()
    PLIST.unlink(missing_ok=True)
    integrate.uninstall()
    for link in (USER_BIN, USER_MAN):
        if link.is_symlink():
            link.unlink()
    print(f"Service removed. Code, environments and models remain in {HOME}; delete it to free space.")


def cmd_version(args) -> None:
    print(installed_version() or version())


# --- entry point ---------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="story-engine", description="Local media generation service for agents.",
        epilog="Operations (MCP tools and HTTP endpoints): character, scene, video, upscale, voice, sound. "
               "Full manual: man story-engine.",
    )
    parser.add_argument("--version", action="version", version=version())
    sub = parser.add_subparsers(dest="command", metavar="command")

    sub.add_parser("status", help="Service, API and job status").set_defaults(func=cmd_status)
    sub.add_parser("start", help="Start the service").set_defaults(func=cmd_start)
    for name, func, text in (("stop", cmd_stop, "Stop the service"),
                             ("restart", cmd_restart, "Restart the service")):
        command = sub.add_parser(name, help=text)
        command.add_argument("--force", action="store_true", help="Even if a job is running")
        command.set_defaults(func=func)

    log = sub.add_parser("log", help="Show the operations log")
    log.add_argument("-n", "--lines", type=int, default=50, help="Lines to show (default 50)")
    log.add_argument("-w", "--watch", "-f", "--follow", dest="watch", action="store_true",
                     help="Keep following new lines")
    log.set_defaults(func=cmd_log)

    models = sub.add_parser("models", help="Manage and download models (TUI; --list to print)")
    models.set_defaults(func=cmd_models)

    update = sub.add_parser("update", help="Install the latest release from GitHub")
    update.add_argument("--check", action="store_true", help="Only check for a new version")
    update.add_argument("--force", action="store_true", help="Reinstall / update even if busy")
    update.add_argument("--version", help="Install a specific version, e.g. 1.0.3")
    update.set_defaults(func=cmd_update)

    sub.add_parser("version", help="Print the installed version").set_defaults(func=cmd_version)
    sub.add_parser("mcp", help="MCP server on stdio (for agent clients)").set_defaults(func=cmd_mcp)

    serve = sub.add_parser("serve", help="Run the API in the foreground (used by launchd)")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--log-file", type=Path)
    serve.set_defaults(func=cmd_serve)

    setup = sub.add_parser("setup", help="Create environments; --activate installs this version")
    setup.add_argument("--activate", action="store_true")
    setup.add_argument("--no-integrate", action="store_true", help="Skip skills/MCP registration")
    setup.set_defaults(func=cmd_setup)

    sub.add_parser("uninstall", help="Remove the service (keeps models)").set_defaults(
        func=cmd_uninstall
    )
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command is None:
        parser.print_help()
        return
    if extra and args.func is not cmd_models:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    args.extra = extra
    args.func(args)


if __name__ == "__main__":
    main()
