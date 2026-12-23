"""Create or update the Python environments and sources the models run in.

Each environment records a fingerprint of its requirements, so re-running the
setup (on every install or update) only touches what changed.
"""

import hashlib
import platform
import shutil
import subprocess
from pathlib import Path

from generators.common import DATA_DIR, ROOT

MARKER = ".story-engine-requirements"
LATENTSYNC_REPO = "https://github.com/jadnohra/LatentSync.git"
LATENTSYNC_COMMIT = "e10d0870f3f055368d9ce629341e640dbe415b56"
LATENTSYNC_PREINSTALL = ("Cython", "numpy==1.26.4")


def run(*command, cwd: Path | None = None) -> None:
    subprocess.run([str(part) for part in command], check=True, cwd=cwd)


def find_python(version: str) -> str:
    python = shutil.which(f"python{version}")
    if python is None:
        raise SystemExit(f"Python {version} is required: brew install python@{version}")
    return python


def ensure_env(env: Path, base_python: str, requirements: Path, preinstall: tuple = ()) -> bool:
    """Create ``env`` and install ``requirements`` unless already up to date."""
    python = env / "bin" / "python"
    marker = env / MARKER
    fingerprint = hashlib.sha256(
        requirements.read_bytes() + " ".join(preinstall).encode()
    ).hexdigest()
    if python.is_file() and marker.is_file() and marker.read_text() == fingerprint:
        print(f"✓ {env.name} is up to date")
        return False
    print(f"Installing {requirements.name} into {env}")
    if not python.is_file():
        run(base_python, "-m", "venv", env)
    marker.unlink(missing_ok=True)
    run(python, "-m", "pip", "install", "--quiet", "--upgrade", "pip")
    if preinstall:
        run(python, "-m", "pip", "install", "--quiet", *preinstall)
    run(python, "-m", "pip", "install", "--quiet", "-r", requirements)
    marker.write_text(fingerprint)
    return True


def setup_main() -> None:
    ensure_env(DATA_DIR / ".venv", find_python("3.12"), ROOT / "requirements.txt")


def setup_cosmos() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Cosmos MLX requires an Apple Silicon Mac.")
    ensure_env(
        DATA_DIR / ".venv-cosmos-mlx", find_python("3.12"), ROOT / "requirements-cosmos-mlx.txt"
    )


def setup_drama() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Drama 3 MLX requires an Apple Silicon Mac.")
    ensure_env(DATA_DIR / ".venv-drama", find_python("3.12"), ROOT / "requirements-drama.txt")


def setup_latentsync() -> None:
    source = DATA_DIR / "vendor" / "LatentSync"
    if not (source / ".git").is_dir():
        source.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--quiet", LATENTSYNC_REPO, source)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source, capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != LATENTSYNC_COMMIT:
        run("git", "fetch", "--quiet", "origin", LATENTSYNC_COMMIT, cwd=source)
        run("git", "checkout", "--quiet", LATENTSYNC_COMMIT, cwd=source)

    # The upstream scripts load weights from ./checkpoints. The weights may be
    # downloaded later (story-engine models), so the link can dangle for now.
    weights = DATA_DIR / "models" / "lip_sync" / "latentsync_1_6"
    checkpoints = source / "checkpoints"
    if checkpoints.is_symlink() and Path(checkpoints.readlink()) != weights:
        checkpoints.unlink()
    if not checkpoints.is_symlink() and not checkpoints.exists():
        checkpoints.symlink_to(weights, target_is_directory=True)

    ensure_env(
        DATA_DIR / ".venv-latentsync", find_python("3.10"),
        ROOT / "requirements-latentsync.txt", LATENTSYNC_PREINSTALL,
    )


def setup_all() -> None:
    setup_main()
    setup_cosmos()
    setup_drama()
    setup_latentsync()
