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
MINIMAX_REPO = "https://github.com/Argus-AiTeam/minimax-h3-mac.git"
MINIMAX_COMMIT = "3fcc9f8c557cf353400b1acf737b985e524a509f"
MINIMAX_PATCH = ROOT / "service" / "patches" / "minimax-h3-image-embeds.patch"


def run(*command, cwd: Path | None = None) -> None:
    subprocess.run([str(part) for part in command], check=True, cwd=cwd)


def find_python(version: str) -> str:
    python = shutil.which(f"python{version}")
    if python is None:
        raise SystemExit(f"Python {version} is required: brew install python@{version}")
    return python


def require_apple_silicon(runtime: str) -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit(f"{runtime} requires an Apple Silicon Mac.")


def ensure_env(env: Path, base_python: str, requirements: Path, editable: Path | None = None,
               extra_fingerprint: bytes = b"") -> bool:
    """Create ``env`` and install ``requirements`` unless already up to date.

    ``editable`` is a source tree installed on top, without its dependencies.
    """
    python = env / "bin" / "python"
    marker = env / MARKER
    fingerprint = hashlib.sha256(
        requirements.read_bytes() + str(editable or "").encode() + extra_fingerprint
    ).hexdigest()
    if python.is_file() and marker.is_file() and marker.read_text() == fingerprint:
        print(f"✓ {env.name} is up to date")
        return False
    print(f"Installing {requirements.name} into {env}")
    if not python.is_file():
        run(base_python, "-m", "venv", env)
    marker.unlink(missing_ok=True)
    run(python, "-m", "pip", "install", "--quiet", "--upgrade", "pip")
    run(python, "-m", "pip", "install", "--quiet", "-r", requirements)
    if editable:
        run(python, "-m", "pip", "install", "--quiet", "--no-deps", "-e", editable)
    marker.write_text(fingerprint)
    return True


def checkout(source: Path, repo: str, commit: str) -> None:
    """Clone ``repo`` into ``source`` at ``commit``, discarding local changes."""
    if not (source / ".git").is_dir():
        source.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--quiet", repo, source)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source, capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != commit:
        run("git", "fetch", "--quiet", "origin", commit, cwd=source)
    run("git", "checkout", "--quiet", "--force", commit, cwd=source)


def setup_main() -> None:
    ensure_env(DATA_DIR / ".venv", find_python("3.12"), ROOT / "requirements.txt")


def setup_drama() -> None:
    require_apple_silicon("Drama 3 MLX")
    ensure_env(DATA_DIR / ".venv-drama", find_python("3.12"), ROOT / "requirements-drama.txt")


def setup_minimax() -> None:
    require_apple_silicon("MiniMax-H3 MLX")
    source = DATA_DIR / "vendor" / "minimax-h3-mac"
    checkout(source, MINIMAX_REPO, MINIMAX_COMMIT)
    # Upstream broadcasts image embeddings over every token; scatter them into
    # the image-token positions instead so keyframe conditioning works.
    run("git", "apply", MINIMAX_PATCH, cwd=source)
    ensure_env(
        DATA_DIR / ".venv-minimax", find_python("3.12"), ROOT / "requirements-minimax.txt",
        editable=source, extra_fingerprint=MINIMAX_COMMIT.encode(),
    )


def setup_all() -> None:
    setup_main()
    setup_drama()
    setup_minimax()
