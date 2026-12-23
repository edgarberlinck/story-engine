#!/usr/bin/env python3
"""Create the isolated LatentSync 1.6 lip-sync runtime.

LatentSync pins old Diffusers/NumPy releases, so it runs from its own
Python 3.10 environment (.venv-latentsync) and source checkout
(vendor/LatentSync, an Apple Silicon fork pinned to a known commit).
"""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / ".venv-latentsync"
SOURCE = ROOT / "vendor" / "LatentSync"
REPO = "https://github.com/jadnohra/LatentSync.git"
COMMIT = "e10d0870f3f055368d9ce629341e640dbe415b56"
WEIGHTS = ROOT / "models" / "lip_sync" / "latentsync_1_6"


def run(*command: str, cwd: Path | None = None) -> None:
    subprocess.run(list(command), check=True, cwd=cwd)


def main() -> None:
    python = shutil.which("python3.10")
    if python is None:
        raise SystemExit("Install Python 3.10 to set up the LatentSync environment.")
    if not (WEIGHTS / "latentsync_unet.pt").is_file():
        raise SystemExit("LatentSync weights are missing. Run `make models` first.")

    if not (SOURCE / ".git").is_dir():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--quiet", REPO, str(SOURCE))
    run("git", "fetch", "--quiet", "origin", COMMIT, cwd=SOURCE)
    run("git", "checkout", "--quiet", COMMIT, cwd=SOURCE)

    # The upstream scripts load weights from ./checkpoints.
    checkpoints = SOURCE / "checkpoints"
    if not checkpoints.exists():
        checkpoints.symlink_to(WEIGHTS, target_is_directory=True)

    env_python = ENV / "bin" / "python"
    if not env_python.is_file():
        subprocess.run([python, "-m", "venv", str(ENV)], check=True)
    run(str(env_python), "-m", "pip", "install", "--quiet", "--upgrade", "pip")
    run(str(env_python), "-m", "pip", "install", "Cython", "numpy==1.26.4")
    run(
        str(env_python), "-m", "pip", "install",
        "-r", str(ROOT / "requirements-latentsync.txt"),
    )


if __name__ == "__main__":
    main()
