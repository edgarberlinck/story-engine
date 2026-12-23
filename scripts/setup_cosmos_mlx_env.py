#!/usr/bin/env python3
"""Create a dedicated Python 3.12 environment for Cosmos MLX on Apple Silicon."""

import platform
import shutil
import subprocess
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COSMOS_MLX_ENV = ROOT / ".venv-cosmos-mlx"


def main() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Cosmos MLX requires an Apple Silicon Mac.")

    python = shutil.which("python3.12")
    if python is None:
        raise SystemExit("Install Python 3.12 to set up the Cosmos MLX environment.")

    env_python = COSMOS_MLX_ENV / "bin" / "python"
    if not env_python.is_file():
        venv.EnvBuilder(with_pip=True).create(COSMOS_MLX_ENV)

    subprocess.run(
        [
            str(env_python),
            "-m",
            "pip",
            "install",
            "-r",
            str(ROOT / "requirements-cosmos-mlx.txt"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
