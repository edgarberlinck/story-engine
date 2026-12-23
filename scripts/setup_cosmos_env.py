#!/usr/bin/env python3
"""Create a Cosmos benchmark environment layered over the project's .venv."""

import subprocess
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_PYTHON = ROOT / ".venv" / "bin" / "python"
COSMOS_ENV = ROOT / ".venv-cosmos"


def main() -> None:
    if not BASE_PYTHON.is_file():
        raise SystemExit("Create the project environment first with `make install`.")

    if not (COSMOS_ENV / "bin" / "python").is_file():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(COSMOS_ENV)

    base_site = subprocess.check_output(
        [
            str(BASE_PYTHON),
            "-c",
            "import site; print(site.getsitepackages()[0])",
        ],
        text=True,
    ).strip()
    python_version = subprocess.check_output(
        [
            str(BASE_PYTHON),
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
        ],
        text=True,
    ).strip()
    cosmos_site = COSMOS_ENV / "lib" / f"python{python_version}" / "site-packages"
    cosmos_site.mkdir(parents=True, exist_ok=True)
    (cosmos_site / "story_engine_base.pth").write_text(
        f"{base_site}\n", encoding="utf-8"
    )

    subprocess.run(
        [
            str(COSMOS_ENV / "bin" / "python"),
            "-m",
            "pip",
            "install",
            "-r",
            str(ROOT / "requirements-cosmos-overlay.txt"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
