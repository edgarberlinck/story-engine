#!/usr/bin/env python3
"""Create the isolated Python 3.12 Drama 3 MLX runtime (.venv-drama)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from service.environments import setup_drama  # noqa: E402

if __name__ == "__main__":
    setup_drama()
