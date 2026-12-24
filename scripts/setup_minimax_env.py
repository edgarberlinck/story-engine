#!/usr/bin/env python3
"""Create the isolated Python 3.12 MiniMax-H3 MLX runtime (.venv-minimax)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from service.environments import setup_minimax  # noqa: E402

if __name__ == "__main__":
    setup_minimax()
