#!/usr/bin/env python3
"""Create the isolated LatentSync 1.6 lip-sync runtime.

LatentSync pins old Diffusers/NumPy releases, so it runs from its own
Python 3.10 environment (.venv-latentsync) and source checkout
(vendor/LatentSync, an Apple Silicon fork pinned to a known commit).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from service.environments import setup_latentsync  # noqa: E402

if __name__ == "__main__":
    setup_latentsync()
