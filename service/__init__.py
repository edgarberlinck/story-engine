"""Installed Story Engine service: CLI, launchd agent, setup and updates."""

from generators.common import ROOT


def version() -> str:
    path = ROOT / "VERSION"
    return path.read_text().strip() if path.is_file() else "0.0.0"
