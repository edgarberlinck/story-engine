"""Shared helpers for model backends."""

import gc
import os
import shutil
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
# Models, isolated environments and third-party sources. An installed service
# keeps them in ~/.story-engine, shared across versions; a checkout uses itself.
# Weights, environments and logs live in STORY_ENGINE_HOME. Installed releases
# sit in <home>/app/<version>; a checkout keeps everything in the repo.
DATA_DIR = Path(
    os.environ.get("STORY_ENGINE_HOME") or (ROOT.parent.parent if ROOT.parent.name == "app" else ROOT)
).expanduser()


def local_model_path(model_type: str, model_name: str) -> Path:
    """Return the installed weights directory, or fail with install guidance."""
    from models import MODEL_PATHS

    path = DATA_DIR / MODEL_PATHS[model_type] / model_name
    if not path.is_dir() or not any(path.iterdir()):
        raise RuntimeError(
            f"Model {model_name} is not installed at {path}. "
            "Run `story-engine models` (or `make models` in a checkout)."
        )
    return path


def release_memory() -> None:
    """Free accelerator memory after a model is dropped."""
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg is required on PATH (macOS: `brew install ffmpeg`).")
    return path


def isolated_python(env_name: str, setup_target: str) -> Path:
    python = DATA_DIR / env_name / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(
            f"{python} is missing. Run `story-engine setup` (or `make {setup_target}` in a checkout)."
        )
    return python
