"""Shared helpers for model backends."""

import gc
import os
import shutil
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent


def local_model_path(model_type: str, model_name: str) -> Path:
    """Return the installed weights directory, or fail with install guidance."""
    from models import MODEL_PATHS

    path = ROOT / MODEL_PATHS[model_type] / model_name
    if not path.is_dir() or not any(path.iterdir()):
        raise RuntimeError(
            f"Model {model_name} is not installed at {path}. Run `make models`."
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
    python = ROOT / env_name / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(f"{env_name} is missing. Run `make {setup_target}` first.")
    return python
