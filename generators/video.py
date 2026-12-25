"""Video with native synchronized audio: MiniMax-H3 on Apple Metal (minimax-h3-mac MLX runtime)."""

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from generators.common import DATA_DIR, ROOT, ffmpeg, isolated_python, local_model_path

WIDTH = 768
HEIGHT = 448
FPS = 24
MIN_SECONDS = 5
MAX_SECONDS = 15
STEPS = 9
MEMORY_LIMIT_GB = 48
# Measured on an M5 Pro: about 2 minutes of generation per second of video.
MINUTES_PER_SECOND = 2
# The SOLRICKS upscaler re-draws a shot at 1312x768 in 3 steps: about 4 minutes per second.
UPSCALED_WIDTH = 1312
UPSCALED_HEIGHT = 768
UPSCALE_MINUTES_PER_SECOND = 4
ENCODER = "minimax_h3_text_encoder"
VISION_SHARD = "model-vision.safetensors"


def fit_frame(image: Image.Image) -> Image.Image:
    """Scale and center-crop a keyframe to the video canvas (H3 would stretch it)."""
    return ImageOps.fit(image.convert("RGB"), (WIDTH, HEIGHT), Image.LANCZOS)


def shot_lengths(seconds: float) -> list[float]:
    """Split ``seconds`` into equal shots of at most MAX_SECONDS each."""
    count = max(1, math.ceil(seconds / MAX_SECONDS))
    return [round(seconds / count, 2)] * count


def estimate_minutes(seconds: float) -> int:
    return max(1, round(seconds * MINUTES_PER_SECOND))


def estimate_upscale_minutes(seconds: float) -> int:
    return max(3, round(seconds * UPSCALE_MINUTES_PER_SECOND))


def animate(
    prompt: str, output: Path, *, seconds: float = 10, first: Path | None = None,
    last: Path | None = None, seed: int = 42,
) -> Path:
    """Generate a 24 fps MP4 with native 32 kHz stereo audio.

    Dialogue in quotes in ``prompt`` is spoken. ``first`` and ``last`` are
    optional keyframes for the first and last frames.
    """
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise ValueError(f"A MiniMax-H3 shot lasts {MIN_SECONDS}-{MAX_SECONDS} seconds")
    python = isolated_python(".venv-minimax", "setup-minimax-env")
    runtime = DATA_DIR / "vendor" / "minimax-h3-mac"
    checkpoint = local_model_path("text_to_video", "minimax_h3") / "FL2VA"
    encoder = text_encoder(python, runtime, checkpoint)
    with tempfile.TemporaryDirectory(prefix="story-engine-h3-") as tmp:
        keyframes = []
        for anchor, image in (("first", first), ("last", last)):
            if image is None:
                continue
            frame = Path(tmp) / f"{anchor}.png"
            with Image.open(image) as source:
                fit_frame(source).save(frame)
            keyframes += ["--image", str(frame), "--anchor", anchor]
        command = [
            str(python), str(runtime / "scripts" / "generate.py"), prompt, *keyframes,
            "--checkpoint", str(checkpoint),
            "--transformer", str(local_model_path("text_to_video", "minimax_h3_int8")),
            "--text-encoder", str(encoder),
            "--turbo-lora", str(local_model_path("text_to_video", "minimax_h3_turbo")),
            "--turbo-lora-scale", "1.0",
            "--profile", "quality", "--no-low-memory", "--stream-blocks",
            "--resolution", f"{WIDTH}x{HEIGHT}", "--duration", f"{seconds:g}",
            "--steps", str(STEPS), "--seed", str(seed),
            "--memory-limit-gb", str(MEMORY_LIMIT_GB), "--no-block-cache",
            "--dense-dequant-profile", "off", "--ffmpeg", ffmpeg(), "--require-muxed-mp4",
            "--output", str(output),
        ]
        if shutil.which("caffeinate"):
            command = ["caffeinate", "-dimsu", *command]
        env = {**os.environ, "MINIMAX_H3_ACCEPT_LICENSE": "1"}
        subprocess.run(command, check=True, cwd=runtime, env=env)
    if not output.is_file():
        raise RuntimeError("MiniMax-H3 did not produce a video")
    return output


def upscale_source(width: int, height: int) -> tuple[int, int]:
    """The H3 canvas a video is conformed to before upscaling (portrait stays portrait)."""
    return (HEIGHT, WIDTH) if height > width else (WIDTH, HEIGHT)


def upscale(clip: Path, output: Path, *, seed: int = 42) -> Path:
    """Re-draw a MiniMax-H3 clip at 1312x768 (SOLRICKS upscaler), keeping its audio.

    ``clip`` must be 24 fps on H3's canvas (see ``upscale_source``).
    """
    python = isolated_python(".venv-minimax", "setup-minimax-env")
    runtime = DATA_DIR / "vendor" / "minimax-h3-mac"
    command = [
        str(python), str(ROOT / "scripts" / "upscale_minimax.py"),
        "--runtime", str(runtime),
        "--checkpoint", str(local_model_path("text_to_video", "minimax_h3") / "FL2VA"),
        "--transformer", str(local_model_path("text_to_video", "minimax_h3_int8")),
        "--upscaler", str(local_model_path("text_to_video", "minimax_h3_upscaler")),
        "--short-edge", str(UPSCALED_HEIGHT), "--seed", str(seed),
        "--input", str(clip), "--output", str(output), "--ffmpeg", ffmpeg(),
    ]
    if shutil.which("caffeinate"):
        command = ["caffeinate", "-dimsu", *command]
    env = {**os.environ, "MINIMAX_H3_ACCEPT_LICENSE": "1"}
    subprocess.run(command, check=True, cwd=runtime, env=env)
    if not output.is_file():
        raise RuntimeError("The MiniMax-H3 upscaler did not produce a video")
    return output


def text_encoder(python: Path, runtime: Path, checkpoint: Path) -> Path:
    """The 8-bit text encoder with its vision tower, built once from the FL2VA weights."""
    from models import MODEL_PATHS

    encoder = DATA_DIR / MODEL_PATHS["text_to_video"] / ENCODER
    index = encoder / "model.safetensors.index.json"
    if index.is_file() and VISION_SHARD in json.loads(index.read_text())["weight_map"].values():
        return encoder
    subprocess.run(
        [
            str(python), str(ROOT / "scripts" / "prepare_minimax_encoder.py"),
            "--runtime", str(runtime), "--source", str(checkpoint / "text_encoder"),
            "--output", str(encoder),
        ],
        check=True,
    )
    return encoder
