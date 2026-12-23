"""Image-to-video with Cosmos 3 Nano on Apple Metal (MLX port)."""

import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from generators.common import ROOT, isolated_python, local_model_path

WIDTH = 832
HEIGHT = 480
FRAMES = 48
FPS = 24
STEPS = 30
GUIDANCE = 6.0
NEGATIVE_PROMPT = (
    "static, still frame, blurred details, subtitles, worst quality, low "
    "quality, deformed, disfigured, extra limbs, fused fingers, messy background"
)


def fit_frame(image: Image.Image, width: int = WIDTH, height: int = HEIGHT) -> Image.Image:
    """Fit an image into the video frame without distorting it.

    Matching aspect ratios are resized; others are contained and padded by
    repeating the border pixels.
    """
    image = image.convert("RGB")
    src_w, src_h = image.size
    if abs(src_w / src_h - width / height) <= 0.02:
        return image.resize((width, height), Image.LANCZOS)

    scale = min(width / src_w, height / src_h)
    fit_w, fit_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    fitted = image.resize((fit_w, fit_h), Image.LANCZOS)
    left, top = (width - fit_w) // 2, (height - fit_h) // 2
    canvas = Image.new("RGB", (width, height))
    for y in range(top):
        canvas.paste(fitted.crop((0, 0, fit_w, 1)), (left, y))
    for y in range(top + fit_h, height):
        canvas.paste(fitted.crop((0, fit_h - 1, fit_w, fit_h)), (left, y))
    for x in range(left):
        canvas.paste(fitted.crop((0, 0, 1, fit_h)), (x, top))
    for x in range(left + fit_w, width):
        canvas.paste(fitted.crop((fit_w - 1, 0, fit_w, fit_h)), (x, top))
    canvas.paste(fitted, (left, top))
    return canvas


def animate(image: Path, prompt: str, output: Path, *, seed: int = 42) -> Path:
    """Animate a start frame into a silent 2 s, 24 fps MP4."""
    python = isolated_python(".venv-cosmos-mlx", "setup-cosmos-mlx-env")
    model_dir = local_model_path("image_to_video", "cosmos3_nano")
    with tempfile.TemporaryDirectory(prefix="story-engine-cosmos-") as tmp:
        frame = Path(tmp) / "frame.png"
        with Image.open(image) as source:
            fit_frame(source).save(frame)
        subprocess.run(
            [
                str(python), str(ROOT / "scripts" / "run_cosmos_mlx.py"),
                "--model-dir", str(model_dir),
                "--image", str(frame),
                "--prompt", prompt,
                "--negative-prompt", NEGATIVE_PROMPT,
                "--output", str(output),
                "--width", str(WIDTH), "--height", str(HEIGHT),
                "--frames", str(FRAMES), "--fps", str(FPS),
                "--steps", str(STEPS), "--guidance", str(GUIDANCE),
                "--seed", str(seed),
            ],
            check=True,
        )
    if not output.is_file():
        raise RuntimeError("Cosmos did not produce a video")
    return output
