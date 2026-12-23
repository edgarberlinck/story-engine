"""Lip sync with LatentSync 1.6 (isolated environment, Apple Silicon fork)."""

import os
import subprocess
from pathlib import Path

from generators.common import DATA_DIR, ROOT, ffmpeg, isolated_python, local_model_path

SOURCE = DATA_DIR / "vendor" / "LatentSync"


def lip_sync(video: Path, speech: Path, output: Path, *, seed: int = 42) -> Path:
    """Re-render the most prominent face in ``video`` speaking ``speech``.

    The output matches the speech length (the video is looped back and forth
    when shorter) and includes the speech track. Every frame needs a
    detectable face.
    """
    python = isolated_python(".venv-latentsync", "setup-latentsync-env")
    local_model_path("lip_sync", "latentsync_1_6")
    if not (SOURCE / "scripts" / "inference.py").is_file():
        raise RuntimeError(f"LatentSync source is missing at {SOURCE}. Run `story-engine setup`.")
    # LatentSync shells out to `ffmpeg` without quoting paths.
    for path in (video, speech, output):
        if " " in str(path):
            raise ValueError(f"LatentSync cannot handle spaces in paths: {path}")
    env = {
        **os.environ,
        "PATH": f"{Path(ffmpeg()).parent}{os.pathsep}{os.environ['PATH']}",
        # A few small ops (e.g. torch.det in face alignment) have no MPS kernel.
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
    }
    subprocess.run(
        [
            str(python), str(ROOT / "scripts" / "run_latentsync.py"),
            "--unet_config_path", "configs/unet/stage2_512.yaml",
            "--inference_ckpt_path", "checkpoints/latentsync_unet.pt",
            "--inference_steps", "20",
            "--guidance_scale", "1.5",
            "--enable_deepcache",
            "--seed", str(seed),
            "--video_path", str(video),
            "--audio_path", str(speech),
            "--video_out_path", str(output),
        ],
        cwd=SOURCE,
        env=env,
        check=True,
    )
    if not output.is_file():
        raise RuntimeError("LatentSync did not produce a video")
    return output
