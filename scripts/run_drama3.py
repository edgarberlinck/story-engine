"""Speak text with Fish Audio Drama 3 (mlx-audio), run from .venv-drama."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile
from mlx_audio.tts.utils import load_model

ATTEMPTS = 3
MIN_SECONDS = 0.3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ref-audio", action="append", default=[])
    parser.add_argument("--ref-text", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if len(args.ref_audio) != len(args.ref_text):
        parser.error("every --ref-audio needs a --ref-text transcript")

    model = load_model(Path(args.model_dir))
    # Some takes go silent or stop early; another seed usually fixes it.
    for attempt in range(ATTEMPTS):
        mx.random.seed(args.seed + attempt)
        pieces = [
            np.asarray(result.audio, dtype=np.float32)
            for result in model.generate(
                text=args.text,
                ref_audio=args.ref_audio or None,
                ref_text=args.ref_text or None,
            )
        ]
        audio = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        if audio.size / model.sample_rate >= MIN_SECONDS:
            break
        print(f"take {attempt + 1} came out silent, retrying with another seed")
    else:
        raise SystemExit("Drama 3 produced no speech")
    soundfile.write(args.output, audio, model.sample_rate)
    print(f"Spoke {audio.size / model.sample_rate:.2f}s at {model.sample_rate} Hz.")


if __name__ == "__main__":
    main()
