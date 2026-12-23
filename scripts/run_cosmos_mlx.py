#!/usr/bin/env python3
"""Generate and benchmark an image-conditioned Cosmos video with MLX."""

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import mlx.core as mx
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--source-image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--guidance", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--negative-prompt", default=None)
    args = parser.parse_args()

    if args.frames < 8 or args.frames % 4:
        parser.error("--frames must be a multiple of 4 and at least 8")
    if args.width % 16 or args.height % 16:
        parser.error("width and height must be multiples of 16")

    from cosmos3_mlx.decode_vae import decode_latents
    from cosmos3_mlx.load import load_tokenizer, load_transformer
    from cosmos3_mlx.pipeline import Cosmos3GenerationPipeline

    mx.set_default_device(mx.gpu)
    image = np.asarray(Image.open(args.image).convert("RGB"))
    print(f"Loading Cosmos MLX weights from {args.model_dir}...")
    model = load_transformer(args.model_dir, reasoner_only=False)
    tokenizer = load_tokenizer(args.model_dir)
    pipeline = Cosmos3GenerationPipeline(
        model=model,
        tokenizer=tokenizer,
        model_dir=args.model_dir,
    )

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    start_time = time.perf_counter()
    result = pipeline.generate(
        prompt=args.prompt,
        num_frames=args.frames,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        image=image,
        negative_prompt=args.negative_prompt,
    )
    duration_ms = int((time.perf_counter() - start_time) * 1000)
    peak_memory_mb = int(mx.get_peak_memory() / (1024 * 1024))

    latents = result["latents"]
    del result, pipeline, model
    mx.clear_cache()
    video = decode_latents(latents, str(Path(args.model_dir) / "vae"))
    mx.eval(video)
    frames = np.asarray(video[0].astype(mx.float32))
    frames = (frames * 255).clip(0, 255).astype(np.uint8)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(
        output_path,
        frames,
        fps=args.fps,
        codec="libx264",
        quality=8,
    )
    metrics = {
        "model": "cosmos3_nano_mlx_i2v",
        "prompt": args.prompt,
        "image": args.source_image,
        "seed": args.seed,
        "fps": args.fps,
        "duration_ms": duration_ms,
        "peak_memory_mb": peak_memory_mb,
        "output": str(output_path),
        "width": int(frames.shape[2]),
        "height": int(frames.shape[1]),
        "num_frames": int(frames.shape[0]),
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
    }
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Generated {frames.shape[0]} frames at {args.width}x{args.height}.")


if __name__ == "__main__":
    main()
