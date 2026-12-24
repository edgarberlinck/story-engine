#!/usr/bin/env python3
"""Build the 8-bit MiniMax-H3 text encoder that keeps its vision tower (runs in .venv-minimax).

The FL2VA text encoder is a 50 GB BF16 Qwen3-VL. The runtime's quantizer
writes an 8-bit language model (about 25 GB) but drops the vision tower, which
keyframe conditioning needs, so its BF16 ``model.visual.*`` tensors are copied
into an extra shard of the quantized checkpoint.

usage: prepare_minimax_encoder.py --runtime <minimax-h3-mac> --source <FL2VA/text_encoder> --output <dir>
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

VISION_SHARD = "model-vision.safetensors"
VISION_PREFIX = "model.visual."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    staging = args.output.with_name(args.output.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    subprocess.run(
        [
            sys.executable, str(args.runtime / "scripts" / "quantize_text_encoder.py"),
            "--source", str(args.source), "--output", str(staging),
            "--bits", "8", "--group-size", "64", "--num-layers", "50",
        ],
        check=True,
    )
    add_vision_tower(args.source, staging)
    shutil.rmtree(args.output, ignore_errors=True)
    staging.rename(args.output)
    print(f"Text encoder ready at {args.output}")


def add_vision_tower(source: Path, output: Path) -> None:
    import mlx.core as mx

    source_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    shards: dict[str, list[str]] = {}
    for key, shard in source_map.items():
        if key.startswith(VISION_PREFIX):
            shards.setdefault(shard, []).append(key)
    if not shards:
        raise SystemExit(f"No {VISION_PREFIX}* tensors in {source}")

    tensors = {}
    for shard, keys in shards.items():
        loaded = mx.load(str(source / shard))
        tensors.update({key: loaded[key] for key in keys})
    mx.save_safetensors(str(output / VISION_SHARD), tensors, metadata={"format": "mlx"})

    index_path = output / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"].update({key: VISION_SHARD for key in tensors})
    index_path.write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
