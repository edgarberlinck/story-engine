#!/usr/bin/env python3
"""Upscale a MiniMax-H3 clip with the SOLRICKS MiniMax-H3 upscaler (runs in .venv-minimax).

An MLX port of the ComfyUI "regen2k" recipe: the clip is encoded by the H3
video VAE, enlarged in latent space by the LBH 3D latent upscaler, then
re-drawn by the H3 DiT in a few Euler steps with the upscale refiner LoRA,
zeroed text conditioning and the clip's own soundtrack held frozen. The
output keeps the original audio.

usage: upscale_minimax.py --runtime <minimax-h3-mac> --checkpoint <FL2VA> --transformer <int8 DiT>
       --upscaler <minimax_h3_upscaler> --input in.mp4 --output out.mp4 [--short-edge 768]
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
REFINER = "h3_upscale_refiner_int8.safetensors"
LORA_TARGETS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
TEXT_DIM = 5120
SIGMA_SHIFT = 6.0
SPATIAL = 16
AUDIO_RATE = 32000
GRID = 32
CHUNK_FRAMES = 243  # a 10 s H3 shot: the longest stretch re-drawn at once (about 72k tokens, 52 GB peak)
OVERLAP_FRAMES = 24  # 1 s cross-fade between chunks


def redraw_sigmas(start: float, steps: int, shift: float = SIGMA_SHIFT) -> list[float]:
    """Even steps in unshifted sigma from ``start``, then shifted; ends at 0."""
    raw = start / (shift - (shift - 1.0) * start)
    middle = [shift * x / (1.0 + (shift - 1.0) * x) for x in (raw * (1.0 - i / steps) for i in range(1, steps))]
    return [start, *middle, 0.0]


def target_size(width: int, height: int, short_edge: int) -> tuple[int, int]:
    """Scale so the short edge is ``short_edge``, both edges on the 32 px grid."""
    scale = short_edge / min(width, height)
    return (max(GRID, round(width * scale / GRID) * GRID), max(GRID, round(height * scale / GRID) * GRID))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--upscaler", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--short-edge", type=int, default=768)
    parser.add_argument("--start", type=float, default=0.6, help="Re-draw strength (start sigma)")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lora-strength", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-frames", type=int, default=CHUNK_FRAMES)
    parser.add_argument("--overlap-frames", type=int, default=OVERLAP_FRAMES)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime))
    upscale(args)


def probe(path: Path, ffmpeg: str) -> tuple[int, int, float, bool]:
    ffprobe = str(Path(ffmpeg).with_name("ffprobe")) if "/" in ffmpeg else "ffprobe"
    info = json.loads(subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = video["r_frame_rate"].split("/")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return int(video["width"]), int(video["height"]), float(num) / float(den), has_audio


def read_frames(path: Path, ffmpeg: str, width: int, height: int) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def read_audio(path: Path, ffmpeg: str, rate: int) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(rate), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


def build_upscaler(path: Path):
    """The LBH 3D latent upscaler in MLX, channels-last ``(B, T, H, W, C)`` throughout."""
    import mlx.core as mx
    import mlx.nn as nn

    weights = mx.load(str(path))
    weights = {k.removeprefix("upscaler."): v.astype(mx.float32) for k, v in weights.items()}

    def conv(prefix: str):
        w = weights[prefix + ".weight"].transpose(0, 2, 3, 4, 1)
        b = weights[prefix + ".bias"]
        pad = w.shape[1] // 2

        def run(x):
            return mx.conv3d(x, w, padding=(pad, w.shape[2] // 2, w.shape[3] // 2)) + b
        return run

    def norm(prefix: str):
        layer = nn.GroupNorm(32, weights[prefix + ".weight"].shape[0], pytorch_compatible=True)
        layer.weight, layer.bias = weights[prefix + ".weight"], weights[prefix + ".bias"]
        return layer

    def linear(prefix: str):
        w, b = weights[prefix + ".weight"], weights[prefix + ".bias"]
        return lambda x: x @ w.T + b

    def residual(prefix: str):
        in_norm, in_conv = norm(prefix + ".in_layers.0"), conv(prefix + ".in_layers.2")
        emb_layer, out_norm = linear(prefix + ".emb_layers.1"), norm(prefix + ".out_norm")
        out_conv = conv(prefix + ".out_layers.2")

        def run(x, emb):
            h = in_conv(nn.silu(in_norm(x)))
            scale, shift = mx.split(emb_layer(nn.silu(emb)).astype(h.dtype), 2, axis=-1)
            scale, shift = scale[:, None, None, None], shift[:, None, None, None]
            return x + out_conv(nn.silu(out_norm(h) * (1 + scale) + shift))
        return run

    def temporal(prefix: str):
        block_norm = norm(prefix + ".norm")
        dw = weights[prefix + ".dwconv.weight"][:, 0, :, 0, 0]  # (C, k)
        dw_bias = weights[prefix + ".dwconv.bias"]
        pw = conv(prefix + ".pwconv")
        k = dw.shape[1]

        def run(x, emb):
            h = nn.silu(block_norm(x))
            frames = h.shape[1]
            padded = mx.pad(h, ((0, 0), (k // 2, k // 2), (0, 0), (0, 0), (0, 0)))
            out = sum(padded[:, i:i + frames] * dw[:, i] for i in range(k)) + dw_bias
            return x + pw(out)
        return run

    def blocks(name: str):
        indices = sorted({int(k.split(".")[1]) for k in weights if k.startswith(name + ".")})
        return [
            temporal(f"{name}.{i}") if f"{name}.{i}.dwconv.weight" in weights else residual(f"{name}.{i}")
            for i in indices
        ]

    conv_in, conv_out, norm_out = conv("conv_in"), conv("conv_out"), norm("norm_out")
    embed0, embed2 = linear("embed.0"), linear("embed.2")
    in_blocks, out_blocks = blocks("in_blocks"), blocks("out_blocks")

    def resize(x, axis: int, size: int):
        n = x.shape[axis]
        if n == size:
            return x
        src = np.maximum((np.arange(size) + 0.5) * n / size - 0.5, 0.0)
        lo = np.floor(src).astype(np.int32)
        hi = np.minimum(lo + 1, n - 1)
        frac = (src - lo).astype(np.float32)
        shape = [1] * x.ndim
        shape[axis] = size
        weight = mx.array(frac).reshape(shape).astype(x.dtype)
        a, b = mx.take(x, mx.array(lo), axis=axis), mx.take(x, mx.array(hi), axis=axis)
        return a + (b - a) * weight

    def upscale(x, height: int, width: int, scale: float):
        """``x``: normalized latent ``(1, T, h, w, 24)``; returns ``(1, T, height, width, 24)``."""
        emb = embed2(nn.silu(embed0(mx.array([[scale - 1.0]], dtype=x.dtype))))
        x = conv_in(x)
        for block in in_blocks:
            x = block(x, emb)
            mx.eval(x)
        x = resize(resize(x, 2, height), 3, width)
        for block in out_blocks:
            x = block(x, emb)
            mx.eval(x)
        return conv_out(nn.silu(norm_out(x)))

    return upscale


class RefinerLoRA:
    """Serve the int8 refiner LoRA to the streaming DiT one block at a time.

    The int8 per-tensor scales are folded into ``alpha``; the delta is
    ``alpha / rank * B @ A``, as ComfyUI's LoRA loader computes it.
    """

    def __init__(self, path: Path, strength: float):
        from safetensors import safe_open

        self.file = safe_open(str(path), "np")
        self.strength = strength

    def _weights(self, prefix: str):
        import mlx.core as mx
        from minimax_h3_mlx.turbo_lora import LoRAWeights

        tensors = {}
        for target in LORA_TARGETS:
            key = f"diffusion_model.{prefix}.{target}"
            lora_a = self.file.get_tensor(key + ".lora_A.weight").astype(np.float32)
            lora_b = self.file.get_tensor(key + ".lora_B.weight").astype(np.float32)
            alpha = float(self.file.get_tensor(key + ".alpha"))
            lora_a *= alpha / lora_a.shape[0]
            tensors[target] = (mx.array(lora_a, dtype=mx.bfloat16), mx.array(lora_b, dtype=mx.bfloat16))
        return LoRAWeights(tensors=tensors, multiplier=self.strength)

    def load_block(self, index: int):
        return self._weights(f"blocks.{index}")

    def load_refiners(self):
        return [self._weights(f"token_refiner.blocks.{i}") for i in range(2)]


def chunks(count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Even ``[start, end)`` spans of at most ``size`` frames covering ``count``, sharing ``overlap``."""
    if count <= size:
        return [(0, count)]
    number = math.ceil((count - overlap) / (size - overlap))
    length = math.ceil((count + (number - 1) * overlap) / number)
    starts = [round(i * (count - length) / (number - 1)) for i in range(number)]
    return [(start, start + length) for start in starts]


def upscale(args) -> None:
    started = time.perf_counter()
    width, height, fps, has_audio = probe(args.input, args.ffmpeg)
    if abs(fps - 24) > 1e-3:
        raise SystemExit(f"MiniMax-H3 clips are 24 fps, got {fps:g}")
    if (width % GRID) or (height % GRID):
        raise SystemExit(f"{width}x{height} is not on the 32 px grid")
    frames = read_frames(args.input, args.ffmpeg, width, height)
    wave = read_audio(args.input, args.ffmpeg, AUDIO_RATE) if has_audio else None
    spans = chunks(frames.shape[0], args.chunk_frames, args.overlap_frames)
    video = None
    for index, (begin, end) in enumerate(spans):
        print(f"chunk {index + 1}/{len(spans)}: frames {begin}-{end - 1}", flush=True)
        part = None
        if wave is not None:
            part = wave[:, round(begin * AUDIO_RATE / fps): round(end * AUDIO_RATE / fps)]
        redrawn = upscale_chunk(args, frames[begin:end], part, args.seed + index).astype(np.float32)
        if video is None:
            video = np.empty((frames.shape[0], *redrawn.shape[1:]), np.float32)
        overlap = spans[index - 1][1] - begin if index else 0
        if overlap > 0:
            weight = ((np.arange(overlap) + 1.0) / (overlap + 1.0)).reshape(-1, 1, 1, 1)
            redrawn[:overlap] = video[begin:begin + overlap] * (1.0 - weight) + redrawn[:overlap] * weight
        video[begin:end] = redrawn
    write((video + 0.5).astype(np.uint8), args.input if has_audio else None, args.output, args.ffmpeg, fps)
    height, width = video.shape[1:3]
    print(f"wrote {args.output} ({width}x{height}, {video.shape[0]} frames) "
          f"in {(time.perf_counter() - started) / 60:.1f} min")


def upscale_chunk(args, frames: np.ndarray, wave: np.ndarray | None, seed: int) -> np.ndarray:
    """Re-draw ``(F, H, W, 3)`` uint8 frames (and their 32 kHz stereo audio, if any) at the target size."""
    import mlx.core as mx
    from minimax_h3_mlx.load import load_audio_vae, load_video_vae
    from minimax_h3_mlx.packing import (
        AUDIO_CHANNELS, PIXEL_MEAN, PIXEL_STD, align_num_frames, audio_latent_num_frames,
        build_packed_sequence, patchify_video_latents, video_latent_num_frames,
    )
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline, PipelineConfig
    from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler
    from minimax_h3_mlx.streaming import load_streaming_dit

    started = time.perf_counter()
    count, height, width = frames.shape[:3]
    out_w, out_h = target_size(width, height, args.short_edge)
    length = align_num_frames(count)
    frames = np.concatenate([frames, np.repeat(frames[-1:], length - count, axis=0)])
    latent_frames = video_latent_num_frames(length)
    audio_latents = audio_latent_num_frames(length)
    print(f"{count} frames {width}x{height} -> {out_w}x{out_h} ({length} padded, {latent_frames} latent)")

    video_vae = load_video_vae(args.checkpoint / "video_vae")
    vcfg = video_vae.config
    latent_mean = mx.array(np.array(vcfg.latents_mean, np.float32))
    latent_std = mx.array(np.array(vcfg.latents_std, np.float32))
    pixels = (frames.astype(np.float32) / 255.0 - np.array(PIXEL_MEAN, np.float32)) / np.array(PIXEL_STD, np.float32)
    pixels = mx.array(pixels.transpose(3, 0, 1, 2)[None])
    moments = video_vae.encode(pixels)
    latent = moments[:, : vcfg.latent_channels].transpose(0, 2, 3, 4, 1)  # (1, T, h, w, C)
    latent = (latent - latent_mean) / latent_std
    mx.eval(latent)
    del video_vae, moments, pixels
    mx.clear_cache()
    print(f"  encoded video in {time.perf_counter() - started:.0f}s")

    lh, lw = out_h // SPATIAL, out_w // SPATIAL
    scale = (out_w / width + out_h / height) / 2.0
    if (lh, lw) == tuple(latent.shape[2:4]):
        upscaled = latent
    else:
        # ComfyUI's H3 VAE already returns the normalized latent and the upscaler was trained on
        # that, normalized once more with the same statistics.
        net = build_upscaler(args.upscaler / UPSCALER)
        upscaled = net((latent - latent_mean) / latent_std, lh, lw, scale) * latent_std + latent_mean
        mx.eval(upscaled)
        del net
    del latent
    mx.clear_cache()
    upscaled = upscaled.transpose(0, 4, 1, 2, 3)  # (1, C, T, H, W)
    print(f"  latent upscale done at {time.perf_counter() - started:.0f}s")

    if args.steps == 0:
        return decode(load_video_vae(args.checkpoint / "video_vae"), upscaled, latent_mean, latent_std)[:count]
    audio_vae = load_audio_vae(args.checkpoint / "audio_vae")
    acfg = audio_vae.config
    if acfg.sampling_rate != AUDIO_RATE:
        raise SystemExit(f"expected a {AUDIO_RATE} Hz audio VAE, got {acfg.sampling_rate}")
    mean, _ = audio_vae.encode(mx.array((wave if wave is not None else np.zeros((2, 1), np.float32))[:, None, :]))
    mean = mean[..., :audio_latents]
    if mean.shape[-1] < audio_latents:
        mean = mx.pad(mean, ((0, 0), (0, 0), (0, audio_latents - mean.shape[-1])))
    if wave is None:
        mean = mx.zeros_like(mean)
    a_mean = mx.array(np.array(acfg.latents_mean, np.float32)).reshape(1, -1, 1)
    a_std = mx.array(np.array(acfg.latents_std, np.float32)).reshape(1, -1, 1)
    clean_audio = ((mean - a_mean) / a_std).transpose(0, 2, 1).reshape(AUDIO_CHANNELS * audio_latents, -1)
    mx.eval(clean_audio)
    del audio_vae
    mx.clear_cache()

    dit, provider = load_streaming_dit(args.transformer, verbose=True)
    provider.turbo_lora = RefinerLoRA(args.upscaler / REFINER, args.lora_strength)
    provider.refiner_loras = provider.turbo_lora.load_refiners()
    provider.final_lora = None
    config = PipelineConfig.from_model_index(args.checkpoint / "model_index.json")
    pipe = MiniMaxH3Pipeline(dit, None, None, None, config)
    pipe._block_provider = provider
    pipe._video_config = vcfg

    patch = dit.config.patch_size
    layout = build_packed_sequence([1], latent_frames, lh, lw, audio_latents, patch)
    print(f"  packed sequence: {layout.sequence_length:,} rows")
    sigmas = redraw_sigmas(args.start, args.steps)
    video_sched, audio_sched = MiniMaxH3Scheduler(shift=1.0), MiniMaxH3Scheduler(shift=1.0)
    video_sched.set_timesteps(sigmas=sigmas)
    audio_sched.set_timesteps(sigmas=sigmas)
    table, plan = pipe._row_timestep_plan(layout, video_sched.timesteps, audio_sched.timesteps)
    pipe._ensure_cache(table, True, True)

    mx.random.seed(seed)
    noise = mx.random.normal(upscaled.shape).astype(mx.float32)
    audio_noise = mx.random.normal(clean_audio.shape).astype(mx.float32)
    rows = patchify_video_latents(video_sched.scale_noise(upscaled, 1.0 - sigmas[0], noise), patch)
    del noise, upscaled
    embeds = mx.zeros((1, 1, TEXT_DIM), dtype=mx.bfloat16)
    for i, t in enumerate(video_sched.timesteps.tolist()):
        step_started = time.perf_counter()
        audio_rows = video_sched.scale_noise(clean_audio, t, audio_noise)
        video_pred, _ = dit(
            rows[None].astype(mx.bfloat16), audio_rows[None].astype(mx.bfloat16), embeds, table, plan[i],
            layout.token_tags, layout.position_ids, layout.video_indices, layout.audio_indices,
            layout.text_indices, modulation_cache=pipe._cache, block_provider=provider,
        )
        rows = video_sched.step(video_pred[0].astype(mx.float32), float(t), rows)
        mx.eval(rows)
        print(f"  step {i + 1}/{len(sigmas) - 1} (sigma {sigmas[i]:.3f}) {time.perf_counter() - step_started:.0f}s",
              flush=True)
    rows = mx.array(np.array(rows))
    pipe._cache = None
    pipe._block_provider = None
    del dit, provider, video_pred
    pipe.dit = None
    mx.clear_cache()

    pipe.video_vae = load_video_vae(args.checkpoint / "video_vae")
    video = pipe._decode_video(rows, latent_frames, lh, lw)[:count]
    del pipe
    mx.clear_cache()
    print(f"  chunk done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    return video


def decode(video_vae, latent, latent_mean, latent_std) -> np.ndarray:
    """Normalized ``(1, C, T, H, W)`` latent -> ``(F, H, W, 3)`` uint8 frames."""
    import mlx.core as mx
    from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD

    latent = latent * latent_std.reshape(1, -1, 1, 1, 1) + latent_mean.reshape(1, -1, 1, 1, 1)
    frames = np.array(video_vae.decode(latent.astype(mx.float32)))
    frames = frames * np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    frames = frames + np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    return (np.clip(frames, 0.0, 1.0)[0].transpose(1, 2, 3, 0) * 255.0 + 0.5).astype(np.uint8)


def write(video: np.ndarray, audio_source: Path | None, output: Path, ffmpeg: str, fps: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = video.shape[1:3]
    with tempfile.TemporaryDirectory(prefix="h3-upscale-") as tmp:
        partial = Path(tmp) / output.name
        command = [
            ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", f"{fps:g}", "-i", "-",
        ]
        if audio_source is not None:
            command += ["-i", str(audio_source), "-map", "0:v", "-map", "1:a", "-c:a", "copy"]
        command += ["-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(partial)]
        subprocess.run(command, input=video.tobytes(), check=True)
        partial.replace(output)


if __name__ == "__main__":
    main()
