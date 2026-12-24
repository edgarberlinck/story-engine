"""Music and sound effects (Suno Bark) and source separation (demucs)."""

from pathlib import Path

import numpy as np

from generators.common import local_model_path, release_memory

SEPARATION_MODEL = "htdemucs"
CROSSFADE_SECONDS = 1.5


def bark(text: str, output: Path, *, preset: str | None = None, seed: int = 42) -> Path:
    """Render Bark ``text`` (about 13 s at most) to a 24 kHz WAV.

    Bark reads text and follows cues such as ``[laughs]``, ``[sighs]`` or
    ``[gasps]``; text between ``♪`` is sung or played as music.
    """
    import soundfile
    import torch
    from transformers import AutoProcessor, BarkModel

    from models import get_device

    path = local_model_path("music", "bark")
    device = get_device()
    model = None
    try:
        processor = AutoProcessor.from_pretrained(path)
        model = BarkModel.from_pretrained(path, torch_dtype=torch.float32).to(device)
        torch.manual_seed(seed)
        inputs = processor(text, voice_preset=preset).to(device)
        with torch.inference_mode():
            audio = model.generate(**inputs, do_sample=True, fine_temperature=0.5, coarse_temperature=0.7)
        sample_rate = model.generation_config.sample_rate
        wav = audio.cpu().numpy().squeeze().astype(np.float32)
    finally:
        del model
        release_memory()
    soundfile.write(output, wav, sample_rate)
    return output


def music(prompt: str, output: Path, *, seconds: float | None = None, seed: int = 42) -> Path:
    """Instrumental music from a description, looped to ``seconds`` if given.

    Bark often adds vocals to music, so they are separated out and dropped.
    """
    import soundfile

    raw = bark(f"♪ [{prompt}] ♪", output.with_name(f"{output.stem}-bark.wav"), seed=seed)
    _, accompaniment, sample_rate = separate(raw)
    if seconds:
        accompaniment = loop(accompaniment, sample_rate, seconds)
    soundfile.write(output, accompaniment, sample_rate)
    return output


def loop(audio: np.ndarray, sample_rate: int, seconds: float) -> np.ndarray:
    """Repeat ``audio`` (samples, channels) with crossfades to exactly ``seconds``."""
    target = int(round(seconds * sample_rate))
    fade = min(int(CROSSFADE_SECONDS * sample_rate), len(audio) // 4)
    result = audio
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    while len(result) < target:
        if not fade:
            result = np.concatenate([result, audio])
            continue
        overlap = result[-fade:] * (1 - ramp) + audio[:fade] * ramp
        result = np.concatenate([result[:-fade], overlap, audio[fade:]])
    return result[:target]


def separate(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Split audio into ``(vocals, everything else)``, both (samples, 2) float32."""
    import soundfile
    import torch
    import torchaudio.functional
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    from models import get_device

    wav, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    mix = torch.from_numpy(wav.T.copy())
    if mix.shape[0] == 1:
        mix = mix.repeat(2, 1)
    model = None
    try:
        model = get_model(SEPARATION_MODEL)
        model.eval()
        if sample_rate != model.samplerate:
            mix = torchaudio.functional.resample(mix, sample_rate, model.samplerate)
            sample_rate = model.samplerate
        mono = mix.mean(0)
        mean, std = mono.mean(), mono.std() + 1e-8
        with torch.inference_mode():
            stems = apply_model(model, ((mix - mean) / std)[None], device=get_device(), progress=False)[0]
        stems = stems.cpu() * std + mean
        vocals_index = model.sources.index("vocals")
        vocals = stems[vocals_index]
        rest = stems.sum(0) - vocals
    finally:
        del model
        release_memory()
    return vocals.numpy().T.copy(), rest.numpy().T.copy(), sample_rate
