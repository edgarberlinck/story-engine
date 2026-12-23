"""Speech (Qwen3-TTS VoiceDesign) and ambient sound (Stable Audio Open)."""

from pathlib import Path

import numpy as np

from generators.common import local_model_path, release_memory

MAX_SOUND_SECONDS = 47.0


def speak(text: str, voice: str, output: Path, *, language: str = "English") -> Path:
    """Speak ``text`` in a new voice designed from the ``voice`` description."""
    import soundfile
    from qwen_tts import Qwen3TTSModel

    from models import get_device

    device = get_device()
    model = None
    try:
        model = Qwen3TTSModel.from_pretrained(
            str(local_model_path("text_to_speech", "qwen3_tts_voicedesign")),
            device_map=device,
            dtype="float32" if device == "cpu" else "float16",
            attn_implementation="sdpa",
        )
        wavs, sample_rate = model.generate_voice_design(
            text=text, instruct=voice, language=language, non_streaming_mode=True
        )
    finally:
        del model
        release_memory()
    soundfile.write(output, wavs[0], sample_rate)
    return output


def _cover_all_sigmas(scheduler) -> None:
    """Build the Brownian noise tree over every sigma the scheduler visits.

    diffusers builds it on [config.sigma_min, config.sigma_max], but the final
    step goes to sigma 0 (and the first can round above sigma_max); torchsde
    then bisects towards the out-of-range time until it hits RecursionError.
    """
    import torch
    from diffusers.schedulers.scheduling_dpmsolver_sde import BrownianTreeNoiseSampler

    step = scheduler.step

    def covered_step(model_output, *args, generator=None, **kwargs):
        if scheduler.noise_sampler is None:
            seed = generator.initial_seed() if isinstance(generator, torch.Generator) else None
            scheduler.noise_sampler = BrownianTreeNoiseSampler(
                model_output,
                sigma_min=float(scheduler.sigmas.min()),
                sigma_max=float(scheduler.sigmas.max()),
                seed=seed,
            )
        return step(model_output, *args, generator=generator, **kwargs)

    scheduler.step = covered_step


def ambient_sound(prompt: str, seconds: float, output: Path) -> Path:
    """Generate ambient sound/effects for ``seconds`` (at most 47 s)."""
    import soundfile
    from diffusers import StableAudioPipeline

    from models import get_model_config

    seconds = min(max(seconds, 1.0), MAX_SOUND_SECONDS)
    device, dtype = get_model_config("sound_effects")
    pipe = None
    try:
        pipe = StableAudioPipeline.from_pretrained(
            str(local_model_path("sound_effects", "stable_audio_open")),
            torch_dtype=dtype,
            local_files_only=True,
        ).to(device)
        _cover_all_sigmas(pipe.scheduler)
        audio = pipe(
            prompt=prompt,
            negative_prompt="Low quality, music, speech.",
            num_inference_steps=100,
            audio_start_in_s=0.0,
            audio_end_in_s=seconds,
            num_waveforms_per_prompt=1,
        ).audios[0]
        sample_rate = pipe.vae.sampling_rate
    finally:
        del pipe
        release_memory()
    # (channels, samples) -> (samples, channels)
    soundfile.write(output, np.ascontiguousarray(audio.float().cpu().numpy().T), sample_rate)
    return output
