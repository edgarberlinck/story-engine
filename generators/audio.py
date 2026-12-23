"""Speech (Qwen3-TTS VoiceDesign + Fish Audio Drama 3) and ambient sound (Stable Audio Open)."""

import logging
import re
import subprocess
from pathlib import Path

import numpy as np

from generators.common import DATA_DIR, ROOT, local_model_path, release_memory

MAX_SOUND_SECONDS = 47.0
DRAMA_MODEL = "fish_drama3"
DELIVERY_CUE = re.compile(r"\s*\[[^\[\]]+\]\s*")
# Read by the designed voice so Drama 3 has a reference clip and transcript to clone.
VOICE_SAMPLES = {
    "Portuguese": "Oi! Que bom te ver por aqui. Hoje eu quero te contar uma história curta, então presta atenção.",
    "English": "Hi! It's good to see you here. Today I want to tell you a short story, so listen closely.",
    "Spanish": "¡Hola! Qué bueno verte por aquí. Hoy quiero contarte una historia corta, así que presta atención.",
    "French": (
        "Salut ! Ça me fait plaisir de te voir. "
        "Aujourd'hui, je veux te raconter une petite histoire, alors écoute bien."
    ),
    "German": "Hallo! Schön, dich hier zu sehen. Heute möchte ich dir eine kurze Geschichte erzählen, also hör gut zu.",
    "Italian": "Ciao! Che bello vederti qui. Oggi voglio raccontarti una breve storia, quindi ascolta bene.",
    "Russian": "Привет! Рад тебя видеть. Сегодня я хочу рассказать тебе короткую историю, так что слушай внимательно.",
    "Japanese": "こんにちは！会えてうれしいです。今日は短いお話をしたいので、よく聞いてくださいね。",
    "Korean": "안녕하세요! 여기서 만나서 반가워요. 오늘은 짧은 이야기를 하나 들려줄게요, 잘 들어 보세요.",
    "Chinese": "你好！很高兴在这里见到你。今天我想给你讲一个小故事，请仔细听。",
}

logger = logging.getLogger(__name__)


def speak(
    text: str, voice: str, output: Path, *, language: str = "English", seed: int = 42
) -> Path:
    """Speak ``text`` in a new voice designed from the ``voice`` description.

    Qwen3-TTS designs the voice. When Fish Audio Drama 3 is installed, it clones
    that voice from a short sample and speaks ``text``, following inline delivery
    cues such as ``[sighs]`` or ``[laughs]``; otherwise Qwen3-TTS speaks the text
    with the cues removed.
    """
    runtime = _drama_runtime()
    if runtime is None:
        return _design_voice(_without_cues(text), voice, output, language)

    sample = VOICE_SAMPLES.get(language, VOICE_SAMPLES["English"])
    reference = _design_voice(sample, voice, output.with_name(f"{output.stem}-voice.wav"), language)
    python, model_dir = runtime
    try:
        subprocess.run(
            [
                str(python), str(ROOT / "scripts" / "run_drama3.py"),
                "--model-dir", str(model_dir),
                "--text", text,
                "--output", str(output),
                "--ref-audio", str(reference),
                "--ref-text", sample,
                "--seed", str(seed),
            ],
            check=True,
        )
    except subprocess.CalledProcessError as error:
        logger.warning("Drama 3 failed (%s); speaking with Qwen3-TTS instead", error)
        return _design_voice(_without_cues(text), voice, output, language)
    if not output.is_file():
        raise RuntimeError("Drama 3 did not produce speech")
    return output


def _drama_runtime() -> tuple[Path, Path] | None:
    """The Drama 3 interpreter and weights, if both are installed."""
    from models import MODEL_PATHS

    python = DATA_DIR / ".venv-drama" / "bin" / "python"
    model_dir = DATA_DIR / MODEL_PATHS["text_to_speech"] / DRAMA_MODEL
    if python.is_file() and (model_dir / "config.json").is_file():
        return python, model_dir
    return None


def _without_cues(text: str) -> str:
    return DELIVERY_CUE.sub(" ", text).strip()


def _design_voice(text: str, voice: str, output: Path, language: str) -> Path:
    """Speak ``text`` with Qwen3-TTS in a voice designed from ``voice``."""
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
