"""Speech: Qwen3-TTS VoiceDesign designs a voice, Fish Audio Drama 3 speaks with it."""

import logging
import re
import subprocess
from pathlib import Path

from generators.common import DATA_DIR, ROOT, local_model_path, release_memory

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
    text: str, voice: str, output: Path, *, language: str = "English", seed: int = 42,
    voices: dict | None = None,
) -> Path:
    """Speak ``text`` in a new voice designed from the ``voice`` description.

    Qwen3-TTS designs the voice. When Fish Audio Drama 3 is installed, it clones
    that voice from a short sample and speaks ``text``, following inline delivery
    cues such as ``[sighs]`` or ``[laughs]``; otherwise Qwen3-TTS speaks the text
    with the cues removed. Passing the same ``voices`` dict to several calls
    reuses each designed voice, so a character keeps one voice across lines.
    """
    runtime = _drama_runtime()
    if runtime is None:
        return _design_voice(_without_cues(text), voice, output, language)

    sample = VOICE_SAMPLES.get(language, VOICE_SAMPLES["English"])
    voices = {} if voices is None else voices
    reference = voices.get((voice, language))
    if reference is None or not reference.is_file():
        reference = _design_voice(sample, voice, output.with_name(f"{output.stem}-voice.wav"), language)
        voices[(voice, language)] = reference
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
