"""Stateless media generation shared by the HTTP API and the MCP server.

Every operation takes a JSON-like payload, generates into a temporary
directory and returns ``(bytes, content_type)``. Nothing is persisted.

Images (``reference`` and ``characters[].image``) are base64 strings or data
URLs. The MCP server also accepts absolute local file paths.
"""

import base64
import binascii
import io
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

CHARACTER_MODELS = ("flux_dev", "flux_klein")
MAX_CHARACTERS = 6
MAX_IMAGE_PIXELS = 4096 * 4096
SHEET_LAYOUT = (
    "Show the same character in consistent full-body front, side and back "
    "views, with a detailed face view, on a plain background."
)


class InvalidRequest(ValueError):
    pass


_progress = threading.local()


def set_stage_callback(callback) -> None:
    """Report progress of operations on this thread to ``callback(stage)``."""
    _progress.callback = callback


def _stage(text: str) -> None:
    callback = getattr(_progress, "callback", None)
    if callback:
        callback(text)


@dataclass
class Inputs:
    """Validated request images, written as PNGs into a temporary directory."""

    workdir: Path
    reference: Path | None
    characters: list[tuple[str, Path]]

    @property
    def images(self) -> list[Path]:
        return ([self.reference] if self.reference else []) + [
            path for _, path in self.characters
        ]


def required_text(payload: dict, key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest(f"{key} must be a non-empty string")
    return value.strip()


def optional_text(payload: dict, key: str, default: str | None = None) -> str | None:
    value = payload.get(key)
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest(f"{key} must be a non-empty string")
    return value.strip()


def optional_int(payload: dict, key: str, default: int, low: int, high: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise InvalidRequest(f"{key} must be an integer between {low} and {high}")
    return value


def _image_bytes(value, field: str, allow_paths: bool) -> bytes:
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest(f"{field} must be a base64 image")
    value = value.strip()
    if allow_paths and os.path.isabs(value) and os.path.isfile(value):
        return Path(value).read_bytes()
    if value.startswith("data:"):
        value = value.partition(",")[2]
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        message = f"{field} must be valid base64"
        if allow_paths:
            message += " or an absolute path to an existing file"
        raise InvalidRequest(message) from exc


def _save_image(data: bytes, field: str, destination: Path) -> Path:
    from PIL import Image, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            image.convert("RGB").save(destination, format="PNG")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidRequest(f"{field} must contain a valid image") from exc
    return destination


def read_inputs(payload: dict, workdir: Path, allow_paths: bool) -> Inputs:
    reference = None
    if payload.get("reference") is not None:
        data = _image_bytes(payload["reference"], "reference", allow_paths)
        reference = _save_image(data, "reference", workdir / "reference.png")

    characters = payload.get("characters") or []
    if not isinstance(characters, list) or len(characters) > MAX_CHARACTERS:
        raise InvalidRequest(f"characters must be a list of at most {MAX_CHARACTERS} items")
    parsed = []
    for index, character in enumerate(characters):
        field = f"characters[{index}]"
        if not isinstance(character, dict):
            raise InvalidRequest(f"{field} must be an object with name and image")
        name = required_text(character, "name")
        data = _image_bytes(character.get("image"), f"{field}.image", allow_paths)
        parsed.append(
            (name, _save_image(data, f"{field}.image", workdir / f"character_{index}.png"))
        )
    return Inputs(workdir, reference, parsed)


def reference_prompt(prompt: str, inputs: Inputs) -> str:
    """Tell the model which reference image is which."""
    lines = []
    number = 1
    if inputs.reference:
        lines.append(
            f"Image {number} is the scene reference: follow its setting, "
            "composition, lighting and visual style."
        )
        number += 1
    for name, _ in inputs.characters:
        lines.append(f"Image {number} is the character sheet of {name}.")
        number += 1
    if inputs.characters:
        lines.append(
            "Keep each character's face, hair, body, clothing and colors "
            "exactly as in their character sheet."
        )
    return " ".join(lines + [prompt])


def _workdir():
    return tempfile.TemporaryDirectory(prefix="story-engine-")


def generate_character(payload: dict, allow_paths: bool = False):
    """Character sheet from a description and, optionally, a reference image."""
    prompt = required_text(payload, "prompt")
    name = optional_text(payload, "name")
    from generators import image

    with _workdir() as tmp:
        workdir = Path(tmp)
        inputs = read_inputs({"reference": payload.get("reference")}, workdir, allow_paths)
        subject = f"Character design sheet for {name}" if name else "Character design sheet"
        output = workdir / "character.png"
        if inputs.reference:
            model = optional_text(payload, "model", "flux_klein")
            if model != "flux_klein":
                raise InvalidRequest("a reference image requires model flux_klein")
            _stage("rendering image (FLUX.2 Klein)")
            image.image_from_references(
                f"{subject}: {prompt}. Use image 1 as the reference for the "
                f"character's identity, face, hair, body and outfit. {SHEET_LAYOUT}",
                [inputs.reference], output,
            )
        else:
            model = optional_text(payload, "model", "flux_dev")
            if model not in CHARACTER_MODELS:
                raise InvalidRequest(f"model must be one of: {', '.join(CHARACTER_MODELS)}")
            _stage("rendering character sheet (FLUX.1-dev, a few minutes)")
            image.text_to_image(f"{subject}: {prompt}. {SHEET_LAYOUT}", output, model=model)
        return output.read_bytes(), "image/png"


def generate_scene(payload: dict, allow_paths: bool = False):
    """Scene image conditioned on a scene reference and/or character sheets."""
    prompt = required_text(payload, "prompt")
    width = optional_int(payload, "width", 1024, 256, 2048)
    height = optional_int(payload, "height", 1024, 256, 2048)
    if width % 16 or height % 16:
        raise InvalidRequest("width and height must be multiples of 16")
    from generators import image

    with _workdir() as tmp:
        workdir = Path(tmp)
        inputs = read_inputs(payload, workdir, allow_paths)
        if not inputs.images:
            raise InvalidRequest("a scene needs a reference and/or characters")
        output = workdir / "scene.png"
        _stage("rendering image (FLUX.2 Klein)")
        image.image_from_references(
            reference_prompt(prompt, inputs), inputs.images, output,
            seed=optional_int(payload, "seed", 42, 0, 2**32 - 1),
            width=width, height=height,
        )
        return output.read_bytes(), "image/png"


def _speech_request(payload: dict) -> dict | None:
    speech = payload.get("speech")
    if speech is None:
        return None
    if not isinstance(speech, dict):
        raise InvalidRequest("speech must be an object with text and voice")
    lip_sync = speech.get("lip_sync", True)
    if not isinstance(lip_sync, bool):
        raise InvalidRequest("speech.lip_sync must be a boolean")
    return {
        "text": required_text(speech, "text"),
        "voice": required_text(speech, "voice"),
        "language": optional_text(speech, "language", "English"),
        "lip_sync": lip_sync,
    }


def generate_video(payload: dict, allow_paths: bool = False):
    """Animate a scene, optionally with lip-synced speech and ambient sound.

    The start frame is ``reference``; without it, one is composed from the
    character sheets. Cosmos conditions on that single frame only.
    """
    prompt = required_text(payload, "prompt")
    seed = optional_int(payload, "seed", 42, 0, 2**32 - 1)
    sound_prompt = optional_text(payload, "sound")
    speech = _speech_request(payload)
    from generators import av, image, video

    with _workdir() as tmp:
        workdir = Path(tmp)
        inputs = read_inputs(payload, workdir, allow_paths)
        if inputs.reference:
            frame = inputs.reference
        elif inputs.characters:
            _stage("composing the start frame (FLUX.2 Klein)")
            frame = image.image_from_references(
                reference_prompt(prompt, inputs), inputs.images,
                workdir / "frame.png", seed=seed,
                width=video.WIDTH, height=video.HEIGHT,
            )
        else:
            raise InvalidRequest("a video needs a reference and/or characters")

        _stage("animating (Cosmos 3, about 7 min)")
        result = video.animate(frame, prompt, workdir / "video.mp4", seed=seed)
        speech_path = None
        if speech:
            from generators import audio

            _stage("speaking (Qwen3-TTS voice + Drama 3)")
            speech_path = audio.speak(
                speech["text"], speech["voice"], workdir / "speech.wav",
                language=speech["language"], seed=seed,
            )
            if speech["lip_sync"]:
                from generators.lipsync import lip_sync

                _stage("lip sync (LatentSync, about 4-5 min per second of speech)")
                result = lip_sync(result, speech_path, workdir / "synced.mp4", seed=seed)
                speech_path = None
            else:
                result = av.add_audio(
                    result, workdir / "spoken.mp4", speech=speech_path, loop_video=True
                )
        if sound_prompt:
            from generators import audio

            _stage("ambient sound (Stable Audio Open, about 1.5 min)")
            sound = audio.ambient_sound(
                sound_prompt, av.duration(result), workdir / "sound.wav"
            )
            result = av.add_audio(result, workdir / "final.mp4", sound=sound)
        return result.read_bytes(), "video/mp4"


def generate_voice(payload: dict, allow_paths: bool = False):
    """Speech in a voice designed from a natural-language description.

    ``text`` may carry inline delivery cues such as ``[sighs]`` or ``[laughs]``.
    """
    text = required_text(payload, "text")
    voice = required_text(payload, "prompt")
    language = optional_text(payload, "language", "English")
    seed = optional_int(payload, "seed", 42, 0, 2**32 - 1)
    from generators import audio

    with _workdir() as tmp:
        _stage("speaking (Qwen3-TTS voice + Drama 3)")
        output = audio.speak(
            text, voice, Path(tmp) / "voice.wav", language=language, seed=seed
        )
        return output.read_bytes(), "audio/wav"


OPERATIONS = {
    "character": generate_character,
    "scene": generate_scene,
    "video": generate_video,
    "voice": generate_voice,
}
