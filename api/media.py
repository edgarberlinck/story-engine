"""Stateless media generation shared by the HTTP API and the MCP server.

Every operation takes a JSON-like payload, generates into a temporary
directory and returns ``(bytes, content_type)``. Nothing is persisted.

Images (``reference``, ``end_reference`` and ``characters[].image``) are
base64 strings or data URLs. The MCP server also accepts absolute local file paths.
"""

import base64
import binascii
import io
import os
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

MAX_CHARACTERS = 6
MAX_SHOTS = 4
MAX_LINES = 8
MAX_MUSIC_SECONDS = 120
MAX_UPSCALE_SECONDS = 60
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


def _image_bytes(value, field: str, allow_paths: bool, kind: str = "image") -> bytes:
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest(f"{field} must be a base64 {kind}")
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
    seed = optional_int(payload, "seed", 42, 0, 2**32 - 1)
    from generators import image

    with _workdir() as tmp:
        workdir = Path(tmp)
        inputs = read_inputs({"reference": payload.get("reference")}, workdir, allow_paths)
        subject = f"Character design sheet for {name}" if name else "Character design sheet"
        output = workdir / "character.png"
        _stage("rendering character sheet (FLUX.2 Klein)")
        if inputs.reference:
            image.image_from_references(
                f"{subject}: {prompt}. Use image 1 as the reference for the "
                f"character's identity, face, hair, body and outfit. {SHEET_LAYOUT}",
                [inputs.reference], output, seed=seed,
            )
        else:
            image.text_to_image(f"{subject}: {prompt}. {SHEET_LAYOUT}", output, seed=seed)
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


def _shots(payload: dict) -> list[tuple[str, float]]:
    """``(prompt, seconds)`` for each shot: one ``prompt`` or a list of ``shots``."""
    from generators.video import MAX_SECONDS, MIN_SECONDS, shot_lengths

    shots = payload.get("shots")
    if shots is None:
        prompt = required_text(payload, "prompt")
        seconds = optional_number(payload, "duration", 10, MIN_SECONDS, MAX_SECONDS * MAX_SHOTS)
        return [(prompt, length) for length in shot_lengths(seconds)]
    if payload.get("prompt") is not None or payload.get("duration") is not None:
        raise InvalidRequest("use either prompt/duration or shots")
    if not isinstance(shots, list) or not 1 <= len(shots) <= MAX_SHOTS:
        raise InvalidRequest(f"shots must be a list of 1 to {MAX_SHOTS} objects with prompt and duration")
    parsed = []
    for shot in shots:
        if not isinstance(shot, dict):
            raise InvalidRequest("each shot must be an object with prompt and duration")
        parsed.append(
            (required_text(shot, "prompt"), optional_number(shot, "duration", 10, MIN_SECONDS, MAX_SECONDS))
        )
    return parsed


def _speech_lines(payload: dict) -> list[dict]:
    speech = payload.get("speech")
    if speech is None:
        return []
    if isinstance(speech, dict):
        speech = [speech]
    if not isinstance(speech, list) or not 1 <= len(speech) <= MAX_LINES:
        raise InvalidRequest(f"speech must be a list of 1 to {MAX_LINES} lines with text and voice")
    lines = []
    for line in speech:
        if not isinstance(line, dict):
            raise InvalidRequest("each speech line must be an object with text and voice")
        lines.append({
            "text": required_text(line, "text"),
            "voice": required_text(line, "voice"),
            "language": optional_text(line, "language", "English"),
        })
    return lines


def _with_dialogue(prompt: str, lines: list[dict]) -> str:
    """Make sure the video model speaks every line, so the dub lines up with mouths."""
    from generators.audio import _without_cues

    missing = [_without_cues(line["text"]) for line in lines]
    missing = [text for text in missing if text and text not in prompt]
    if not missing:
        return prompt
    return prompt + " Dialogue, in order: " + " ".join(f'"{text}"' for text in missing)


def optional_number(payload: dict, key: str, default: float, low: float, high: float) -> float:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise InvalidRequest(f"{key} must be a number between {low:g} and {high:g}")
    return float(value)


def generate_video(payload: dict, allow_paths: bool = False):
    """Video with native sound (MiniMax-H3), optionally re-voiced and with music.

    The first frame is ``reference``; with character sheets, one is composed
    from them (and the reference, if any). ``end_reference`` is the last frame.
    Longer videos are generated as shots, each continuing from the last frame
    of the previous one. ``speech`` lines replace the model's own voices with
    designed ones (Drama 3), and ``music`` adds a Bark score underneath.
    """
    shots = _shots(payload)
    lines = _speech_lines(payload)
    music_prompt = optional_text(payload, "music")
    seed = optional_int(payload, "seed", 42, 0, 2**32 - 1)
    if lines and len(shots) == 1:
        shots = [(_with_dialogue(shots[0][0], lines), shots[0][1])]
    from generators import av, image, video

    with _workdir() as tmp:
        workdir = Path(tmp)
        inputs = read_inputs(payload, workdir, allow_paths)
        last = None
        if payload.get("end_reference") is not None:
            data = _image_bytes(payload["end_reference"], "end_reference", allow_paths)
            last = _save_image(data, "end_reference", workdir / "end_reference.png")
        first = inputs.reference
        if inputs.characters:
            _stage("composing the first frame (FLUX.2 Klein)")
            first = image.image_from_references(
                reference_prompt(shots[0][0], inputs), inputs.images,
                workdir / "frame.png", seed=seed, width=video.WIDTH, height=video.HEIGHT,
            )

        clips = []
        for index, (prompt, seconds) in enumerate(shots):
            if index:
                first = av.last_frame(clips[-1], workdir / f"shot{index}-first.png")
            _stage(
                f"animating shot {index + 1}/{len(shots)}, {seconds:g} s "
                f"(MiniMax-H3, about {video.estimate_minutes(seconds)} min)"
            )
            clips.append(video.animate(
                prompt, workdir / f"shot{index}.mp4", seconds=seconds, first=first,
                last=last if index == len(shots) - 1 else None, seed=seed + index,
            ))
        result = av.concat(clips, workdir / "video.mp4")

        if lines:
            from generators import audio, dub

            spoken, voices = [], {}
            for index, line in enumerate(lines):
                _stage(f"speaking line {index + 1}/{len(lines)} (Qwen3-TTS voice + Drama 3)")
                spoken.append(audio.speak(
                    line["text"], line["voice"], workdir / f"line{index}.wav",
                    language=line["language"], seed=seed, voices=voices,
                ))
            _stage("dubbing (demucs)")
            languages = {line["language"] for line in lines}
            result = dub.dub(
                result, spoken, workdir / "dubbed.mp4", texts=[line["text"] for line in lines],
                language=languages.pop() if len(languages) == 1 else None,
            )
        if music_prompt:
            from generators import sound

            _stage("composing music (Bark, a few minutes)")
            score = sound.music(music_prompt, workdir / "music.wav", seconds=av.duration(result), seed=seed)
            result = av.add_music(result, score, workdir / "final.mp4")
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


def generate_sound(payload: dict, allow_paths: bool = False):
    """Music or a sound effect from text (Suno Bark), as WAV.

    With ``music``, ``prompt`` describes instrumental music (vocals are
    removed) and ``duration`` loops it. Otherwise ``prompt`` is Bark text:
    non-verbal cues such as ``[laughs]``, ``[sighs]`` or ``[gasps]`` and short
    exclamations, in the voice of ``preset`` (e.g. ``v2/en_speaker_6``).
    """
    prompt = required_text(payload, "prompt")
    music = payload.get("music", False)
    if not isinstance(music, bool):
        raise InvalidRequest("music must be a boolean")
    seed = optional_int(payload, "seed", 42, 0, 2**32 - 1)
    preset = optional_text(payload, "preset")
    seconds = None
    if payload.get("duration") is not None:
        if not music:
            raise InvalidRequest("duration only applies to music")
        seconds = optional_number(payload, "duration", 10, 1, MAX_MUSIC_SECONDS)
    from generators import sound

    with _workdir() as tmp:
        output = Path(tmp) / "sound.wav"
        if music:
            if preset:
                raise InvalidRequest("preset does not apply to music")
            _stage("composing music (Bark + demucs, a few minutes)")
            sound.music(prompt, output, seconds=seconds, seed=seed)
        else:
            _stage("generating sound (Bark, a few minutes)")
            sound.bark(prompt, output, preset=preset, seed=seed)
        return output.read_bytes(), "audio/wav"


def generate_upscale(payload: dict, allow_paths: bool = False):
    """Re-draw a video at 1312x768 (SOLRICKS MiniMax-H3 upscaler), keeping its audio.

    Meant for a finished MiniMax-H3 video (768x448, 24 fps). Other videos are
    first scaled, center-cropped and resampled to that canvas (448x768 when
    portrait). At most MAX_UPSCALE_SECONDS long.
    """
    data = _image_bytes(payload.get("video"), "video", allow_paths, kind="video")
    seed = optional_int(payload, "seed", 42, 0, 2**32 - 1)
    from generators import av, video

    with _workdir() as tmp:
        workdir = Path(tmp)
        source = workdir / "input.mp4"
        source.write_bytes(data)
        try:
            width, height, fps = av.video_info(source)
            seconds = av.duration(source)
        except (subprocess.CalledProcessError, KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
            raise InvalidRequest("video must contain a valid video") from exc
        if seconds > MAX_UPSCALE_SECONDS:
            raise InvalidRequest(f"video must be at most {MAX_UPSCALE_SECONDS} s long")
        canvas = video.upscale_source(width, height)
        if (width, height) != canvas or abs(fps - video.FPS) > 0.01:
            _stage(f"conforming the video to {canvas[0]}x{canvas[1]}, {video.FPS} fps")
            source = av.conform(source, workdir / "conformed.mp4", *canvas, video.FPS)
        _stage(
            f"upscaling {seconds:.0f} s to {video.UPSCALED_WIDTH}x{video.UPSCALED_HEIGHT} "
            f"(MiniMax-H3 upscaler, about {video.estimate_upscale_minutes(seconds)} min)"
        )
        return video.upscale(source, workdir / "upscaled.mp4", seed=seed).read_bytes(), "video/mp4"


OPERATIONS = {
    "character": generate_character,
    "scene": generate_scene,
    "video": generate_video,
    "upscale": generate_upscale,
    "voice": generate_voice,
    "sound": generate_sound,
}
