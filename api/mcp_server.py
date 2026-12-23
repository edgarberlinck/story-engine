"""MCP stdio server exposing the same stateless generation operations."""

import base64
import contextlib
import sys
import threading
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from api import media

mcp = FastMCP("story-engine")
_generation_lock = threading.Lock()
EXTENSIONS = {"image/png": ".png", "video/mp4": ".mp4", "audio/wav": ".wav"}


class Character(BaseModel):
    name: str = Field(description="Character name used in the prompt, e.g. Joana")
    image: str = Field(description="Character sheet: absolute file path, base64 or data URL")


class Speech(BaseModel):
    text: str = Field(description="Words the character says")
    voice: str = Field(description="Natural-language description of the voice")
    language: str = "English"
    lip_sync: bool = Field(
        True, description="Lip-sync the most prominent face; needs a visible face"
    )


def _call(operation, payload: dict, output_path: str | None) -> dict:
    payload = {key: value for key, value in payload.items() if value is not None}
    # Generators print progress; stdout is reserved for MCP messages.
    with _generation_lock, contextlib.redirect_stdout(sys.stderr):
        data, content_type = operation(payload, allow_paths=True)
    if output_path:
        path = Path(output_path).expanduser()
        if path.is_dir():
            path = path / f"{operation.__name__.removeprefix('generate_')}{EXTENSIONS[content_type]}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return {"content_type": content_type, "path": str(path.resolve())}
    return {
        "content_type": content_type,
        "data_base64": base64.b64encode(data).decode("ascii"),
    }


OUTPUT_HELP = "Save to this file or directory and return its path instead of base64"


@mcp.tool()
def character(
    prompt: str,
    name: str | None = None,
    reference: str | None = None,
    model: str | None = None,
    output_path: str | None = Field(None, description=OUTPUT_HELP),
) -> dict:
    """Generate a multi-view character sheet (PNG).

    Without a reference: text-to-image with flux_dev (or flux_klein).
    With a reference image (file path, base64 or data URL): flux_klein keeps
    the referenced character's identity.
    """
    payload = {"prompt": prompt, "name": name, "reference": reference, "model": model}
    return _call(media.generate_character, payload, output_path)


@mcp.tool()
def scene(
    prompt: str,
    reference: str | None = None,
    characters: list[Character] | None = None,
    width: int = 1024,
    height: int = 1024,
    output_path: str | None = Field(None, description=OUTPUT_HELP),
) -> dict:
    """Generate a scene (PNG) from a scene reference and/or named character sheets.

    Refer to characters by name in the prompt, e.g. "Joana hands Marcão a map".
    """
    payload = {
        "prompt": prompt, "reference": reference, "width": width, "height": height,
        "characters": [c.model_dump() for c in characters] if characters else None,
    }
    return _call(media.generate_scene, payload, output_path)


@mcp.tool()
def video(
    prompt: str,
    reference: str | None = None,
    characters: list[Character] | None = None,
    speech: Speech | None = None,
    sound: str | None = None,
    output_path: str | None = Field(None, description=OUTPUT_HELP),
) -> dict:
    """Animate a scene into an MP4 (Cosmos 3, 2 s at 832x480), optionally with sound.

    ``reference`` is the start frame; without it one is composed from the
    character sheets. ``speech`` adds a designed voice, lip-synced by default
    (the clip loops to the speech length). ``sound`` describes ambient sound or
    effects mixed underneath. Slow: expect several minutes or more.
    """
    payload = {
        "prompt": prompt, "reference": reference, "sound": sound,
        "characters": [c.model_dump() for c in characters] if characters else None,
        "speech": speech.model_dump() if speech else None,
    }
    return _call(media.generate_video, payload, output_path)


@mcp.tool()
def voice(
    text: str,
    prompt: str,
    language: str = "English",
    output_path: str | None = Field(None, description=OUTPUT_HELP),
) -> dict:
    """Speak ``text`` in a new voice designed from ``prompt`` (WAV)."""
    payload = {"text": text, "prompt": prompt, "language": language}
    return _call(media.generate_voice, payload, output_path)


if __name__ == "__main__":
    mcp.run(transport="stdio")
