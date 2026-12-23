"""MCP server exposing the same stateless generation operations.

Every tool submits a job and waits up to ``wait_seconds`` for it. Fast
operations return the result directly; slow ones (video) return a job id to
poll with the ``job`` tool, so clients with short tool timeouts keep working.
"""

import base64
import os
import sys
from io import TextIOWrapper
from pathlib import Path
from typing import Annotated

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

from api.jobs import default_queue

DEFAULT_WAIT_SECONDS = 45
MAX_WAIT_SECONDS = 50

mcp = FastMCP(
    "story-engine",
    instructions=(
        "Local media generation. Tools return status 'done' with the result, or "
        "'queued'/'running' with a job_id: call job(job_id) until it is done. "
        "Pass output_path (absolute) to get a file path instead of base64."
    ),
)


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


OUTPUT_HELP = (
    "Absolute file or directory path. The result is saved there and its path "
    "returned instead of base64. Recommended, required in practice for video."
)
WAIT_HELP = f"Seconds to wait for the result before returning a job id (0-{MAX_WAIT_SECONDS})"
OutputPath = Annotated[str | None, Field(description=OUTPUT_HELP)]
WaitSeconds = Annotated[int, Field(description=WAIT_HELP)]


def _report(job) -> dict:
    if job.status == "failed":
        raise ToolError(job.error or "Generation failed")
    info = job.summary()
    if job.status == "done" and job.data is not None:
        info["data_base64"] = base64.b64encode(job.data).decode("ascii")
    elif job.status != "done":
        info["next"] = f"Call job(job_id='{job.id}') to wait for the result"
    return info


async def _wait(job, wait_seconds: int) -> dict:
    timeout = max(0, min(wait_seconds, MAX_WAIT_SECONDS))
    # Wait off the event loop so other requests (polls, pings) are still served.
    await anyio.to_thread.run_sync(job.done.wait, timeout)
    return _report(job)


async def _submit(operation: str, payload: dict, output_path: str | None, wait_seconds: int) -> dict:
    target = None
    if output_path:
        target = Path(output_path).expanduser()
        if not target.is_absolute():
            raise ToolError("output_path must be an absolute path")
    payload = {key: value for key, value in payload.items() if value is not None}
    job = default_queue().submit(operation, payload, allow_paths=True, output_path=target)
    return await _wait(job, wait_seconds)


@mcp.tool()
async def character(
    prompt: str,
    name: str | None = None,
    reference: str | None = None,
    model: str | None = None,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Generate a multi-view character sheet (PNG).

    Without a reference: text-to-image with flux_dev (or flux_klein).
    With a reference image (absolute path, base64 or data URL): flux_klein
    keeps the referenced character's identity.
    """
    payload = {"prompt": prompt, "name": name, "reference": reference, "model": model}
    return await _submit("character", payload, output_path, wait_seconds)


@mcp.tool()
async def scene(
    prompt: str,
    reference: str | None = None,
    characters: list[Character] | None = None,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Generate a scene (PNG) from a scene reference and/or named character sheets.

    Refer to characters by name in the prompt, e.g. "Joana hands Marcão a map".
    """
    payload = {
        "prompt": prompt, "reference": reference, "width": width, "height": height,
        "seed": seed, "characters": [c.model_dump() for c in characters] if characters else None,
    }
    return await _submit("scene", payload, output_path, wait_seconds)


@mcp.tool()
async def video(
    prompt: str,
    reference: str | None = None,
    characters: list[Character] | None = None,
    speech: Speech | None = None,
    sound: str | None = None,
    seed: int | None = None,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Animate a scene into an 832x480 MP4 (Cosmos 3), optionally with sound.

    ``reference`` is the start frame; without it one is composed from the
    character sheets. ``speech`` adds a designed voice, lip-synced by default
    (the clip loops to the speech length). ``sound`` describes ambient sound or
    effects mixed underneath. Takes 10-35 minutes: expect a job id and poll
    job(job_id).
    """
    payload = {
        "prompt": prompt, "reference": reference, "sound": sound, "seed": seed,
        "characters": [c.model_dump() for c in characters] if characters else None,
        "speech": speech.model_dump() if speech else None,
    }
    return await _submit("video", payload, output_path, wait_seconds)


@mcp.tool()
async def voice(
    text: str,
    prompt: str,
    language: str = "English",
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Speak ``text`` in a new voice designed from ``prompt`` (WAV)."""
    payload = {"text": text, "prompt": prompt, "language": language}
    return await _submit("voice", payload, output_path, wait_seconds)


@mcp.tool()
async def job(
    job_id: str,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Wait for a generation job and return its status, stage and result."""
    found = default_queue().get(job_id)
    if found is None:
        raise ToolError(f"Unknown or expired job: {job_id}")
    return await _wait(found, wait_seconds)


def run_stdio() -> None:
    """Serve MCP on a private copy of stdout.

    File descriptor 1 is pointed at stderr so prints and model subprocesses
    (Cosmos, LatentSync, ffmpeg) can never corrupt the protocol stream.
    """
    from mcp.server.stdio import stdio_server

    protocol = TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8")
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    async def serve():
        async with stdio_server(stdout=anyio.wrap_file(protocol)) as (read, write):
            await mcp._mcp_server.run(read, write, mcp._mcp_server.create_initialization_options())

    anyio.run(serve)


if __name__ == "__main__":
    run_stdio()
