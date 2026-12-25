"""MCP server exposing the same stateless generation operations.

Every tool submits a job and waits up to ``wait_seconds`` for it. Fast
operations return the result directly; slow ones (video) return a job id to
poll with the ``job`` tool, so clients with short tool timeouts keep working.

With ``STORY_ENGINE_URL`` set (``story-engine mcp``), jobs run in the
installed service, which owns the GPU; otherwise they run in this process.
"""

import base64
import os
import sys
from io import TextIOWrapper
from pathlib import Path
from typing import Annotated

import anyio
import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

from api.jobs import default_queue, save_result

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
    text: str = Field(description="One spoken line; may carry cues such as [sighs] or [laughs]")
    voice: str = Field(description="Natural-language description of the speaker's voice")
    language: str = "English"


class Shot(BaseModel):
    prompt: str = Field(description="What happens in this shot, with dialogue in quotes")
    duration: float = Field(10, description="Seconds, 5-15")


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
    timeout = _clamp(wait_seconds)
    # Wait off the event loop so other requests (polls, pings) are still served.
    await anyio.to_thread.run_sync(job.done.wait, timeout)
    return _report(job)


def _clamp(wait_seconds: int) -> int:
    return max(0, min(wait_seconds, MAX_WAIT_SECONDS))


def _service_url() -> str | None:
    return os.environ.get("STORY_ENGINE_URL") or None


async def _submit(operation: str, payload: dict, output_path: str | None, wait_seconds: int) -> dict:
    target = None
    if output_path:
        target = Path(output_path).expanduser()
        if not target.is_absolute():
            raise ToolError("output_path must be an absolute path")
    payload = {key: value for key, value in payload.items() if value is not None}
    if _service_url():
        return await _remote_submit(operation, payload, target, wait_seconds)
    job = default_queue().submit(operation, payload, allow_paths=True, output_path=target)
    return await _wait(job, wait_seconds)


# Remote mode: the service only accepts base64 images and returns bytes, so
# this process reads input files and writes results to output_path itself.
_remote_targets: dict[str, Path | None] = {}
_remote_saved: dict[str, dict] = {}


def _inline_image(value):
    if isinstance(value, str):
        path = Path(value.strip()).expanduser()
        if path.is_absolute() and path.is_file():
            return base64.b64encode(path.read_bytes()).decode("ascii")
    return value


def _inline_files(payload: dict) -> dict:
    payload = dict(payload)
    for key in ("reference", "end_reference", "video"):
        if key in payload:
            payload[key] = _inline_image(payload[key])
    if isinstance(payload.get("characters"), list):
        payload["characters"] = [
            {**c, "image": _inline_image(c.get("image"))} if isinstance(c, dict) else c
            for c in payload["characters"]
        ]
    return payload


async def _request(client: httpx.AsyncClient, method: str, path: str, **kwargs) -> httpx.Response:
    try:
        response = await client.request(method, path, **kwargs)
    except httpx.TransportError as exc:
        raise ToolError(
            f"Story Engine service is not reachable at {client.base_url} ({exc}). "
            "Start it with `story-engine start`."
        ) from None
    if response.status_code >= 400:
        try:
            message = response.json().get("error")
        except ValueError:
            message = None
        raise ToolError(message or f"Service error {response.status_code}")
    return response


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=_service_url(), timeout=httpx.Timeout(30, read=300))


async def _remote_submit(operation: str, payload: dict, target: Path | None, wait_seconds: int) -> dict:
    async with _client() as client:
        response = await _request(client, "POST", f"/jobs/{operation}", json=_inline_files(payload))
        job_id = response.json()["job_id"]
        _remote_targets[job_id] = target
        return await _remote_wait(client, job_id, wait_seconds)


async def _remote_wait(client: httpx.AsyncClient, job_id: str, wait_seconds: int) -> dict:
    if job_id in _remote_saved:
        return _remote_saved[job_id]
    deadline = anyio.current_time() + _clamp(wait_seconds)
    while True:
        info = (await _request(client, "GET", f"/jobs/{job_id}")).json()
        remaining = deadline - anyio.current_time()
        if info["status"] in ("done", "failed") or remaining <= 0:
            break
        await anyio.sleep(min(1.0, remaining))
    if info["status"] == "failed":
        raise ToolError(info.get("error") or "Generation failed")
    if info["status"] != "done":
        info["next"] = f"Call job(job_id='{job_id}') to wait for the result"
        return info
    data = (await _request(client, "GET", f"/jobs/{job_id}/result")).content
    target = _remote_targets.pop(job_id, None)
    if target is None:
        info["data_base64"] = base64.b64encode(data).decode("ascii")
        return info
    stem = f"{info['operation']}-{job_id}"
    info["path"] = str(save_result(data, info["content_type"], target, stem))
    _remote_saved[job_id] = info
    return info


@mcp.tool()
async def character(
    prompt: str,
    name: str | None = None,
    reference: str | None = None,
    seed: int | None = None,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Generate a multi-view character sheet (PNG) with FLUX.2 Klein.

    With a reference image (absolute path, base64 or data URL), the sheet
    keeps the referenced character's identity.
    """
    payload = {"prompt": prompt, "name": name, "reference": reference, "seed": seed}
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
    prompt: str | None = None,
    duration: float | None = None,
    shots: list[Shot] | None = None,
    reference: str | None = None,
    end_reference: str | None = None,
    characters: list[Character] | None = None,
    speech: list[Speech] | None = None,
    music: str | None = None,
    seed: int | None = None,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Generate a 768x448 MP4 with native sound (MiniMax-H3): action, dialogue, foley.

    Describe the scene in ``prompt``, with dialogue in quotes; ``duration`` is
    5-60 s (default 10; over 15 s it is split into continuing shots). Or give
    ``shots`` (prompt + 5-15 s each, up to 4) to direct each part. ``reference``
    is the first frame; with ``characters`` the first frame is composed from
    their sheets (and the reference). ``end_reference`` is the last frame.
    ``speech`` re-voices the dialogue, in order, with designed voices (Drama 3);
    ``music`` describes background music (Bark). Takes about 2 minutes per
    second of video: expect a job id and poll job(job_id). Once the video is
    approved, upscale(video) can re-draw it at 1312x768.
    """
    payload = {
        "prompt": prompt, "duration": duration, "reference": reference,
        "end_reference": end_reference, "music": music, "seed": seed,
        "shots": [s.model_dump() for s in shots] if shots else None,
        "characters": [c.model_dump() for c in characters] if characters else None,
        "speech": [line.model_dump() for line in speech] if speech else None,
    }
    return await _submit("video", payload, output_path, wait_seconds)


@mcp.tool()
async def upscale(
    video: str,
    seed: int = 42,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Re-draw a finished video at 1312x768 with sharper detail, keeping its audio.

    ``video`` is an absolute path to an MP4 (or base64), at most 60 s: meant for
    an approved 768x448 MiniMax-H3 video from video(); others are cropped to
    that canvas first. Slow (about 4 minutes per second of video, so a 10 s
    clip takes about 40 min): expect a job id and poll job(job_id).
    """
    return await _submit("upscale", {"video": video, "seed": seed}, output_path, wait_seconds)


@mcp.tool()
async def voice(
    text: str,
    prompt: str,
    language: str = "English",
    seed: int = 42,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Speak ``text`` in a new voice designed from ``prompt`` (WAV).

    ``text`` may carry inline delivery cues such as ``[sighs]``, ``[laughs]`` or
    ``[whispers]`` where they should happen. Change ``seed`` for another take.
    """
    payload = {"text": text, "prompt": prompt, "language": language, "seed": seed}
    return await _submit("voice", payload, output_path, wait_seconds)


@mcp.tool()
async def sound(
    prompt: str,
    music: bool = False,
    duration: float | None = None,
    preset: str | None = None,
    seed: int = 42,
    output_path: OutputPath = None,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Generate music or a sound effect (WAV) with Suno Bark.

    With ``music``: ``prompt`` describes instrumental music (e.g. "soft bossa
    nova guitar"), vocals are removed and ``duration`` (1-120 s) loops it.
    Otherwise ``prompt`` is what Bark voices: non-verbal cues like [laughs],
    [sighs], [gasps], [clears throat] and short exclamations, about 13 s at
    most, in the voice of ``preset`` (e.g. v2/en_speaker_6, v2/pt_speaker_0).
    """
    payload = {"prompt": prompt, "music": music, "duration": duration, "preset": preset, "seed": seed}
    return await _submit("sound", payload, output_path, wait_seconds)


@mcp.tool()
async def job(
    job_id: str,
    wait_seconds: WaitSeconds = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Wait for a generation job and return its status, stage and result."""
    if _service_url():
        async with _client() as client:
            return await _remote_wait(client, job_id, wait_seconds)
    found = default_queue().get(job_id)
    if found is None:
        raise ToolError(f"Unknown or expired job: {job_id}")
    return await _wait(found, wait_seconds)


def run_stdio() -> None:
    """Serve MCP on a private copy of stdout.

    File descriptor 1 is pointed at stderr so prints and model subprocesses
    (MiniMax-H3, Drama 3, ffmpeg) can never corrupt the protocol stream.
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
