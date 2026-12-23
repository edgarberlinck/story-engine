"""MCP stdio server exposing the same stateless generation operations."""

import base64
import contextlib
import sys
import threading

from mcp.server.fastmcp import FastMCP

from api import server

mcp = FastMCP("story-engine")
_generation_lock = threading.Lock()


def _call(operation, payload):
    # Existing generators print progress; stdout is reserved for MCP messages.
    with _generation_lock, contextlib.redirect_stdout(sys.stderr):
        data, content_type = operation(payload)
    return {
        "content_type": content_type,
        "data_base64": base64.b64encode(data).decode("ascii"),
    }


@mcp.tool()
def character(name: str, prompt: str, model: str = "flux_dev") -> dict:
    """Generate a character sheet image without saving a character."""
    return _call(server.generate_character, locals())


@mcp.tool()
def scene(
    prompt: str, image_base64: str, model: str = "flux_klein"
) -> dict:
    """Generate a scene conditioned on a base64-encoded character image."""
    return _call(server.generate_scene, locals())


@mcp.tool()
def voice(
    text: str, prompt: str, language: str = "English",
    model: str = "qwen3_tts_voicedesign",
) -> dict:
    """Synthesize text using a natural-language voice description."""
    return _call(server.generate_voice, locals())


if __name__ == "__main__":
    mcp.run(transport="stdio")
