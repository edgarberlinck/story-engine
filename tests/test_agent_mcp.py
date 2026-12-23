import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP SDK not installed")
class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_repository_configuration_starts_server(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / ".github" / "mcp.json").read_text())
        definition = config["mcpServers"]["story-engine"]
        self.assertEqual(definition["type"], "local")
        self.assertEqual(definition["tools"], ["*"])
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / ".venv").symlink_to(Path(sys.executable).parent.parent)
            (workspace / "scripts").symlink_to(root / "scripts")
            params = StdioServerParameters(
                command=definition["command"],
                args=definition["args"],
                cwd=workspace,
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    self.assertEqual(
                        {tool.name for tool in tools.tools},
                        {"character", "scene", "voice"},
                    )

    async def test_stdio_discovery_and_tool_errors(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        script = Path(__file__).resolve().parents[1] / "scripts" / "run_agent_mcp.py"
        params = StdioServerParameters(command=sys.executable, args=[str(script)])
        with patch.dict(os.environ, {"TOKENIZERS_PARALLELISM": "false"}):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    self.assertEqual(
                        {tool.name for tool in tools.tools},
                        {"character", "scene", "voice"},
                    )
                    result = await session.call_tool(
                        "character", {"name": "", "prompt": "pilot"}
                    )
                    self.assertTrue(result.isError)

    async def test_tool_returns_base64(self):
        from api.mcp_server import _call

        result = _call(lambda payload: (b"image", "image/png"), {})
        self.assertEqual(result, {"content_type": "image/png", "data_base64": "aW1hZ2U="})
