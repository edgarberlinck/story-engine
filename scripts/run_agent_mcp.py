"""Start the MCP server (stdio) regardless of the client's working directory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.mcp_server import run_stdio  # noqa: E402 (after sys.path setup)

if __name__ == "__main__":
    run_stdio()
