"""Start the MCP server regardless of the client's working directory."""

import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
os.chdir(root)
sys.path.insert(0, str(root))

from api.mcp_server import mcp

if __name__ == "__main__":
    mcp.run(transport="stdio")
