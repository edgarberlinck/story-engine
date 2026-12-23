"""Install the skills and register this checkout's MCP server in local agents.

The MCP server runs models in-process from this checkout. An installed service
registers `story-engine mcp` instead (see `story-engine setup`).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from service import integrate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Only print the changes")
    args = parser.parse_args()
    command = [str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "run_agent_mcp.py")]
    integrate.install(ROOT / ".agents" / "skills", command, args.dry_run)


if __name__ == "__main__":
    main()
