"""Install the Story Engine skills and MCP server into local agent clients.

Skills are symlinked from ``.agents/skills`` into ``~/.agents/skills``
(GitHub Copilot CLI, Codex, opencode) and ``~/.claude/skills`` (Claude Code),
so edits in the repository apply everywhere. The MCP server is registered with
absolute paths in the Copilot CLI and Codex configs, preserving other entries.
"""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / ".agents" / "skills"
PYTHON = ROOT / ".venv" / "bin" / "python"
LAUNCHER = ROOT / "scripts" / "run_agent_mcp.py"
HOME = Path.home()
LEGACY_SKILLS = [HOME / ".copilot" / "skills" / "story-engine-media"]


def link_skills(target_dir: Path, dry_run: bool) -> None:
    for skill in sorted(SKILLS.iterdir()):
        if not (skill / "SKILL.md").is_file():
            continue
        link = target_dir / skill.name
        if link.is_symlink() and link.resolve() == skill:
            continue
        if link.exists() or link.is_symlink():
            print(f"skip {link}: already exists and is not a link to this repo")
            continue
        print(f"link {link} -> {skill}")
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
            link.symlink_to(skill, target_is_directory=True)


def remove_legacy(dry_run: bool) -> None:
    for path in LEGACY_SKILLS:
        if path.is_symlink() or path.exists():
            print(f"remove legacy skill {path}")
            if not dry_run:
                path.unlink() if path.is_symlink() else shutil.rmtree(path)


def register_copilot(dry_run: bool) -> None:
    config_path = HOME / ".copilot" / "mcp-config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    entry = {"type": "local", "command": str(PYTHON), "args": [str(LAUNCHER)], "tools": ["*"]}
    if config.get("mcpServers", {}).get("story-engine") == entry:
        return
    print(f"register MCP server in {config_path}")
    if not dry_run:
        config.setdefault("mcpServers", {})["story-engine"] = entry
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n")


def register_codex(dry_run: bool) -> None:
    config_path = HOME / ".codex" / "config.toml"
    if not config_path.parent.is_dir():
        return
    text = config_path.read_text() if config_path.exists() else ""
    if "[mcp_servers.story-engine]" in text:
        return
    print(f"register MCP server in {config_path}")
    block = (
        "\n[mcp_servers.story-engine]\n"
        f"command = {json.dumps(str(PYTHON))}\n"
        f"args = [{json.dumps(str(LAUNCHER))}]\n"
        "tool_timeout_sec = 120\n"
    )
    if not dry_run:
        config_path.write_text(text.rstrip("\n") + "\n" + block)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Only print the changes")
    args = parser.parse_args()
    link_skills(HOME / ".agents" / "skills", args.dry_run)
    if (HOME / ".claude").is_dir():
        link_skills(HOME / ".claude" / "skills", args.dry_run)
    remove_legacy(args.dry_run)
    register_copilot(args.dry_run)
    register_codex(args.dry_run)
    print(
        "\nOther clients (MCP command, absolute paths):\n"
        f"  {PYTHON} {LAUNCHER}\n"
        "  Claude Code: claude mcp add --scope user story-engine -- "
        f"{PYTHON} {LAUNCHER}\n"
        "  VS Code, opencode, Claude Desktop: see docs/agent-api.md"
    )


if __name__ == "__main__":
    main()
