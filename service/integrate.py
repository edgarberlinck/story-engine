"""Install the Story Engine skills and MCP server into local agent clients.

Skills are symlinked into ``~/.agents/skills`` (GitHub Copilot CLI, Codex,
opencode) and ``~/.claude/skills`` (Claude Code). The MCP server is registered
in the Copilot CLI and Codex configs; other entries are preserved.
"""

import json
import re
import shutil
from pathlib import Path

NAME = "story-engine"
LEGACY_SKILLS = ["story-engine-media"]


def _home() -> Path:
    return Path.home()


def _skill_dirs() -> list[Path]:
    dirs = [_home() / ".agents" / "skills"]
    if (_home() / ".claude").is_dir():
        dirs.append(_home() / ".claude" / "skills")
    return dirs


def _is_ours(link: Path) -> bool:
    return link.is_symlink() and str(link.readlink()).endswith(f".agents/skills/{link.name}")


def link_skills(skills_dir: Path, dry_run: bool = False) -> None:
    skills = sorted(p for p in skills_dir.iterdir() if (p / "SKILL.md").is_file())
    for target_dir in _skill_dirs():
        for skill in skills:
            link = target_dir / skill.name
            if link.is_symlink() and link.readlink() == skill:
                continue
            if (link.exists() or link.is_symlink()) and not _is_ours(link):
                print(f"skip {link}: exists and was not installed by Story Engine")
                continue
            print(f"link {link} -> {skill}")
            if not dry_run:
                target_dir.mkdir(parents=True, exist_ok=True)
                link.unlink(missing_ok=True)
                link.symlink_to(skill, target_is_directory=True)
    for legacy in LEGACY_SKILLS:
        path = _home() / ".copilot" / "skills" / legacy
        if path.is_symlink() or path.exists():
            print(f"remove legacy skill {path}")
            if not dry_run:
                path.unlink() if path.is_symlink() else shutil.rmtree(path)


def unlink_skills(dry_run: bool = False) -> None:
    for target_dir in _skill_dirs():
        if not target_dir.is_dir():
            continue
        for link in target_dir.iterdir():
            if link.name.startswith(f"{NAME}-") and _is_ours(link):
                print(f"remove {link}")
                if not dry_run:
                    link.unlink()


def set_toml_section(text: str, header: str, body: str | None) -> str:
    """Replace (or remove, when ``body`` is None) a ``[header]`` table."""
    pattern = re.compile(rf"(?ms)^\[{re.escape(header)}\]\n.*?(?=^\[|\Z)")
    text = pattern.sub("", text).rstrip("\n")
    if body is not None:
        text += f"\n\n[{header}]\n{body.rstrip()}"
    return text.lstrip("\n") + "\n"


def _copilot_config() -> Path:
    return _home() / ".copilot" / "mcp-config.json"


def _codex_config() -> Path:
    return _home() / ".codex" / "config.toml"


def register_mcp(command: list[str], dry_run: bool = False) -> None:
    path = _copilot_config()
    config = json.loads(path.read_text()) if path.exists() else {}
    entry = {"type": "local", "command": command[0], "args": command[1:], "tools": ["*"]}
    if config.get("mcpServers", {}).get(NAME) != entry:
        print(f"register MCP server in {path}")
        if not dry_run:
            config.setdefault("mcpServers", {})[NAME] = entry
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, indent=2) + "\n")

    path = _codex_config()
    if path.parent.is_dir():
        text = path.read_text() if path.exists() else ""
        body = (
            f"command = {json.dumps(command[0])}\n"
            f"args = {json.dumps(command[1:])}\n"
            "tool_timeout_sec = 120\n"
        )
        updated = set_toml_section(text, f"mcp_servers.{NAME}", body)
        if updated != text:
            print(f"register MCP server in {path}")
            if not dry_run:
                path.write_text(updated)


def unregister_mcp(dry_run: bool = False) -> None:
    path = _copilot_config()
    if path.exists():
        config = json.loads(path.read_text())
        if config.get("mcpServers", {}).pop(NAME, None) is not None:
            print(f"unregister MCP server from {path}")
            if not dry_run:
                path.write_text(json.dumps(config, indent=2) + "\n")
    path = _codex_config()
    if path.exists():
        text = path.read_text()
        updated = set_toml_section(text, f"mcp_servers.{NAME}", None)
        if updated != text:
            print(f"unregister MCP server from {path}")
            if not dry_run:
                path.write_text(updated)


def install(skills_dir: Path, mcp_command: list[str], dry_run: bool = False) -> None:
    link_skills(skills_dir, dry_run)
    register_mcp(mcp_command, dry_run)
    print(
        "Other clients: Claude Code `claude mcp add --scope user story-engine -- "
        f"{' '.join(mcp_command)}`; VS Code, opencode, Claude Desktop: see docs/agent-api.md"
    )


def uninstall(dry_run: bool = False) -> None:
    unlink_skills(dry_run)
    unregister_mcp(dry_run)
