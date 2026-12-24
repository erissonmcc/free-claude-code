"""Discover available Claude / Agent skills for the local coding UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query

from free_claude_code.core.json_types import JsonObject

router = APIRouter()


def _parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}

    result: dict[str, str] = {}
    idx = 1
    while idx < end_idx:
        raw = lines[idx]
        idx += 1
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if raw[0].isspace() or ":" not in raw:
            continue
        key, _, rest = raw.partition(":")
        key = key.strip()
        value = rest.strip()
        if not key:
            continue
        if value in ("|", ">", "|-", ">-", "|+", ">+"):
            block_lines: list[str] = []
            while idx < end_idx:
                cont = lines[idx]
                if cont.strip() == "":
                    block_lines.append("")
                    idx += 1
                    continue
                if cont[0].isspace():
                    block_lines.append(cont.strip())
                    idx += 1
                    continue
                break
            result[key] = " ".join(part for part in block_lines if part).strip()
        elif value == "":
            cont_lines: list[str] = []
            while idx < end_idx and lines[idx] and lines[idx][0].isspace():
                stripped = lines[idx].strip()
                if stripped and not stripped.startswith("#"):
                    cont_lines.append(stripped)
                idx += 1
            if cont_lines:
                result[key] = " ".join(cont_lines)
        else:
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            else:
                cont_lines = [value]
                while idx < end_idx and lines[idx] and lines[idx][0].isspace():
                    stripped = lines[idx].strip()
                    if stripped and not stripped.startswith("#"):
                        cont_lines.append(stripped)
                    idx += 1
                value = " ".join(cont_lines)
            result[key] = " ".join(value.split())
    return result


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        return {}


def _scan_skills_dir(directory: Path, source: str, seen: dict[str, dict[str, str]]) -> None:
    if not directory.is_dir():
        return
    try:
        entries = sorted(os.scandir(directory), key=lambda entry: entry.name.lower())
    except OSError:
        return
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            if not entry.is_dir(follow_symlinks=True):
                continue
        except OSError:
            continue
        entry_path = Path(entry.path)
        skill_file = entry_path / "SKILL.md"
        if not skill_file.is_file():
            alt = entry_path / "skill.md"
            if not alt.is_file():
                continue
            skill_file = alt
        try:
            content = skill_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        meta = _parse_frontmatter(content)
        name = meta.get("name", "").strip() or entry.name
        key = name.lower()
        if key in seen:
            continue
        description = " ".join(meta.get("description", "").split())
        seen[key] = {
            "name": name,
            "description": description,
            "source": source,
        }


def _scan_enabled_plugin_skills(home: Path, seen: dict[str, dict[str, str]]) -> None:
    settings = _read_json_file(home / ".claude" / "settings.json")
    enabled_plugins = settings.get("enabledPlugins")
    if not isinstance(enabled_plugins, dict):
        return
    installed = _read_json_file(home / ".claude" / "plugins" / "installed_plugins.json")
    plugins_map = installed.get("plugins")
    if not isinstance(plugins_map, dict):
        return
    for plugin_key, is_enabled in enabled_plugins.items():
        if not is_enabled:
            continue
        records = plugins_map.get(plugin_key)
        if not isinstance(records, list):
            continue
        source_label = plugin_key.split("@", 1)[0] or "plugin"
        for record in records:
            if not isinstance(record, dict):
                continue
            install_path = record.get("installPath")
            if not isinstance(install_path, str) or not install_path.strip():
                continue
            skills_dir = Path(install_path) / "skills"
            if skills_dir.is_dir():
                _scan_skills_dir(skills_dir, source_label, seen)
                break


def list_available_skills(
    cwd: str | None = None,
    home: Path | None = None,
) -> list[dict[str, str]]:
    resolved_home = home if home is not None else Path.home()
    seen: dict[str, dict[str, str]] = {}

    if cwd and cwd.strip():
        cwd_path = Path(cwd.strip())
        if cwd_path.is_dir():
            _scan_skills_dir(cwd_path / ".claude" / "skills", "project", seen)
            _scan_skills_dir(cwd_path / ".agents" / "skills", "project", seen)

    _scan_skills_dir(resolved_home / ".claude" / "skills", "user", seen)
    _scan_skills_dir(resolved_home / ".agents" / "skills", "user", seen)
    _scan_enabled_plugin_skills(resolved_home, seen)

    return sorted(seen.values(), key=lambda item: item["name"].lower())


def list_codex_skills(cwd: str | None = None) -> list[dict[str, str]]:
    # Use the same published names and eligibility as the native Skill tool.
    from free_claude_code.providers.openai_responses import local_skills

    workspace = local_skills.decode_workspace(cwd)
    options = local_skills.catalog(workspace, user_selectable=True)
    home = Path.home().resolve()
    directory = Path(workspace) if workspace else None
    project_roots = []
    if directory:
        for ancestor in (directory, *directory.parents):
            if ancestor == home:
                break
            project_roots.extend(((ancestor / ".agents/skills").resolve(), (ancestor / ".claude/skills").resolve()))
            if (ancestor / ".git").exists():
                break
    by_manifest: dict[Path, dict[str, str]] = {}
    for name, (manifest, meta, plugin, _) in options.items():
        scope = name.split(":", 1)[0] if plugin else (
            "project" if any(manifest.is_relative_to(root) for root in project_roots) else "user"
        )
        entry = {"name": name, "description": local_skills._description(meta, ""), "source": scope}
        if manifest not in by_manifest or name.split(":")[-1] == meta.get("name"):
            by_manifest[manifest] = entry
    return sorted(by_manifest.values(), key=lambda row: row["name"].lower())


@router.get("/admin/api/code/skills")
async def list_skills(
    cwd: str | None = Query(default=None),
    harness: str | None = Query(default=None),
) -> JsonObject:
    return {"skills": list_codex_skills(cwd) if harness == "codex" else list_available_skills(cwd=cwd)}
