"""Plugin inspection and safe enable/disable toggling for Claude, Codex, and Antigravity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin
from .code_permissions import _atomic_write_json_with_backup, _block_revision, _read_json_settings

router = APIRouter(dependencies=[Depends(require_loopback_admin)])


class TogglePluginPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    harness: Literal["claude"] = "claude"
    id: str = Field(min_length=1, max_length=200)
    enabled: bool
    expectedRevision: str = Field(min_length=1, max_length=32)


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        return {}


def _inspect_plugin_dir(install_path: str | None) -> tuple[bool, int, bool, bool]:
    if not install_path:
        return False, 0, False, False
    p = Path(install_path)
    if not p.is_dir():
        return False, 0, False, False
    skills_dir = p / "skills"
    skill_count = 0
    if skills_dir.is_dir():
        try:
            skill_count = sum(
                1 for entry in skills_dir.iterdir()
                if entry.is_dir() and ((entry / "SKILL.md").is_file() or (entry / "skill.md").is_file())
            )
        except OSError:
            skill_count = 0
    has_hooks = (p / "hooks").is_dir() or (p / "hooks.json").is_file()
    has_commands = (p / "commands").is_dir()
    return True, skill_count, has_hooks, has_commands


def read_plugins(harness: str = "claude", *, home: Path | None = None) -> dict[str, Any]:
    base = (home or Path.home()).resolve()
    if harness == "antigravity":
        builtin_dir = base / ".gemini" / "antigravity-cli" / "builtin" / "plugins"
        plugins: list[dict[str, Any]] = []
        if builtin_dir.is_dir():
            for entry in sorted(builtin_dir.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_dir():
                    _, skill_count, has_hooks, has_commands = _inspect_plugin_dir(str(entry))
                    plugins.append(
                        {
                            "id": f"{entry.name}@builtin",
                            "name": entry.name,
                            "marketplace": "builtin",
                            "version": None,
                            "scope": "builtin",
                            "enabled": True,
                            "installed": True,
                            "skillCount": skill_count,
                            "hasHooks": has_hooks,
                            "hasCommands": has_commands,
                            "lastUpdated": None,
                        }
                    )
        return {
            "revision": _block_revision(plugins),
            "editable": False,
            "marketplaces": ["builtin"] if plugins else [],
            "note": "Plugins embutidos do Antigravity (somente leitura).",
            "plugins": plugins,
        }

    if harness == "codex":
        return {
            "revision": _block_revision({"harness": "codex"}),
            "editable": False,
            "marketplaces": [],
            "note": "O Codex não possui gerenciador de plugins separado; skills de plugin aparecem na tela Skills.",
            "plugins": [],
        }

    settings = _read_json_settings(base / ".claude" / "settings.json")
    enabled_map = settings.get("enabledPlugins") if isinstance(settings.get("enabledPlugins"), dict) else {}
    installed_json = _read_json_safe(base / ".claude" / "plugins" / "installed_plugins.json")
    plugins_map = installed_json.get("plugins") if isinstance(installed_json.get("plugins"), dict) else {}
    marketplaces_json = _read_json_safe(base / ".claude" / "plugins" / "known_marketplaces.json")
    marketplaces = sorted(marketplaces_json.keys())

    all_ids = sorted(set(plugins_map.keys()) | set(enabled_map.keys()))
    plugins_out: list[dict[str, Any]] = []
    for plugin_id in all_ids:
        name, _, marketplace = plugin_id.partition("@")
        records = plugins_map.get(plugin_id)
        record = next((r for r in records if isinstance(r, dict)), None) if isinstance(records, list) else None
        install_path = str(record.get("installPath") or "") if record else ""
        installed_on_disk, skill_count, has_hooks, has_commands = _inspect_plugin_dir(install_path)
        plugins_out.append(
            {
                "id": plugin_id,
                "name": name or plugin_id,
                "marketplace": marketplace or "local",
                "version": str(record.get("version")) if record and record.get("version") else None,
                "scope": str(record.get("scope") or "user") if record else "user",
                "enabled": bool(enabled_map.get(plugin_id, False)),
                "installed": installed_on_disk,
                "skillCount": skill_count,
                "hasHooks": has_hooks,
                "hasCommands": has_commands,
                "lastUpdated": str(record.get("lastUpdated")) if record and record.get("lastUpdated") else None,
            }
        )

    return {
        "revision": _block_revision(enabled_map),
        "editable": True,
        "marketplaces": marketplaces,
        "note": "Alterar plugins vale para novas sessões. Instalação de pacotes remotos permanece fora do MVP.",
        "plugins": plugins_out,
    }


def toggle_plugin(
    plugin_id: str,
    enabled: bool,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    base = (home or Path.home()).resolve()
    installed_json = _read_json_safe(base / ".claude" / "plugins" / "installed_plugins.json")
    plugins_map = installed_json.get("plugins") if isinstance(installed_json.get("plugins"), dict) else {}
    if plugin_id not in plugins_map:
        raise KeyError("Plugin não encontrado em installed_plugins.json.")
    cfg = base / ".claude" / "settings.json"
    data = _read_json_settings(cfg)
    enabled_map = data.setdefault("enabledPlugins", {})
    if not isinstance(enabled_map, dict):
        raise ValueError("Bloco 'enabledPlugins' inválido.")
    if _block_revision(enabled_map) != expected_revision:
        raise RuntimeError("Os plugins foram alterados em paralelo. Recarregue antes de salvar.")
    enabled_map[plugin_id] = bool(enabled)
    _atomic_write_json_with_backup(cfg, data)
    return read_plugins("claude", home=home)


@router.get("/admin/api/code/plugins")
async def get_plugins_route(harness: str = Query(default="claude")) -> JsonObject:
    try:
        return read_plugins(harness=harness)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.patch("/admin/api/code/plugins")
async def patch_plugin_route(payload: TogglePluginPayload) -> JsonObject:
    try:
        return toggle_plugin(payload.id, payload.enabled, payload.expectedRevision)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
