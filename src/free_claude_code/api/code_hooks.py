"""Lifecycle hooks inspection and safe management for Claude, Codex, and Antigravity."""

from __future__ import annotations

import os
import shlex
import tomllib
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin
from .code_permissions import _atomic_write_json_with_backup, _block_revision, _read_json_settings

router = APIRouter(dependencies=[Depends(require_loopback_admin)])

CLAUDE_HOOK_EVENTS = frozenset(
    {
        "PreToolUse",
        "PostToolUse",
        "Notification",
        "Stop",
        "SubagentStop",
        "PreCompact",
        "SessionStart",
        "SessionEnd",
        "UserPromptSubmit",
    }
)


class CreateHookPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    harness: Literal["claude"] = "claude"
    event: str = Field(min_length=1, max_length=64)
    matcher: str | None = Field(default=None, max_length=200)
    command: str = Field(min_length=1, max_length=1000)
    timeout: int | None = Field(default=None, ge=1, le=300)
    expectedRevision: str = Field(min_length=1, max_length=32)


def _script_status(command: str) -> str:
    clean = (command or "").strip()
    if not clean:
        return "inline"
    try:
        tokens = shlex.split(clean)
    except ValueError:
        return "inline"
    if not tokens:
        return "inline"
    candidate = tokens[0]
    if not (candidate.startswith("/") or candidate.startswith("~") or candidate.startswith("./")):
        return "inline"
    target = Path(candidate).expanduser()
    if not target.is_file():
        return "missing"
    if not os.access(target, os.X_OK):
        return "not_executable"
    return "ok"


def _normalize_hooks_map(raw_hooks: dict[str, Any], *, app_ignored_events: set[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for event_name in sorted(raw_hooks.keys()):
        if event_name == "state":
            continue
        raw_groups = raw_hooks.get(event_name)
        if not isinstance(raw_groups, list):
            continue
        groups_out: list[dict[str, Any]] = []
        for g_idx, group in enumerate(raw_groups):
            if not isinstance(group, dict):
                continue
            matcher = group.get("matcher")
            raw_items = group.get("hooks") if isinstance(group.get("hooks"), list) else []
            hooks_out: list[dict[str, Any]] = []
            for h_idx, hook in enumerate(raw_items):
                if not isinstance(hook, dict):
                    continue
                cmd = str(hook.get("command") or "")
                timeout = hook.get("timeout")
                hooks_out.append(
                    {
                        "hookIndex": h_idx,
                        "type": str(hook.get("type") or "command"),
                        "command": cmd,
                        "timeout": int(timeout) if isinstance(timeout, (int, float)) else None,
                        "enabled": bool(hook.get("enabled", True)),
                        "scriptStatus": _script_status(cmd),
                    }
                )
            groups_out.append(
                {
                    "groupIndex": g_idx,
                    "matcher": str(matcher) if isinstance(matcher, str) and matcher.strip() else None,
                    "hooks": hooks_out,
                }
            )
        events.append(
            {
                "event": event_name,
                "appIgnored": event_name in app_ignored_events,
                "groups": groups_out,
            }
        )
    return events


def read_hooks(harness: str = "claude", *, home: Path | None = None) -> dict[str, Any]:
    base = (home or Path.home()).resolve()
    if harness == "antigravity":
        return {
            "supported": False,
            "editable": False,
            "revision": _block_revision({}),
            "sourceLabel": "Antigravity",
            "note": "O servidor Antigravity não expõe hooks de usuário.",
            "events": [],
        }
    if harness == "codex":
        cfg = base / ".codex" / "config.toml"
        if not cfg.is_file():
            return {
                "supported": True,
                "editable": False,
                "revision": _block_revision({}),
                "sourceLabel": "~/.codex/config.toml",
                "note": "Nenhum hook configurado no Codex.",
                "events": [],
            }
        parsed = tomllib.loads(cfg.read_text(encoding="utf-8"))
        hooks_map = parsed.get("hooks") if isinstance(parsed.get("hooks"), dict) else {}
        return {
            "supported": True,
            "editable": False,
            "revision": _block_revision(hooks_map),
            "sourceLabel": "~/.codex/config.toml (somente leitura)",
            "note": "Hooks do Codex são exibidos em modo leitura para preservar tabelas TOML.",
            "events": _normalize_hooks_map(hooks_map, app_ignored_events=set()),
        }

    cfg = base / ".claude" / "settings.json"
    data = _read_json_settings(cfg)
    hooks_map = data.get("hooks") if isinstance(data.get("hooks"), dict) else {}
    return {
        "supported": True,
        "editable": True,
        "revision": _block_revision(hooks_map),
        "sourceLabel": "~/.claude/settings.json",
        "note": "Por segurança do app, o hook Stop do Claude permanece inativo nas sessões abertas pelo Koda (continua ativo na CLI).",
        "events": _normalize_hooks_map(hooks_map, app_ignored_events={"Stop"}),
    }


def add_claude_hook(
    event: str,
    command: str,
    expected_revision: str,
    *,
    matcher: str | None = None,
    timeout: int | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    if event not in CLAUDE_HOOK_EVENTS:
        raise ValueError(f"Evento inválido: {event}")
    clean_cmd = (command or "").strip()
    if not clean_cmd or "\x00" in clean_cmd or "\n" in clean_cmd or "\r" in clean_cmd:
        raise ValueError("Comando de hook inválido.")
    if timeout is not None and not (1 <= int(timeout) <= 300):
        raise ValueError("Timeout deve ficar entre 1 e 300 segundos.")

    cfg = (home or Path.home()).resolve() / ".claude" / "settings.json"
    data = _read_json_settings(cfg)
    hooks_map = data.setdefault("hooks", {})
    if not isinstance(hooks_map, dict):
        raise ValueError("Bloco 'hooks' inválido.")
    if _block_revision(hooks_map) != expected_revision:
        raise RuntimeError("Os hooks foram alterados em paralelo. Recarregue antes de salvar.")

    hook_obj: dict[str, Any] = {"type": "command", "command": clean_cmd}
    if timeout is not None:
        hook_obj["timeout"] = int(timeout)
    group_obj: dict[str, Any] = {"hooks": [hook_obj]}
    if matcher and matcher.strip():
        group_obj["matcher"] = matcher.strip()

    groups = hooks_map.setdefault(event, [])
    if not isinstance(groups, list):
        raise ValueError(f"Evento '{event}' inválido no settings.json.")
    groups.append(group_obj)
    _atomic_write_json_with_backup(cfg, data)
    return read_hooks("claude", home=home)


def delete_claude_hook(
    event: str,
    group_index: int,
    hook_index: int,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    cfg = (home or Path.home()).resolve() / ".claude" / "settings.json"
    data = _read_json_settings(cfg)
    hooks_map = data.get("hooks")
    if not isinstance(hooks_map, dict):
        return read_hooks("claude", home=home)
    if _block_revision(hooks_map) != expected_revision:
        raise RuntimeError("Os hooks foram alterados em paralelo. Recarregue antes de remover.")
    groups = hooks_map.get(event)
    if not isinstance(groups, list) or not (0 <= group_index < len(groups)):
        raise ValueError("Grupo de hook não encontrado.")
    group = groups[group_index]
    items = group.get("hooks") if isinstance(group, dict) else None
    if not isinstance(items, list) or not (0 <= hook_index < len(items)):
        raise ValueError("Hook não encontrado.")
    items.pop(hook_index)
    if not items:
        groups.pop(group_index)
    if not groups:
        hooks_map.pop(event, None)
    _atomic_write_json_with_backup(cfg, data)
    return read_hooks("claude", home=home)


@router.get("/admin/api/code/hooks")
async def get_hooks_route(harness: str = Query(default="claude")) -> JsonObject:
    try:
        return read_hooks(harness=harness)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/admin/api/code/hooks")
async def post_hook_route(payload: CreateHookPayload) -> JsonObject:
    try:
        return add_claude_hook(
            payload.event,
            payload.command,
            payload.expectedRevision,
            matcher=payload.matcher,
            timeout=payload.timeout,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/admin/api/code/hooks")
async def delete_hook_route(
    event: str = Query(min_length=1),
    groupIndex: int = Query(ge=0),
    hookIndex: int = Query(ge=0),
    expectedRevision: str = Query(min_length=1),
) -> JsonObject:
    try:
        return delete_claude_hook(event, groupIndex, hookIndex, expectedRevision)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
