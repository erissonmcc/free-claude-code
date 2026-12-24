"""Sanitized environment variable inspection and safe mutation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin
from .code_permissions import _atomic_write_json_with_backup, _block_revision, _read_json_settings

router = APIRouter(dependencies=[Depends(require_loopback_admin)])

_ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_SENSITIVE_KEY_RE = re.compile(
    r"(?:TOKEN|KEY|SECRET|PASSWORD|PASSWD|SENHA|AUTH|COOKIE|CREDENTIAL|BEARER|PRIVATE)",
    re.IGNORECASE,
)
_PROTECTED_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "IFS",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "NODE_OPTIONS",
        "PYTHONPATH",
        "PYTHONHOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "FCC_ADMIN_AUTH_TOKEN",
        "FCC_GOOGLE_SHELL_CREDENTIALS",
    }
)


class SaveEnvPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    harness: Literal["claude"] = "claude"
    name: str = Field(min_length=1, max_length=64)
    value: str = Field(max_length=4096)
    expectedRevision: str = Field(min_length=1, max_length=32)


def is_sensitive_env_name(name: str) -> bool:
    return bool(_SENSITIVE_KEY_RE.search(name or ""))


def is_protected_env_name(name: str) -> bool:
    clean = (name or "").strip().upper()
    return clean in _PROTECTED_KEYS or clean.startswith("FCC_")


def _claude_settings_path(home: Path | None = None) -> Path:
    return (home or Path.home()).resolve() / ".claude" / "settings.json"


def _sanitize_env_map(env_map: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for key in sorted(env_map.keys()):
        raw = env_map[key]
        has_value = raw is not None and str(raw) != ""
        sensitive = is_sensitive_env_name(key)
        entries.append(
            {
                "name": str(key),
                "value": None if sensitive else ("" if raw is None else str(raw)),
                "masked": sensitive,
                "hasValue": has_value,
                "protected": is_protected_env_name(key),
            }
        )
    return entries


def read_env_vars(harness: str = "claude", *, home: Path | None = None) -> dict[str, Any]:
    if harness == "codex":
        return {
            "revision": _block_revision({"harness": "codex"}),
            "editable": False,
            "sourceLabel": "Ambiente do servidor FCC (somente leitura)",
            "note": "O Codex herda o ambiente sanitizado do processo FCC. Valores secretos nunca são expostos.",
            "entries": [],
        }
    if harness == "antigravity":
        return {
            "revision": _block_revision({"harness": "antigravity"}),
            "editable": False,
            "sourceLabel": "Ambiente do servidor Antigravity (somente leitura)",
            "note": "O Antigravity herda variáveis do Termux/shell. Nenhum segredo é exposto pela API.",
            "entries": [],
        }
    path = _claude_settings_path(home)
    data = _read_json_settings(path)
    env_raw = data.get("env") if isinstance(data.get("env"), dict) else {}
    return {
        "revision": _block_revision(env_raw),
        "editable": True,
        "sourceLabel": "~/.claude/settings.json",
        "note": "Alterações valem para novas sessões. Chaves sensíveis são write-only e nunca retornam em GET.",
        "entries": _sanitize_env_map(env_raw),
    }


def set_env_var(
    harness: str,
    name: str,
    value: str,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    if harness != "claude":
        raise PermissionError("Edição de variáveis disponível apenas no Claude Code.")
    clean_name = (name or "").strip()
    if not _ENV_KEY_RE.match(clean_name):
        raise ValueError("Nome de variável inválido. Use MAIÚSCULAS, dígitos e '_' (ex.: MCP_TIMEOUT).")
    if is_protected_env_name(clean_name):
        raise PermissionError(f"A variável {clean_name} é protegida por segurança e não pode ser editada pelo app.")
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError("Valor contém quebras de linha ou caractere nulo inválido.")

    path = _claude_settings_path(home)
    data = _read_json_settings(path)
    env_raw = data.setdefault("env", {})
    if not isinstance(env_raw, dict):
        raise ValueError("Bloco 'env' inválido no settings.json.")
    if _block_revision(env_raw) != expected_revision:
        raise RuntimeError("As variáveis foram alteradas em paralelo. Recarregue antes de salvar.")
    env_raw[clean_name] = value
    _atomic_write_json_with_backup(path, data)
    return read_env_vars(harness, home=home)


def delete_env_var(
    harness: str,
    name: str,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    if harness != "claude":
        raise PermissionError("Remoção disponível apenas no Claude Code.")
    clean_name = (name or "").strip()
    if is_protected_env_name(clean_name):
        raise PermissionError(f"A variável {clean_name} é protegida por segurança.")
    path = _claude_settings_path(home)
    data = _read_json_settings(path)
    env_raw = data.get("env")
    if not isinstance(env_raw, dict):
        return read_env_vars(harness, home=home)
    if _block_revision(env_raw) != expected_revision:
        raise RuntimeError("As variáveis foram alteradas em paralelo. Recarregue antes de remover.")
    env_raw.pop(clean_name, None)
    _atomic_write_json_with_backup(path, data)
    return read_env_vars(harness, home=home)


@router.get("/admin/api/code/env")
async def get_env_route(harness: str = Query(default="claude")) -> JsonObject:
    try:
        return read_env_vars(harness=harness)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.put("/admin/api/code/env")
async def put_env_route(payload: SaveEnvPayload) -> JsonObject:
    try:
        return set_env_var(payload.harness, payload.name, payload.value, payload.expectedRevision)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/admin/api/code/env")
async def delete_env_route(
    harness: str = Query(default="claude"),
    name: str = Query(min_length=1),
    expectedRevision: str = Query(min_length=1),
) -> JsonObject:
    try:
        return delete_env_var(harness, name, expectedRevision)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
