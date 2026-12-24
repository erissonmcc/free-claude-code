"""Safe JSON/TOML permission-rule management for Claude, Codex, and Antigravity."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin

router = APIRouter(dependencies=[Depends(require_loopback_admin)])

_VALID_BUCKETS = frozenset({"allow", "deny", "ask"})
_BROAD_RULE_RE = re.compile(
    r"^(?:\*|[A-Za-z0-9_.-]+\(\s*\*\s*\)|Bash\(\s*(?:rm|sudo|dd|mkfs|chmod\s+-R)\b.*?\))$",
    re.IGNORECASE,
)


class PermissionRulePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    harness: Literal["claude", "antigravity"] = "claude"
    bucket: Literal["allow", "deny", "ask"] = "allow"
    rule: str = Field(min_length=1, max_length=300)
    expectedRevision: str = Field(min_length=1, max_length=32)


class TrustedWorkspacePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=4096)
    expectedRevision: str = Field(min_length=1, max_length=32)


def is_broad_permission_rule(rule: str) -> bool:
    clean = (rule or "").strip()
    return bool(clean and _BROAD_RULE_RE.match(clean))


def _settings_path(harness: str, home: Path | None = None) -> Path:
    base = (home or Path.home()).resolve()
    if harness == "antigravity":
        return base / ".gemini" / "antigravity-cli" / "settings.json"
    if harness == "codex":
        return base / ".codex" / "config.toml"
    return base / ".claude" / "settings.json"


def _block_revision(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _read_json_settings(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Arquivo de configuração inválido ({path.name}): {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"Formato inválido em {path.name}.")
    return loaded


def _atomic_write_json_with_backup(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        backup = path.with_suffix(path.suffix + ".koda.bak")
        shutil.copy2(path, backup)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clean_rule(rule: str) -> str:
    clean = (rule or "").strip()
    if not clean or "\x00" in clean or "\n" in clean or "\r" in clean:
        raise ValueError("Regra de permissão inválida.")
    if len(clean) > 300:
        raise ValueError("Regra muito longa (máx. 300 caracteres).")
    return clean


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, str)]


def read_permissions(harness: str = "claude", *, home: Path | None = None) -> dict[str, Any]:
    path = _settings_path(harness, home)
    if harness == "codex":
        if not path.is_file():
            return {
                "revision": _block_revision({}),
                "defaultMode": None,
                "sandboxMode": None,
                "allow": [],
                "deny": [],
                "ask": [],
                "trustedWorkspaces": [],
                "supportsRuleLists": False,
                "sourcePath": "~/.codex/config.toml",
            }
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
        summary = {
            "approval_policy": parsed.get("approval_policy"),
            "sandbox_mode": parsed.get("sandbox_mode"),
        }
        return {
            "revision": _block_revision(summary),
            "defaultMode": str(parsed.get("approval_policy")) if parsed.get("approval_policy") else None,
            "sandboxMode": str(parsed.get("sandbox_mode")) if parsed.get("sandbox_mode") else None,
            "allow": [],
            "deny": [],
            "ask": [],
            "trustedWorkspaces": [],
            "supportsRuleLists": False,
            "sourcePath": "~/.codex/config.toml",
        }

    data = _read_json_settings(path)
    perms = data.get("permissions") if isinstance(data.get("permissions"), dict) else {}
    trusted = _str_list(data.get("trustedWorkspaces")) if harness == "antigravity" else []
    snap = {
        "permissions": perms,
        "trustedWorkspaces": trusted,
    }
    return {
        "revision": _block_revision(snap),
        "defaultMode": str(perms.get("defaultMode")) if perms.get("defaultMode") else None,
        "sandboxMode": None,
        "allow": _str_list(perms.get("allow")),
        "deny": _str_list(perms.get("deny")),
        "ask": _str_list(perms.get("ask")),
        "trustedWorkspaces": trusted,
        "supportsRuleLists": True,
        "sourcePath": "~/.gemini/antigravity-cli/settings.json" if harness == "antigravity" else "~/.claude/settings.json",
    }


def add_permission_rule(
    harness: str,
    bucket: str,
    rule: str,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    if harness not in ("claude", "antigravity"):
        raise ValueError("Este backend não suporta lista de regras.")
    if bucket not in _VALID_BUCKETS:
        raise ValueError("Categoria inválida.")
    clean = _clean_rule(rule)
    path = _settings_path(harness, home)
    current = read_permissions(harness, home=home)
    if current["revision"] != expected_revision:
        raise RuntimeError("As permissões foram alteradas em paralelo. Recarregue antes de salvar.")
    data = _read_json_settings(path)
    perms = data.setdefault("permissions", {})
    if not isinstance(perms, dict):
        raise ValueError("Bloco 'permissions' inválido.")
    items = _str_list(perms.get(bucket))
    if clean not in items:
        items.append(clean)
        perms[bucket] = items
        _atomic_write_json_with_backup(path, data)
    result = read_permissions(harness, home=home)
    result["broadRuleWarning"] = is_broad_permission_rule(clean)
    return result


def remove_permission_rule(
    harness: str,
    bucket: str,
    rule: str,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    if harness not in ("claude", "antigravity"):
        raise ValueError("Este backend não suporta lista de regras.")
    if bucket not in _VALID_BUCKETS:
        raise ValueError("Categoria inválida.")
    clean = _clean_rule(rule)
    path = _settings_path(harness, home)
    current = read_permissions(harness, home=home)
    if current["revision"] != expected_revision:
        raise RuntimeError("As permissões foram alteradas em paralelo. Recarregue antes de salvar.")
    data = _read_json_settings(path)
    perms = data.get("permissions")
    if isinstance(perms, dict):
        items = [r for r in _str_list(perms.get(bucket)) if r != clean]
        perms[bucket] = items
        _atomic_write_json_with_backup(path, data)
    return read_permissions(harness, home=home)


def add_trusted_workspace(
    workspace_path: str,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    clean = str(Path(workspace_path).expanduser().resolve())
    path = _settings_path("antigravity", home)
    current = read_permissions("antigravity", home=home)
    if current["revision"] != expected_revision:
        raise RuntimeError("As permissões foram alteradas em paralelo. Recarregue antes de salvar.")
    data = _read_json_settings(path)
    items = _str_list(data.get("trustedWorkspaces"))
    if clean not in items:
        items.append(clean)
        data["trustedWorkspaces"] = items
        _atomic_write_json_with_backup(path, data)
    return read_permissions("antigravity", home=home)


def remove_trusted_workspace(
    workspace_path: str,
    expected_revision: str,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    clean = workspace_path.strip()
    path = _settings_path("antigravity", home)
    current = read_permissions("antigravity", home=home)
    if current["revision"] != expected_revision:
        raise RuntimeError("As permissões foram alteradas em paralelo. Recarregue antes de salvar.")
    data = _read_json_settings(path)
    data["trustedWorkspaces"] = [w for w in _str_list(data.get("trustedWorkspaces")) if w != clean]
    _atomic_write_json_with_backup(path, data)
    return read_permissions("antigravity", home=home)


@router.get("/admin/api/code/permissions")
async def get_permissions_route(harness: str = Query(default="claude")) -> JsonObject:
    try:
        return read_permissions(harness=harness)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/admin/api/code/permissions/rules")
async def post_permission_rule_route(payload: PermissionRulePayload) -> JsonObject:
    try:
        return add_permission_rule(payload.harness, payload.bucket, payload.rule, payload.expectedRevision)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/admin/api/code/permissions/rules")
async def delete_permission_rule_route(
    harness: str = Query(default="claude"),
    bucket: str = Query(default="allow"),
    rule: str = Query(min_length=1),
    expectedRevision: str = Query(min_length=1),
) -> JsonObject:
    try:
        return remove_permission_rule(harness, bucket, rule, expectedRevision)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
