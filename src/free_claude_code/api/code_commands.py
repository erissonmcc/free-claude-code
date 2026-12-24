"""Discover and manage custom Markdown slash commands for Claude, Codex, and Antigravity."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin
from .code_skills import _parse_frontmatter

router = APIRouter(dependencies=[Depends(require_loopback_admin)])

COMMAND_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}$")
RESERVED_COMMANDS = frozenset(
    {
        "refactor",
        "game",
        "motion-design",
        "prompt",
        "optimize",
        "status",
        "usage",
        "compact",
        "fast",
        "model",
        "new",
        "settings",
        "review",
        "fix",
        "tests",
        "plan",
    }
)


class SaveCommandPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: Literal["project", "user"] = "user"
    cwd: str = Field(default="", max_length=4096)
    harness: Literal["claude", "codex", "antigravity"] = "claude"
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=240)
    content: str = Field(min_length=1, max_length=20000)
    expected_modified_ms: int | None = None


def _command_rel_dir(harness: str) -> str:
    if harness == "codex":
        return ".codex/prompts"
    if harness == "antigravity":
        return ".agents/commands"
    return ".claude/commands"


def _user_command_dir(harness: str, home: Path) -> Path:
    if harness == "codex":
        return home / ".codex" / "prompts"
    if harness == "antigravity":
        return home / ".gemini" / "antigravity-cli" / "commands"
    return home / ".claude" / "commands"


def _validate_name(raw_name: str) -> str:
    clean = (raw_name or "").strip().lstrip("/")
    if clean.lower().endswith(".md"):
        clean = clean[:-3]
    if not COMMAND_NAME_RE.match(clean):
        raise ValueError("Nome de comando inválido. Use letras, números, '-' ou '_' (máx. 49 caracteres).")
    if clean.lower() in RESERVED_COMMANDS:
        raise RuntimeError(f"/{clean} é um comando reservado do Koda.")
    return clean


def _ensure_within_base(base: Path, candidate: Path) -> Path:
    base_resolved = base.resolve(strict=False)
    resolved = candidate.resolve(strict=False)
    if base_resolved not in resolved.parents:
        raise PermissionError("Caminho fora do diretório de comandos.")
    return resolved


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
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


def _parse_command_file(file_path: Path, root: Path, scope: str) -> dict[str, Any] | None:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        st = file_path.stat()
    except OSError:
        return None
    meta = _parse_frontmatter(raw)
    body = raw
    if raw.startswith("---\n") or raw.startswith("---\r\n"):
        lines = raw.splitlines()
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                body = "\n".join(lines[idx + 1 :]).strip()
                break
    name = (meta.get("name") or file_path.stem).strip().lstrip("/")
    if not COMMAND_NAME_RE.match(name):
        name = file_path.stem
    description = " ".join((meta.get("description") or "").split())
    if not description:
        first_line = next((ln.strip().lstrip("#").strip() for ln in body.splitlines() if ln.strip()), "")
        description = " ".join(first_line.split())[:140]
    rel = file_path.resolve().relative_to(root.resolve()).as_posix()
    return {
        "name": name,
        "command": f"/{name}",
        "description": description,
        "content": body.strip(),
        "scope": scope,
        "root": str(root.resolve()),
        "relativePath": rel,
        "editable": name.lower() not in RESERVED_COMMANDS,
        "modifiedMs": int(st.st_mtime * 1000),
    }


def _scan_commands_dir(directory: Path, root: Path, scope: str) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    found: list[dict[str, Any]] = []
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []
    for entry in entries:
        if entry.name.startswith(".") or entry.suffix.lower() != ".md" or not entry.is_file():
            continue
        parsed = _parse_command_file(entry, root, scope)
        if parsed is not None:
            found.append(parsed)
    return found


def list_custom_commands(
    cwd: str = "",
    harness: str = "claude",
    *,
    home: Path | None = None,
) -> list[dict[str, Any]]:
    resolved_home = (home or Path.home()).resolve()
    items: list[dict[str, Any]] = []
    seen_active: set[str] = set()

    clean_cwd = (cwd or "").strip()
    if clean_cwd:
        cwd_path = Path(clean_cwd).expanduser()
        if cwd_path.is_dir() and cwd_path.resolve() != resolved_home:
            rel_dir = _command_rel_dir(harness)
            for item in _scan_commands_dir(cwd_path / rel_dir, cwd_path, "project"):
                item["active"] = item["name"].lower() not in seen_active
                seen_active.add(item["name"].lower())
                items.append(item)

    user_dir = _user_command_dir(harness, resolved_home)
    for item in _scan_commands_dir(user_dir, resolved_home, "user"):
        item["active"] = item["name"].lower() not in seen_active
        seen_active.add(item["name"].lower())
        items.append(item)

    return sorted(items, key=lambda r: (0 if r["scope"] == "project" else 1, r["name"].lower()))


def save_custom_command(
    *,
    scope: str,
    cwd: str,
    harness: str,
    name: str,
    description: str,
    content: str,
    expected_modified_ms: int | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    clean_name = _validate_name(name)
    clean_body = (content or "").replace("\x00", "").strip()
    if not clean_body:
        raise ValueError("Conteúdo do comando não pode ser vazio.")
    clean_desc = " ".join((description or "").replace("\x00", "").split())[:240]

    resolved_home = (home or Path.home()).resolve()
    if scope == "project":
        clean_cwd = (cwd or "").strip()
        if not clean_cwd:
            raise ValueError("Selecione uma pasta de projeto para criar comando de projeto.")
        root = Path(clean_cwd).expanduser().resolve()
        if not root.is_dir() or root == resolved_home:
            raise ValueError("Pasta de projeto inválida (não pode ser o HOME).")
        base_dir = root / _command_rel_dir(harness)
    else:
        root = resolved_home
        base_dir = _user_command_dir(harness, resolved_home)

    target = _ensure_within_base(base_dir, base_dir / f"{clean_name}.md")
    if expected_modified_ms is not None and target.is_file():
        current_ms = int(target.stat().st_mtime * 1000)
        if current_ms != expected_modified_ms:
            raise RuntimeError("Comando alterado em paralelo. Recarregue antes de salvar.")

    if clean_desc:
        escaped = clean_desc.replace('"', '\\"')
        text = f'---\ndescription: "{escaped}"\n---\n\n{clean_body}\n'
    else:
        text = f"{clean_body}\n"
    _atomic_write(target, text)
    parsed = _parse_command_file(target, root, scope)
    assert parsed is not None
    parsed["active"] = True
    return parsed


def delete_custom_command(
    root: str,
    relative_path: str,
    harness: str = "claude",
    *,
    home: Path | None = None,
) -> bool:
    clean_root = (root or "").strip()
    clean_rel = (relative_path or "").replace("\\", "/").strip().lstrip("/")
    if not clean_root or not clean_rel or ".." in clean_rel.split("/"):
        raise ValueError("Caminho inválido.")
    resolved_root = Path(clean_root).expanduser().resolve()
    resolved_home = (home or Path.home()).resolve()
    allowed_dir = (
        _user_command_dir(harness, resolved_home)
        if resolved_root == resolved_home
        else resolved_root / _command_rel_dir(harness)
    )
    target = _ensure_within_base(allowed_dir, resolved_root / clean_rel)
    if target.suffix.lower() != ".md" or not target.is_file():
        return False
    target.unlink()
    return True


@router.get("/admin/api/code/commands")
async def list_commands_route(
    cwd: str = Query(default=""),
    harness: str = Query(default="claude"),
) -> JsonObject:
    return {"commands": list_custom_commands(cwd=cwd, harness=harness)}


@router.put("/admin/api/code/commands")
async def put_command_route(payload: SaveCommandPayload) -> JsonObject:
    try:
        saved = save_custom_command(
            scope=payload.scope,
            cwd=payload.cwd,
            harness=payload.harness,
            name=payload.name,
            description=payload.description,
            content=payload.content,
            expected_modified_ms=payload.expected_modified_ms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"command": saved}


@router.delete("/admin/api/code/commands")
async def delete_command_route(
    root: str = Query(min_length=1),
    path: str = Query(min_length=1),
    harness: str = Query(default="claude"),
) -> JsonObject:
    try:
        deleted = delete_custom_command(root, path, harness=harness)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Comando não encontrado.")
    return {"deleted": True}
