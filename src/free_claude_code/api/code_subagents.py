"""Discover and manage subagent definitions for Claude, Codex, and Antigravity."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin
from .code_commands import _atomic_write, _ensure_within_base
from .code_skills import _parse_frontmatter

router = APIRouter(dependencies=[Depends(require_loopback_admin)])

AGENT_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}$")

AGY_BUILTIN_SUBAGENTS: tuple[dict[str, Any], ...] = (
    {
        "name": "self",
        "description": "Subagente que herda ferramentas, instruções e modelo do agente principal.",
        "model": None,
        "tools": None,
        "instructions": "",
        "scope": "builtin",
        "format": "builtin",
        "root": "",
        "relativePath": "",
        "editable": False,
        "error": None,
        "tokens": 25,
    },
    {
        "name": "research",
        "description": "Subagente somente leitura para explorar o código e pesquisar documentação.",
        "model": None,
        "tools": None,
        "instructions": "",
        "scope": "builtin",
        "format": "builtin",
        "root": "",
        "relativePath": "",
        "editable": False,
        "error": None,
        "tokens": 25,
    },
    {
        "name": "image-generator",
        "description": "Subagente especializado em gerar ou editar imagens a partir de um briefing.",
        "model": None,
        "tools": None,
        "instructions": "",
        "scope": "builtin",
        "format": "builtin",
        "root": "",
        "relativePath": "",
        "editable": False,
        "error": None,
        "tokens": 25,
    },
)


class SaveSubagentPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: Literal["project", "user"] = "user"
    cwd: str = Field(default="", max_length=4096)
    harness: Literal["claude", "codex"] = "claude"
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=500)
    model: str | None = Field(default=None, max_length=120)
    tools: list[str] | None = None
    instructions: str = Field(min_length=1, max_length=32000)


def _agent_rel_dir(harness: str) -> str:
    return ".codex/agents" if harness == "codex" else ".claude/agents"


def _agent_user_dir(harness: str, home: Path) -> Path:
    return home / (".codex" if harness == "codex" else ".claude") / "agents"


def _agent_ext(harness: str) -> str:
    return ".toml" if harness == "codex" else ".md"


def _estimate_meta_tokens(name: str, description: str) -> int:
    return max(25, (len(name) + len(description)) // 4)


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "")


def _parse_tools(raw: str | list[Any] | None) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    clean = raw.strip()
    if not clean:
        return None
    if clean.startswith("[") and clean.endswith("]"):
        clean = clean[1:-1]
    return [part.strip().strip("'\"") for part in clean.split(",") if part.strip().strip("'\"")]


def _parse_md_agent(file_path: Path, root: Path, scope: str) -> dict[str, Any]:
    rel = file_path.resolve().relative_to(root.resolve()).as_posix()
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {
            "name": file_path.stem, "description": "", "model": None, "tools": None,
            "instructions": "", "scope": scope, "format": "md", "root": str(root.resolve()),
            "relativePath": rel, "editable": False, "error": f"Erro de leitura: {exc}", "tokens": 25,
        }
    meta = _parse_frontmatter(raw)
    body = raw
    if raw.startswith("---\n") or raw.startswith("---\r\n"):
        lines = raw.splitlines()
        closed = False
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                body = "\n".join(lines[idx + 1 :]).strip()
                closed = True
                break
        if not closed:
            return {
                "name": file_path.stem, "description": "", "model": None, "tools": None,
                "instructions": raw, "scope": scope, "format": "md", "root": str(root.resolve()),
                "relativePath": rel, "editable": True, "error": "Frontmatter YAML não fechado.", "tokens": 25,
            }
    name = (meta.get("name") or file_path.stem).strip()
    desc = " ".join((meta.get("description") or "").split())
    model = (meta.get("model") or "").strip() or None
    tools = _parse_tools(meta.get("tools")) if "tools" in meta else None
    return {
        "name": name,
        "description": desc,
        "model": model,
        "tools": tools,
        "instructions": body.strip(),
        "scope": scope,
        "format": "md",
        "root": str(root.resolve()),
        "relativePath": rel,
        "editable": True,
        "error": None,
        "tokens": _estimate_meta_tokens(name, desc),
    }


def _parse_toml_agent(file_path: Path, root: Path, scope: str) -> dict[str, Any]:
    rel = file_path.resolve().relative_to(root.resolve()).as_posix()
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        parsed = tomllib.loads(raw)
    except (OSError, ValueError) as exc:
        return {
            "name": file_path.stem, "description": "", "model": None, "tools": None,
            "instructions": "", "scope": scope, "format": "toml", "root": str(root.resolve()),
            "relativePath": rel, "editable": True, "error": f"TOML inválido: {exc}", "tokens": 25,
        }
    name = str(parsed.get("name") or file_path.stem).strip()
    desc = " ".join(str(parsed.get("description") or "").split())
    model = str(parsed.get("model") or "").strip() or None
    tools = _parse_tools(parsed.get("tools")) if "tools" in parsed else None
    instructions = str(parsed.get("developer_instructions") or parsed.get("instructions") or "").strip()
    return {
        "name": name,
        "description": desc,
        "model": model,
        "tools": tools,
        "instructions": instructions,
        "scope": scope,
        "format": "toml",
        "root": str(root.resolve()),
        "relativePath": rel,
        "editable": True,
        "error": None,
        "tokens": _estimate_meta_tokens(name, desc),
    }


def _scan_agents_dir(directory: Path, root: Path, scope: str, harness: str) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    ext = _agent_ext(harness)
    found: list[dict[str, Any]] = []
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []
    for entry in entries:
        if entry.name.startswith(".") or entry.suffix.lower() != ext or not entry.is_file():
            continue
        item = _parse_toml_agent(entry, root, scope) if ext == ".toml" else _parse_md_agent(entry, root, scope)
        found.append(item)
    return found


def list_subagent_definitions(
    cwd: str = "",
    harness: str = "claude",
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    if harness == "antigravity":
        return {
            "definitions": [dict(item) for item in AGY_BUILTIN_SUBAGENTS],
            "supportsCustomDefinitions": False,
        }
    resolved_home = (home or Path.home()).resolve()
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    clean_cwd = (cwd or "").strip()
    if clean_cwd:
        cwd_path = Path(clean_cwd).expanduser()
        if cwd_path.is_dir() and cwd_path.resolve() != resolved_home:
            for item in _scan_agents_dir(cwd_path / _agent_rel_dir(harness), cwd_path, "project", harness):
                item["active"] = item["name"].lower() not in seen
                seen.add(item["name"].lower())
                items.append(item)
    for item in _scan_agents_dir(_agent_user_dir(harness, resolved_home), resolved_home, "user", harness):
        item["active"] = item["name"].lower() not in seen
        seen.add(item["name"].lower())
        items.append(item)
    items.sort(key=lambda r: (0 if r["scope"] == "project" else 1, r["name"].lower()))
    return {
        "definitions": items,
        "supportsCustomDefinitions": True,
    }


def save_subagent_definition(
    *,
    scope: str,
    cwd: str,
    harness: str,
    name: str,
    description: str,
    model: str | None,
    tools: list[str] | None,
    instructions: str,
    home: Path | None = None,
) -> dict[str, Any]:
    if harness not in ("claude", "codex"):
        raise ValueError("Este backend não suporta definições personalizadas de subagentes.")
    clean_name = (name or "").strip()
    if not AGENT_NAME_RE.match(clean_name):
        raise ValueError("Nome inválido. Use letras, números, '-' ou '_' (máx. 49 caracteres).")
    clean_desc = " ".join((description or "").replace("\x00", "").split())[:500]
    clean_model = (model or "").replace("\x00", "").strip() or None
    clean_instr = (instructions or "").replace("\x00", "").strip()
    if not clean_instr:
        raise ValueError("Informe as instruções do subagente.")
    clean_tools = [t.strip() for t in tools if t.strip()] if tools is not None else None

    resolved_home = (home or Path.home()).resolve()
    if scope == "project":
        clean_cwd = (cwd or "").strip()
        if not clean_cwd:
            raise ValueError("Selecione uma pasta de projeto.")
        root = Path(clean_cwd).expanduser().resolve()
        if not root.is_dir() or root == resolved_home:
            raise ValueError("Pasta de projeto inválida (não pode ser o HOME).")
        base_dir = root / _agent_rel_dir(harness)
    else:
        root = resolved_home
        base_dir = _agent_user_dir(harness, resolved_home)

    target = _ensure_within_base(base_dir, base_dir / f"{clean_name}{_agent_ext(harness)}")
    if harness == "codex":
        lines = [
            f'name = "{_toml_escape(clean_name)}"',
            f'description = "{_toml_escape(clean_desc)}"',
        ]
        if clean_model:
            lines.append(f'model = "{_toml_escape(clean_model)}"')
        if clean_tools is not None:
            rendered = ", ".join(f'"{_toml_escape(t)}"' for t in clean_tools)
            lines.append(f"tools = [{rendered}]")
        safe_body = clean_instr.replace('"""', '\\"\\"\\"')
        lines.append(f'developer_instructions = """\n{safe_body}\n"""')
        _atomic_write(target, "\n".join(lines) + "\n")
        return _parse_toml_agent(target, root, scope)
    else:
        fm = [
            "---",
            f'name: "{_toml_escape(clean_name)}"',
            f'description: "{_toml_escape(clean_desc)}"',
        ]
        if clean_model:
            fm.append(f'model: "{_toml_escape(clean_model)}"')
        if clean_tools is not None:
            fm.append(f"tools: {', '.join(clean_tools)}")
        fm.append("---")
        _atomic_write(target, "\n".join(fm) + f"\n\n{clean_instr}\n")
        return _parse_md_agent(target, root, scope)


def delete_subagent_definition(
    root: str,
    relative_path: str,
    harness: str = "claude",
    *,
    home: Path | None = None,
) -> bool:
    if harness not in ("claude", "codex"):
        raise ValueError("Backend não suporta remoção de definições.")
    clean_root = (root or "").strip()
    clean_rel = (relative_path or "").replace("\\", "/").strip().lstrip("/")
    if not clean_root or not clean_rel or ".." in clean_rel.split("/"):
        raise ValueError("Caminho inválido.")
    resolved_root = Path(clean_root).expanduser().resolve()
    resolved_home = (home or Path.home()).resolve()
    allowed_dir = (
        _agent_user_dir(harness, resolved_home)
        if resolved_root == resolved_home
        else resolved_root / _agent_rel_dir(harness)
    )
    target = _ensure_within_base(allowed_dir, resolved_root / clean_rel)
    if target.suffix.lower() != _agent_ext(harness) or not target.is_file():
        return False
    target.unlink()
    return True


@router.get("/admin/api/code/subagents/definitions")
async def list_subagent_defs_route(
    cwd: str = Query(default=""),
    harness: str = Query(default="claude"),
) -> JsonObject:
    return list_subagent_definitions(cwd=cwd, harness=harness)


@router.put("/admin/api/code/subagents/definitions")
async def put_subagent_def_route(payload: SaveSubagentPayload) -> JsonObject:
    try:
        saved = save_subagent_definition(
            scope=payload.scope,
            cwd=payload.cwd,
            harness=payload.harness,
            name=payload.name,
            description=payload.description,
            model=payload.model,
            tools=payload.tools,
            instructions=payload.instructions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"definition": saved}


@router.delete("/admin/api/code/subagents/definitions")
async def delete_subagent_def_route(
    root: str = Query(min_length=1),
    path: str = Query(min_length=1),
    harness: str = Query(default="claude"),
) -> JsonObject:
    try:
        deleted = delete_subagent_definition(root, path, harness=harness)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Definição não encontrada.")
    return {"deleted": True}
