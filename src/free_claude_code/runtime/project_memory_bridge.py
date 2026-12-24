"""Thin stdio JSON-RPC bridge to the existing `project-local-memory` MCP server."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

_INDEX_LINE_RE = re.compile(r"^- \*\*(.+?)\*\* — (.*)$")
_NUMBERED_LINE_RE = re.compile(r"^\d+: (.*)$")
_SUBPROCESS_TIMEOUT_S = 10


class ProjectMemoryError(RuntimeError):
    """Raised when the project-local-memory MCP call fails."""


def _mcp_script_path() -> Path:
    return Path.home() / ".codex" / "project_memory_mcp.py"


def _is_home_root(cwd: str) -> bool:
    clean = (cwd or "").strip()
    if not clean:
        return True
    try:
        resolved = Path(clean).expanduser().resolve()
        return resolved == Path.home().resolve()
    except OSError:
        return True


def call_project_memory_tool(
    cwd: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    mcp_script: Path | None = None,
) -> tuple[str, bool]:
    """Invoke one tool on project_memory_mcp.py using JSON-RPC over stdio."""
    script = mcp_script or _mcp_script_path()
    if not script.is_file():
        raise ProjectMemoryError("Servidor MCP project-local-memory não encontrado.")
    clean_cwd = (cwd or "").strip()
    if not clean_cwd:
        raise ProjectMemoryError("Selecione uma pasta de projeto para acessar a memória.")
    target_dir = Path(clean_cwd).expanduser()
    if not target_dir.is_dir():
        raise ProjectMemoryError("Pasta do projeto não encontrada.")

    env = os.environ.copy()
    env["CODEX_PROJECT_MEMORY_ROOT"] = str(target_dir.resolve())
    python_bin = sys.executable or "/data/data/com.termux/files/usr/bin/python"

    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "koda", "version": "1.0"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments or {}},
        },
    ]
    payload = "\n".join(json.dumps(req, ensure_ascii=False) for req in requests) + "\n"
    try:
        proc = subprocess.run(
            [python_bin, str(script)],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(target_dir.resolve()),
            timeout=_SUBPROCESS_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProjectMemoryError("Tempo esgotado ao consultar project-local-memory.") from exc
    except OSError as exc:
        raise ProjectMemoryError(f"Falha ao iniciar project-local-memory: {exc}") from exc

    response: dict[str, Any] | None = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("id") == 2:
            response = obj
            break

    if response is None:
        detail = (proc.stderr or "").strip()[:240]
        raise ProjectMemoryError(detail or "Resposta inválida do project-local-memory.")
    if "error" in response:
        err = response["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise ProjectMemoryError(str(msg or "Erro no project-local-memory."))

    result = response.get("result") or {}
    is_error = bool(result.get("isError", False))
    content = result.get("content") or []
    text_parts = [str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
    return "\n".join(text_parts), is_error


def _parse_index_entries(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for raw in text.splitlines():
        match = _INDEX_LINE_RE.match(raw.strip())
        if not match:
            continue
        title = match.group(1).strip()
        summary = match.group(2).strip()
        edited = title.endswith(" [Edited title]")
        clean_title = title.removesuffix(" [Edited title]") if edited else title
        entries.append(
            {
                "title": clean_title,
                "displayTitle": title,
                "summary": summary,
                "summaryFailed": summary.lower().startswith("falha ao gerar resumo"),
                "edited": edited,
            }
        )
    return entries


def _parse_entry_body(text: str) -> str:
    body_lines: list[str] = []
    for raw in text.splitlines():
        match = _NUMBERED_LINE_RE.match(raw)
        if match:
            body_lines.append(match.group(1))
    return "\n".join(body_lines).strip()


def _content_revision(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def read_codex_memory_flags(home: Path | None = None) -> dict[str, bool] | None:
    cfg = (home or Path.home()) / ".codex" / "config.toml"
    if not cfg.is_file():
        return None
    try:
        parsed = tomllib.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    mem = parsed.get("memories")
    if not isinstance(mem, dict):
        return None
    return {
        "dedicatedTools": bool(mem.get("dedicated_tools", False)),
        "generateMemories": bool(mem.get("generate_memories", False)),
        "useMemories": bool(mem.get("use_memories", False)),
    }


def list_agy_knowledge_files(home: Path | None = None) -> list[dict[str, Any]]:
    base = (home or Path.home()) / ".gemini" / "antigravity-cli" / "knowledge"
    if not base.is_dir():
        return []
    files: list[dict[str, Any]] = []
    try:
        for entry in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file():
                files.append({"name": entry.name, "bytes": entry.stat().st_size})
    except OSError:
        return []
    return files


def list_project_memory(
    cwd: str,
    *,
    harness: str | None = None,
    mcp_script: Path | None = None,
) -> dict[str, Any]:
    read_only_reason: str | None = None
    if _is_home_root(cwd):
        read_only_reason = "O diretório HOME não é um projeto. Selecione uma pasta de projeto para criar ou editar memórias."
    text, is_error = call_project_memory_tool(cwd, "project_memory_read", {}, mcp_script=mcp_script)
    if is_error:
        raise ProjectMemoryError(text or "Não foi possível ler a memória do projeto.")
    return {
        "projectRoot": str(Path(cwd).expanduser().resolve()) if (cwd or "").strip() else "",
        "readOnlyReason": read_only_reason,
        "entries": _parse_index_entries(text),
        "codexFlags": read_codex_memory_flags() if harness == "codex" else None,
        "knowledgeFiles": list_agy_knowledge_files() if harness == "antigravity" else [],
    }


def read_project_memory_entry(
    cwd: str,
    title: str,
    *,
    mcp_script: Path | None = None,
) -> dict[str, Any]:
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("Título obrigatório.")
    text, is_error = call_project_memory_tool(cwd, "project_memory_read", {"title": clean_title}, mcp_script=mcp_script)
    if is_error:
        raise ProjectMemoryError(text or "Não foi possível abrir esta memória.")
    body = _parse_entry_body(text)
    return {
        "title": clean_title,
        "content": body,
        "revision": _content_revision(body),
    }


def search_project_memory(
    cwd: str,
    query: str,
    limit: int = 30,
    *,
    mcp_script: Path | None = None,
) -> dict[str, Any]:
    clean_q = (query or "").strip()
    if not clean_q:
        return {"matches": [], "raw": ""}
    safe_limit = max(1, min(100, int(limit)))
    text, is_error = call_project_memory_tool(
        cwd,
        "project_memory_search",
        {"query": clean_q, "max_results": safe_limit, "context_before": 0, "context_after": 0},
        mcp_script=mcp_script,
    )
    if is_error:
        raise ProjectMemoryError(text or "Falha na busca de memória do projeto.")
    matches: list[dict[str, Any]] = []
    for raw in text.splitlines():
        m = re.match(r"^([^:>]+):(\d+)[> ]\s?(.*)$", raw)
        if m:
            matches.append({"source": m.group(1), "line": int(m.group(2)), "snippet": m.group(3)})
    return {"matches": matches[:safe_limit], "raw": text if not matches else ""}


def save_project_memory_entry(
    cwd: str,
    title: str,
    content: str,
    *,
    expected_revision: str | None = None,
    mcp_script: Path | None = None,
) -> dict[str, Any]:
    if _is_home_root(cwd):
        raise PermissionError("Não é permitido criar ou editar memória de projeto no diretório HOME.")
    clean_title = (title or "").strip()
    clean_content = (content or "").strip()
    if not clean_title or not clean_content:
        raise ValueError("Título e conteúdo são obrigatórios.")
    if expected_revision:
        current = read_project_memory_entry(cwd, clean_title, mcp_script=mcp_script)
        if current["revision"] != expected_revision:
            raise RuntimeError("Esta memória foi alterada em paralelo. Recarregue antes de salvar.")
        line_count = max(1, len(current["content"].splitlines()))
        text, is_error = call_project_memory_tool(
            cwd,
            "project_memory_replace",
            {
                "record_title": clean_title,
                "start_line": 1,
                "end_line": line_count,
                "content": clean_content,
            },
            mcp_script=mcp_script,
        )
        if is_error:
            raise ProjectMemoryError(text or "Não foi possível atualizar a memória do projeto.")
        return {"saved": True, "updated": True, "detail": text}
    text, is_error = call_project_memory_tool(
        cwd,
        "project_memory_save",
        {"title": clean_title, "content": clean_content, "mode": "append"},
        mcp_script=mcp_script,
    )
    if is_error:
        raise ProjectMemoryError(text or "Não foi possível salvar na memória do projeto.")
    return {"saved": True, "detail": text}


def delete_project_memory_entry(
    cwd: str,
    title: str,
    *,
    mcp_script: Path | None = None,
) -> dict[str, Any]:
    if _is_home_root(cwd):
        raise PermissionError("Não é permitido remover memória no diretório HOME.")
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("Título obrigatório.")
    text, is_error = call_project_memory_tool(
        cwd,
        "project_memory_remove",
        {"record_title": clean_title},
        mcp_script=mcp_script,
    )
    if is_error:
        raise ProjectMemoryError(text or "Não foi possível remover a memória.")
    return {"deleted": True, "detail": text}
