"""Loopback-only persistent project registry endpoints."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.application.code_sessions import CodeUnavailableError
from free_claude_code.application.code_sessions.models import CodeNotFoundError
from free_claude_code.config.paths import projects_file_path
from free_claude_code.core.json_types import JsonObject

from .admin_security import require_loopback_admin
from .dependencies import get_services
from .ports import ApiServices

router = APIRouter(dependencies=[Depends(require_loopback_admin)])

MAX_SESSION_SCAN_PAGES = 20


class ProjectPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateProjectPayload(ProjectPayload):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    cwd: str = Field(min_length=1, max_length=4096)


class UpdateProjectPayload(ProjectPayload):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    cwd: str | None = Field(default=None, min_length=1, max_length=4096)


class AddProjectSourcePayload(ProjectPayload):
    name: str = Field(min_length=1, max_length=255)
    content_base64: str | None = None
    text: str | None = None


def normalize_project_path(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(status_code=400, detail="Pasta do projeto inválida.")
    expanded = os.path.expanduser(cleaned)
    normalized = os.path.normpath(expanded)
    if normalized != "/" and normalized.endswith("/"):
        normalized = normalized.rstrip("/")
    return normalized


def _resolve_existing_dir(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(status_code=400, detail="Pasta do projeto inválida.")
    try:
        resolved = Path(cleaned).expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Pasta do projeto não encontrada: {cleaned}",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Não foi possível acessar a pasta do projeto: {exc}",
        ) from exc
    if not resolved.is_dir():
        raise HTTPException(
            status_code=400,
            detail="O caminho informado não é uma pasta.",
        )
    text = str(resolved)
    return text.rstrip("/") if text != "/" else text


def _load_projects() -> list[dict[str, object]]:
    path = projects_file_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    raw_items = data.get("projects") if isinstance(data, dict) else None
    if not isinstance(raw_items, list):
        return []
    result: list[dict[str, object]] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        project_id = str(entry.get("id") or "").strip()
        name = str(entry.get("name") or "").strip()
        cwd = str(entry.get("cwd") or "").strip()
        if not project_id or not name or not cwd:
            continue
        description = str(entry.get("description") or "").strip()
        created_at = int(entry.get("created_at") or 0)
        updated_at = int(entry.get("updated_at") or created_at)
        raw_sources = entry.get("sources")
        sources: list[dict[str, object]] = []
        if isinstance(raw_sources, list):
            for src in raw_sources:
                if not isinstance(src, dict):
                    continue
                src_id = str(src.get("id") or "").strip()
                src_name = str(src.get("name") or "").strip()
                src_path = str(src.get("path") or "").strip()
                if not src_id or not src_name:
                    continue
                sources.append(
                    {
                        "id": src_id,
                        "name": src_name,
                        "path": src_path,
                        "size": int(src.get("size") or 0),
                        "added_at": int(src.get("added_at") or created_at),
                    }
                )
        raw_session_ids = entry.get("session_ids")
        session_ids: list[str] = []
        if isinstance(raw_session_ids, list):
            for sid in raw_session_ids:
                clean_sid = str(sid or "").strip()
                if clean_sid and clean_sid not in session_ids:
                    session_ids.append(clean_sid)
        raw_unlinked_ids = entry.get("unlinked_session_ids")
        unlinked_session_ids: list[str] = []
        if isinstance(raw_unlinked_ids, list):
            for sid in raw_unlinked_ids:
                clean_sid = str(sid or "").strip()
                if clean_sid and clean_sid not in unlinked_session_ids:
                    unlinked_session_ids.append(clean_sid)
        result.append(
            {
                "id": project_id,
                "name": name,
                "description": description,
                "cwd": cwd.rstrip("/") if cwd != "/" else cwd,
                "created_at": created_at,
                "updated_at": updated_at,
                "sources": sources,
                "auto_include_folder_chats": False,
                "session_ids": session_ids,
                "unlinked_session_ids": unlinked_session_ids,
            }
        )
    result.sort(
        key=lambda item: (int(item["updated_at"]), int(item["created_at"])),
        reverse=True,
    )
    return result


def _save_projects(projects: list[dict[str, object]]) -> None:
    path = projects_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"version": 1, "projects": projects}, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".projects-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clean_name(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Informe o nome do projeto.")
    return cleaned


@router.get("/admin/api/code/projects")
async def list_projects() -> JsonObject:
    return {"projects": _load_projects()}


@router.post("/admin/api/code/projects", status_code=201)
async def create_project(payload: CreateProjectPayload) -> JsonObject:
    name = _clean_name(payload.name)
    description = payload.description.strip()
    cwd = _resolve_existing_dir(payload.cwd)
    now = int(time.time() * 1000)
    project: dict[str, object] = {
        "id": str(uuid.uuid4()),
        "name": name,
        "description": description,
        "cwd": cwd,
        "created_at": now,
        "updated_at": now,
        "sources": [],
        "auto_include_folder_chats": False,
        "session_ids": [],
        "unlinked_session_ids": [],
    }
    projects = _load_projects()
    projects.insert(0, project)
    _save_projects(projects)
    return {"project": project}


async def _sync_linked_sessions(services: ApiServices, session_ids: list[str]) -> None:
    if services.code is None:
        return
    for sid in session_ids:
        try:
            await services.code.sync_project_cwd(sid)
        except CodeNotFoundError:
            # A registry can retain links to conversations removed elsewhere.
            continue


@router.patch("/admin/api/code/projects/{project_id}")
async def update_project(
    project_id: str, payload: UpdateProjectPayload,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    projects = _load_projects()
    target = next((item for item in projects if item["id"] == project_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    if payload.name is not None:
        target["name"] = _clean_name(payload.name)
    if payload.description is not None:
        target["description"] = payload.description.strip()
    if payload.cwd is not None:
        target["cwd"] = _resolve_existing_dir(payload.cwd)
    target["updated_at"] = int(time.time() * 1000)
    projects.sort(
        key=lambda item: (int(item["updated_at"]), int(item["created_at"])),
        reverse=True,
    )
    _save_projects(projects)
    if payload.cwd is not None:
        await _sync_linked_sessions(services, list(target.get("session_ids") or []))
    return {"project": target}


@router.delete("/admin/api/code/projects/{project_id}")
async def delete_project(project_id: str) -> JsonObject:
    projects = _load_projects()
    remaining = [item for item in projects if item["id"] != project_id]
    if len(remaining) == len(projects):
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    _save_projects(remaining)
    return {"id": project_id, "deleted": True}


@router.post("/admin/api/code/projects/{project_id}/sources", status_code=201)
async def add_project_source(
    project_id: str,
    payload: AddProjectSourcePayload,
) -> JsonObject:
    projects = _load_projects()
    target = next((item for item in projects if item["id"] == project_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    safe_name = os.path.basename(payload.name.strip().replace("\\", "/"))
    if not safe_name or safe_name in {".", ".."} or "\x00" in safe_name:
        raise HTTPException(status_code=400, detail="Nome de fonte inválido.")

    root_dir = Path(_resolve_existing_dir(str(target["cwd"])))
    dest_path = root_dir / safe_name
    raw_bytes: bytes | None = None
    if payload.content_base64 is not None:
        try:
            raw_bytes = base64.b64decode(payload.content_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Conteúdo do arquivo inválido.") from exc
    elif payload.text is not None:
        raw_bytes = payload.text.encode("utf-8")

    if raw_bytes is not None:
        if len(raw_bytes) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="A fonte excede o limite de 10 MB.")
        try:
            dest_path.write_bytes(raw_bytes)
        except OSError as exc:
            raise HTTPException(
                status_code=400, detail=f"Não foi possível salvar a fonte na pasta: {exc}"
            ) from exc
    elif not dest_path.exists():
        raise HTTPException(status_code=404, detail="Arquivo não encontrado na pasta do projeto.")

    size = dest_path.stat().st_size if dest_path.exists() else (len(raw_bytes) if raw_bytes else 0)
    now = int(time.time() * 1000)
    sources = list(target.get("sources") or []) if isinstance(target.get("sources"), list) else []
    sources = [s for s in sources if isinstance(s, dict) and s.get("name") != safe_name]
    source_entry: dict[str, object] = {
        "id": str(uuid.uuid4()),
        "name": safe_name,
        "path": str(dest_path),
        "size": size,
        "added_at": now,
    }
    sources.insert(0, source_entry)
    target["sources"] = sources
    target["updated_at"] = now
    _save_projects(projects)
    return {"project": target, "source": source_entry}


@router.delete("/admin/api/code/projects/{project_id}/sources/{source_id}")
async def delete_project_source(project_id: str, source_id: str) -> JsonObject:
    projects = _load_projects()
    target = next((item for item in projects if item["id"] == project_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    sources = list(target.get("sources") or []) if isinstance(target.get("sources"), list) else []
    target["sources"] = [s for s in sources if isinstance(s, dict) and s.get("id") != source_id]
    target["updated_at"] = int(time.time() * 1000)
    _save_projects(projects)
    return {"project": target, "deleted": True}


@router.get("/admin/api/code/projects/{project_id}/sessions")
async def list_project_sessions(
    project_id: str,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    projects = _load_projects()
    target = next((item for item in projects if item["id"] == project_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    if services.code is None:
        raise CodeUnavailableError("Code sessions is unavailable in this FCC runtime.")

    from .code_sessions_routes import _session_payload

    target_session_ids = set(
        target.get("session_ids") if isinstance(target.get("session_ids"), list) else []
    )
    target_unlinked_ids = set(
        target.get("unlinked_session_ids")
        if isinstance(target.get("unlinked_session_ids"), list)
        else []
    )
    matched: list[JsonObject] = []
    if not target_session_ids:
        return {"project": target, "sessions": matched}
    await _sync_linked_sessions(services, sorted(target_session_ids - target_unlinked_ids))
    cursor: tuple[int, str] | None = None
    seen_cursors: set[tuple[int, str]] = set()
    for _ in range(MAX_SESSION_SCAN_PAGES):
        page = await services.code.list_sessions(cursor, 25, "")
        for session in page.sessions:
            if session.id not in target_session_ids or session.id in target_unlinked_ids:
                continue
            payload = _session_payload(
                session,
                last_user_message_at=page.last_user_message_at.get(session.id),
                active_run_status=page.active_run_statuses.get(session.id),
                include_run_state=True,
            )
            matched.append(payload)
        if not page.next_cursor or page.next_cursor in seen_cursors:
            break
        seen_cursors.add(page.next_cursor)
        cursor = page.next_cursor
    return {"project": target, "sessions": matched}


@router.post("/admin/api/code/projects/{project_id}/sessions/{session_id}")
async def attach_session_to_project(
    project_id: str,
    session_id: str,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    clean_sid = session_id.strip()
    if not clean_sid:
        raise HTTPException(status_code=400, detail="Identificador da conversa inválido.")
    projects = _load_projects()
    target = next((item for item in projects if item["id"] == project_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    now = int(time.time() * 1000)
    for item in projects:
        existing = list(item.get("session_ids") or []) if isinstance(item.get("session_ids"), list) else []
        unlinked = (
            list(item.get("unlinked_session_ids") or [])
            if isinstance(item.get("unlinked_session_ids"), list)
            else []
        )
        if item["id"] == project_id:
            if clean_sid not in existing:
                existing.insert(0, clean_sid)
            item["session_ids"] = existing
            item["unlinked_session_ids"] = [s for s in unlinked if s != clean_sid]
            item["updated_at"] = now
        elif clean_sid in existing:
            item["session_ids"] = [s for s in existing if s != clean_sid]
    _save_projects(projects)
    await _sync_linked_sessions(services, [clean_sid])
    return {"project": target, "session_id": clean_sid}


@router.delete("/admin/api/code/projects/{project_id}/sessions/{session_id}")
async def remove_session_from_project(
    project_id: str,
    session_id: str,
) -> JsonObject:
    clean_sid = session_id.strip()
    if not clean_sid:
        raise HTTPException(status_code=400, detail="Identificador da conversa inválido.")
    projects = _load_projects()
    target = next((item for item in projects if item["id"] == project_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    existing = list(target.get("session_ids") or []) if isinstance(target.get("session_ids"), list) else []
    unlinked = (
        list(target.get("unlinked_session_ids") or [])
        if isinstance(target.get("unlinked_session_ids"), list)
        else []
    )
    target["session_ids"] = [s for s in existing if s != clean_sid]
    if clean_sid not in unlinked:
        unlinked.insert(0, clean_sid)
    target["unlinked_session_ids"] = unlinked
    target["updated_at"] = int(time.time() * 1000)
    _save_projects(projects)
    return {"project": target, "session_id": clean_sid, "removed": True}
