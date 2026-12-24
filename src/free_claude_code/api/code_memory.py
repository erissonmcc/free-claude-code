"""Loopback-only HTTP endpoints for Koda Global Memory and Project Memory."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject
from free_claude_code.runtime.global_memory import (
    GlobalMemoryConflictError,
    GlobalMemoryError,
    GlobalMemoryNotFoundError,
    delete_global_entry,
    get_global_entry,
    load_global_memory,
    save_global_entry,
    search_global_memory,
    update_global_settings,
)
from free_claude_code.runtime.project_memory_bridge import (
    ProjectMemoryError,
    delete_project_memory_entry,
    list_project_memory,
    read_project_memory_entry,
    save_project_memory_entry,
    search_project_memory,
)

from .admin_security import require_loopback_admin

router = APIRouter(dependencies=[Depends(require_loopback_admin)])


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SaveGlobalEntryPayload(_StrictModel):
    id: str | None = Field(default=None, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)
    pinned: bool | None = None
    source: Literal["user", "agent"] = "user"
    expectedRevision: str | None = Field(default=None, max_length=32)


class UpdateGlobalSettingsPayload(_StrictModel):
    autoCaptureEnabled: bool | None = None
    digestTokenLimit: int | None = Field(default=None, ge=200, le=1500)


class SaveProjectEntryPayload(_StrictModel):
    cwd: str = Field(min_length=1, max_length=4096)
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=50000)
    expectedRevision: str | None = Field(default=None, max_length=32)


# --- Global Memory ---


@router.get("/admin/api/code/memory/global")
async def get_global_memory_route() -> JsonObject:
    return load_global_memory()


@router.get("/admin/api/code/memory/global/entry")
async def get_global_entry_route(id: str = Query(min_length=1)) -> JsonObject:
    entry = get_global_entry(id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Memória global não encontrada.")
    return {
        "id": entry.id,
        "title": entry.title,
        "content": entry.content,
        "summary": entry.summary,
        "source": entry.source,
        "pinned": entry.pinned,
        "revision": entry.revision(),
        "updatedAt": entry.updated_at,
        "approxTokens": entry.approx_tokens(),
    }


@router.get("/admin/api/code/memory/global/search")
async def search_global_memory_route(
    q: str = Query(default=""),
    limit: int = Query(default=10, ge=1, le=20),
) -> JsonObject:
    return {"matches": search_global_memory(q, limit=limit)}


@router.put("/admin/api/code/memory/global/entry")
async def put_global_entry_route(payload: SaveGlobalEntryPayload) -> JsonObject:
    try:
        entry = save_global_entry(
            payload.title,
            payload.content,
            source=payload.source,
            pinned=payload.pinned,
            entry_id=payload.id,
            expected_revision=payload.expectedRevision,
        )
    except GlobalMemoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except GlobalMemoryConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GlobalMemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"entry": {**entry.to_index_dict(), "content": entry.content}}


@router.delete("/admin/api/code/memory/global/entry")
async def delete_global_entry_route(id: str = Query(min_length=1)) -> JsonObject:
    if not delete_global_entry(id):
        raise HTTPException(status_code=404, detail="Memória global não encontrada.")
    return {"deleted": True}


@router.patch("/admin/api/code/memory/global/settings")
async def patch_global_settings_route(payload: UpdateGlobalSettingsPayload) -> JsonObject:
    try:
        updated = update_global_settings(
            auto_capture_enabled=payload.autoCaptureEnabled,
            digest_token_limit=payload.digestTokenLimit,
        )
    except GlobalMemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return updated.to_dict()


# --- Project Memory (project-local-memory MCP bridge) ---


@router.get("/admin/api/code/memory/projects")
async def list_project_memory_route(
    cwd: str = Query(default=""),
    harness: str | None = Query(default=None),
) -> JsonObject:
    try:
        return list_project_memory(cwd, harness=harness)
    except ProjectMemoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/admin/api/code/memory/projects/entry")
async def get_project_entry_route(
    cwd: str = Query(min_length=1),
    title: str = Query(min_length=1),
) -> JsonObject:
    try:
        return read_project_memory_entry(cwd, title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProjectMemoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/admin/api/code/memory/projects/search")
async def search_project_memory_route(
    cwd: str = Query(min_length=1),
    q: str = Query(default=""),
    limit: int = Query(default=30, ge=1, le=100),
) -> JsonObject:
    try:
        return search_project_memory(cwd, q, limit=limit)
    except ProjectMemoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.put("/admin/api/code/memory/projects/entry")
async def put_project_entry_route(payload: SaveProjectEntryPayload) -> JsonObject:
    try:
        return save_project_memory_entry(
            payload.cwd,
            payload.title,
            payload.content,
            expected_revision=payload.expectedRevision,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ProjectMemoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.delete("/admin/api/code/memory/projects/entry")
async def delete_project_entry_route(
    cwd: str = Query(min_length=1),
    title: str = Query(min_length=1),
) -> JsonObject:
    try:
        return delete_project_memory_entry(cwd, title)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProjectMemoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
