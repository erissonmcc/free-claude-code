"""API tests for Global Memory and Project Memory endpoints."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from free_claude_code.api.code_memory import router as memory_router
from free_claude_code.runtime.project_memory_bridge import (
    _parse_entry_body,
    _parse_index_entries,
)


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(memory_router)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url="http://127.0.0.1",
    )


@pytest.mark.asyncio
async def test_global_memory_crud_search_and_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KODA_GLOBAL_MEMORY_ROOT", str(tmp_path / "global"))
    async with _client() as client:
        empty = await client.get("/admin/api/code/memory/global")
        assert empty.status_code == 200
        assert empty.json()["entries"] == []
        assert empty.json()["digest"] == ""

        put = await client.put(
            "/admin/api/code/memory/global/entry",
            json={"title": "Idioma", "content": "Sempre responder em pt-BR.", "pinned": True},
        )
        assert put.status_code == 200
        entry = put.json()["entry"]
        eid = entry["id"]

        listed = await client.get("/admin/api/code/memory/global")
        assert listed.status_code == 200
        data = listed.json()
        assert len(data["entries"]) == 1
        assert eid in data["digest"]

        # Detail endpoint returns full content + revision.
        detail = await client.get(f"/admin/api/code/memory/global/entry?id={eid}")
        assert detail.status_code == 200
        rev = detail.json()["revision"]

        # Optimistic concurrency mismatch -> 409.
        conflict = await client.put(
            "/admin/api/code/memory/global/entry",
            json={"id": eid, "title": "Idioma", "content": "Outro", "expectedRevision": "stale000"},
        )
        assert conflict.status_code == 409

        # Search works and empty query returns [].
        assert (await client.get("/admin/api/code/memory/global/search?q=")).json()["matches"] == []
        found = (await client.get("/admin/api/code/memory/global/search?q=pt-BR")).json()["matches"]
        assert len(found) == 1 and found[0]["id"] == eid

        # Valid settings update.
        patched = await client.patch(
            "/admin/api/code/memory/global/settings",
            json={"autoCaptureEnabled": False, "digestTokenLimit": 400},
        )
        assert patched.status_code == 200
        assert patched.json()["autoCaptureEnabled"] is False
        assert patched.json()["digestTokenLimit"] == 400

        # Invalid settings limit -> 422.
        bad_limit = await client.patch(
            "/admin/api/code/memory/global/settings",
            json={"digestTokenLimit": 10},
        )
        assert bad_limit.status_code == 422

        # Delete entry.
        deleted = await client.delete(f"/admin/api/code/memory/global/entry?id={eid}")
        assert deleted.status_code == 200
        assert (await client.get(f"/admin/api/code/memory/global/entry?id={eid}")).status_code == 404

        # Confirm valid revision worked before deletion test doesn't matter; verify missing id -> 404.
        missing = await client.put(
            "/admin/api/code/memory/global/entry",
            json={"id": "gm-missing", "title": "X", "content": "Y", "expectedRevision": rev},
        )
        assert missing.status_code == 404


@pytest.mark.asyncio
async def test_project_memory_rejects_home_writes(tmp_path: Path) -> None:
    home = str(Path.home())
    async with _client() as client:
        put = await client.put(
            "/admin/api/code/memory/projects/entry",
            json={"cwd": home, "title": "Teste", "content": "Não deve gravar no HOME"},
        )
        assert put.status_code == 403

        rm = await client.delete(f"/admin/api/code/memory/projects/entry?cwd={home}&title=Teste")
        assert rm.status_code == 403


def test_project_memory_parsers_handle_edited_and_failed_summaries() -> None:
    index_text = (
        "- Project memory record titles and summaries:\n\n"
        "- **Arquitetura [Edited title]** — Resumo válido.\n"
        "- **Bug pendente** — Falha ao gerar resumo: Codex exec retornou erro.\n"
    )
    entries = _parse_index_entries(index_text)
    assert len(entries) == 2
    assert entries[0]["title"] == "Arquitetura"
    assert entries[0]["edited"] is True
    assert entries[0]["summaryFailed"] is False
    assert entries[1]["title"] == "Bug pendente"
    assert entries[1]["summaryFailed"] is True

    body_text = (
        "Local content indexes restart at 1 in each entry; metadata is protected.\n\n"
        "### Arquitetura\n"
        "- Projeto: /tmp/demo\n"
        "1: Primeira linha\n"
        "2: Segunda linha\n"
    )
    assert _parse_entry_body(body_text) == "Primeira linha\nSegunda linha"


@pytest.mark.asyncio
async def test_project_memory_roundtrip_with_real_mcp_in_tmp_dir(tmp_path: Path) -> None:
    mcp_script = Path.home() / ".codex" / "project_memory_mcp.py"
    if not mcp_script.is_file():
        pytest.skip("project_memory_mcp.py not installed")
    project_dir = tmp_path / "demo-project"
    project_dir.mkdir()
    async with _client() as client:
        saved = await client.put(
            "/admin/api/code/memory/projects/entry",
            json={"cwd": str(project_dir), "title": "Decisão inicial", "content": "Usar SQLite local."},
        )
        assert saved.status_code == 200

        listed = await client.get(f"/admin/api/code/memory/projects?cwd={project_dir}")
        assert listed.status_code == 200
        assert listed.json()["readOnlyReason"] is None
        assert any(e["title"] == "Decisão inicial" for e in listed.json()["entries"])

        detail = await client.get(
            f"/admin/api/code/memory/projects/entry?cwd={project_dir}&title=Decis%C3%A3o+inicial"
        )
        assert detail.status_code == 200
        assert "Usar SQLite local." in detail.json()["content"]
        rev = detail.json()["revision"]

        # Editing with expectedRevision must replace in place, not duplicate the record.
        edited = await client.put(
            "/admin/api/code/memory/projects/entry",
            json={
                "cwd": str(project_dir),
                "title": "Decisão inicial",
                "content": "Usar SQLite com WAL.",
                "expectedRevision": rev,
            },
        )
        assert edited.status_code == 200
        assert edited.json().get("updated") is True

        re_listed = await client.get(f"/admin/api/code/memory/projects?cwd={project_dir}")
        assert len([e for e in re_listed.json()["entries"] if e["title"] == "Decisão inicial"]) == 1

        re_detail = await client.get(
            f"/admin/api/code/memory/projects/entry?cwd={project_dir}&title=Decis%C3%A3o+inicial"
        )
        assert re_detail.json()["content"] == "Usar SQLite com WAL."

        searched = await client.get(
            f"/admin/api/code/memory/projects/search?cwd={project_dir}&q=WAL"
        )
        assert searched.status_code == 200
        assert searched.json()["matches"] or "WAL" in searched.json()["raw"]

        deleted = await client.delete(
            f"/admin/api/code/memory/projects/entry?cwd={project_dir}&title=Decis%C3%A3o+inicial"
        )
        assert deleted.status_code == 200
