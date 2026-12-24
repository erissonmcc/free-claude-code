from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from free_claude_code.api.code_projects import router as projects_router
from free_claude_code.api.dependencies import get_services
from free_claude_code.config.paths import linked_project_cwd
from free_claude_code.application.code_sessions.models import CodeSession


def _build_client(sessions: list[CodeSession] | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(projects_router)

    class _FakeCode:
        async def sync_project_cwd(self, session_id):
            for i, session in enumerate(sessions or []):
                if session.id == session_id:
                    cwd = linked_project_cwd(session_id)
                    if cwd is not None:
                        sessions[i] = session.model_copy(update={"cwd": cwd})
                    return sessions[i]
            return None

        async def list_sessions(self, cursor, limit, query):
            return SimpleNamespace(sessions=sessions or [], next_cursor=None, last_user_message_at={}, active_run_statuses={})

    fake_services = SimpleNamespace(code=_FakeCode())
    app.dependency_overrides[get_services] = lambda: fake_services
    return TestClient(app, base_url="http://127.0.0.1:8082", client=("127.0.0.1", 12345))


def test_projects_crud_and_project_sessions_filtering(tmp_path, monkeypatch):
    projects_file = tmp_path / "projects.json"
    monkeypatch.setenv("FCC_PROJECTS_FILE", str(projects_file))

    proj_a = tmp_path / "Alpha"
    proj_b = tmp_path / "Beta"
    proj_a.mkdir()
    proj_b.mkdir()

    sessions = [
        CodeSession(
            id="s1",
            cwd=str(proj_a.resolve()) + "/",
            model="anthropic/claude-sonnet-4-5",
            title="Corrigir login",
            harness="claude",
        ),
        CodeSession(
            id="s2",
            cwd=str(proj_b.resolve()),
            model="anthropic/claude-sonnet-4-5",
            title="Outro projeto",
            harness="claude",
        ),
    ]
    client = _build_client(sessions)

    # Initially empty
    resp = client.get("/admin/api/code/projects")
    assert resp.status_code == 200
    assert resp.json() == {"projects": []}

    # Reject non-existent directory
    bad = client.post(
        "/admin/api/code/projects",
        json={"name": "Invalido", "description": "desc", "cwd": str(tmp_path / "nope")},
    )
    assert bad.status_code == 400

    # Create project
    created = client.post(
        "/admin/api/code/projects",
        json={"name": "Alpha App", "description": "Projeto principal", "cwd": str(proj_a)},
    )
    assert created.status_code == 201
    project = created.json()["project"]
    assert project["name"] == "Alpha App"
    assert project["description"] == "Projeto principal"
    assert project["cwd"] == str(proj_a.resolve())

    assert project["auto_include_folder_chats"] is False
    # Creating a project does not import existing chats from the folder
    sess_resp = client.get(f"/admin/api/code/projects/{project['id']}/sessions")
    assert sess_resp.status_code == 200
    listed_sessions = sess_resp.json()["sessions"]
    assert [s["id"] for s in listed_sessions] == []

    # Update project
    updated = client.patch(
        f"/admin/api/code/projects/{project['id']}",
        json={"name": "Alpha v2", "description": "Nova descrição", "cwd": str(proj_b)},
    )
    assert updated.status_code == 200
    assert updated.json()["project"]["name"] == "Alpha v2"
    assert updated.json()["project"]["cwd"] == str(proj_b.resolve())

    # Changing folder does not import chats either
    sess_resp2 = client.get(f"/admin/api/code/projects/{project['id']}/sessions")
    assert [s["id"] for s in sess_resp2.json()["sessions"]] == []

    # Move / attach session s1 from another folder into this project
    moved = client.post(f"/admin/api/code/projects/{project['id']}/sessions/s1")
    assert moved.status_code == 200
    assert "s1" in moved.json()["project"]["session_ids"]
    sess_resp3 = client.get(f"/admin/api/code/projects/{project['id']}/sessions")
    assert [s["id"] for s in sess_resp3.json()["sessions"]] == ["s1"]
    assert sess_resp3.json()["sessions"][0]["cwd"] == str(proj_b.resolve())
    # Changing a linked project's folder relocates its sessions, not unrelated chats.
    relocated = client.patch(
        f"/admin/api/code/projects/{project['id']}", json={"cwd": str(proj_a)}
    )
    assert relocated.status_code == 200
    assert sessions[0].cwd == str(proj_a.resolve())
    assert sessions[1].cwd == str(proj_b.resolve())
    assert client.patch(
        f"/admin/api/code/projects/{project['id']}", json={"cwd": str(proj_b)}
    ).status_code == 200

    # Remove session s2 (whose cwd matches proj_b) from this project
    unlinked = client.delete(f"/admin/api/code/projects/{project['id']}/sessions/s2")
    assert unlinked.status_code == 200
    assert "s2" in unlinked.json()["project"]["unlinked_session_ids"]
    sess_resp4 = client.get(f"/admin/api/code/projects/{project['id']}/sessions")
    assert [s["id"] for s in sess_resp4.json()["sessions"]] == ["s1"]

    # Add and delete a project source file (Fontes)
    src_added = client.post(
        f"/admin/api/code/projects/{project['id']}/sources",
        json={"name": "CLAUDE.md", "text": "# Contexto do Projeto\nStack Kotlin"},
    )
    assert src_added.status_code == 201
    added_sources = src_added.json()["project"]["sources"]
    assert len(added_sources) == 1
    assert added_sources[0]["name"] == "CLAUDE.md"
    assert (proj_b / "CLAUDE.md").read_text(encoding="utf-8") == "# Contexto do Projeto\nStack Kotlin"

    src_deleted = client.delete(
        f"/admin/api/code/projects/{project['id']}/sources/{added_sources[0]['id']}",
    )
    assert src_deleted.status_code == 200
    assert src_deleted.json()["project"]["sources"] == []

    # Delete project
    deleted = client.delete(f"/admin/api/code/projects/{project['id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"id": project["id"], "deleted": True}
    assert client.get("/admin/api/code/projects").json() == {"projects": []}


def test_legacy_projects_and_shared_folder_only_show_explicit_links(tmp_path, monkeypatch):
    projects_file = tmp_path / "projects.json"
    monkeypatch.setenv("FCC_PROJECTS_FILE", str(projects_file))
    folder = str(tmp_path)
    records = [
        {"id": "legacy", "name": "Legacy", "cwd": folder, "session_ids": ["linked"], "auto_include_folder_chats": True},
        {"id": "missing-flag", "name": "Missing flag", "cwd": folder},
    ]
    projects_file.write_text(json.dumps({"projects": records}))
    sessions = [CodeSession(id=sid, cwd=folder, model="anthropic/claude-sonnet-4-5", title=sid, harness="claude") for sid in ("linked", "standalone")]
    client = _build_client(sessions)
    for project in client.get("/admin/api/code/projects").json()["projects"]:
        assert project["auto_include_folder_chats"] is False
    assert [s["id"] for s in client.get("/admin/api/code/projects/legacy/sessions").json()["sessions"]] == ["linked"]
    assert client.get("/admin/api/code/projects/missing-flag/sessions").json()["sessions"] == []
    new = client.post("/admin/api/code/projects", json={"name": "New", "cwd": folder}).json()["project"]
    assert client.get(f"/admin/api/code/projects/{new['id']}/sessions").json()["sessions"] == []
    assert client.post(f"/admin/api/code/projects/{new['id']}/sessions/standalone").status_code == 200
    assert [s["id"] for s in client.get(f"/admin/api/code/projects/{new['id']}/sessions").json()["sessions"]] == ["standalone"]
    assert [s["id"] for s in client.get("/admin/api/code/projects/legacy/sessions").json()["sessions"]] == ["linked"]
