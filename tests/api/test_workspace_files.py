from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from free_claude_code.api.admin_security import require_loopback_admin
from free_claude_code.api.workspace_files import router as workspace_files_router


def _client() -> TestClient:
    app = FastAPI()
    app.dependency_overrides[require_loopback_admin] = lambda: None
    app.include_router(workspace_files_router)
    return TestClient(app)


def test_list_read_write_create_rename_delete_and_search(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02\xff")

    client = _client()
    root = str(tmp_path)

    # List root
    resp = client.get("/admin/api/code/files/list", params={"root": root, "show_hidden": "true"})
    assert resp.status_code == 200
    entries = resp.json()["entries"]
    assert entries[0]["name"] == "src"
    assert entries[0]["is_dir"] is True
    names = [e["name"] for e in entries]
    assert ".env" in names and "bin.dat" in names

    # Read text file
    read_resp = client.get("/admin/api/code/files/read", params={"root": root, "path": "src/main.py"})
    assert read_resp.status_code == 200
    data = read_resp.json()
    assert data["content"] == "print('hi')\n"
    assert data["is_binary"] is False
    assert data["line_count"] == 2

    # Read binary file safely
    bin_resp = client.get("/admin/api/code/files/read", params={"root": root, "path": "bin.dat"})
    assert bin_resp.status_code == 200
    assert bin_resp.json()["is_binary"] is True

    # Write file atomically
    write_resp = client.put(
        "/admin/api/code/files/write",
        json={
            "root": root,
            "path": "src/main.py",
            "content": "print('updated')\n",
            "expected_modified_ms": data["modified_ms"],
        },
    )
    assert write_resp.status_code == 200
    assert (tmp_path / "src" / "main.py").read_text(encoding="utf-8") == "print('updated')\n"

    # Conflict on stale modified_ms
    conflict_resp = client.put(
        "/admin/api/code/files/write",
        json={
            "root": root,
            "path": "src/main.py",
            "content": "stale\n",
            "expected_modified_ms": 1,
        },
    )
    assert conflict_resp.status_code == 409

    # Create folder and file
    mkdir_resp = client.post(
        "/admin/api/code/files/create",
        json={"root": root, "path": "docs", "is_dir": True},
    )
    assert mkdir_resp.status_code == 201
    mkfile_resp = client.post(
        "/admin/api/code/files/create",
        json={"root": root, "path": "docs/notes.md", "is_dir": False, "content": "# Hello\n"},
    )
    assert mkfile_resp.status_code == 201

    # Search
    search_resp = client.get("/admin/api/code/files/search", params={"root": root, "q": "notes"})
    assert search_resp.status_code == 200
    assert [e["path"] for e in search_resp.json()["entries"]] == ["docs/notes.md"]

    # Rename
    rename_resp = client.post(
        "/admin/api/code/files/rename",
        json={"root": root, "path": "docs/notes.md", "new_path": "docs/readme.md"},
    )
    assert rename_resp.status_code == 200
    assert rename_resp.json()["entry"]["path"] == "docs/readme.md"
    assert (tmp_path / "docs" / "readme.md").exists()

    # Delete
    del_resp = client.post(
        "/admin/api/code/files/delete",
        json={"root": root, "path": "docs"},
    )
    assert del_resp.status_code == 200
    assert not (tmp_path / "docs").exists()


def test_path_traversal_and_symlink_escape_are_rejected(tmp_path):
    workspace = tmp_path / "proj"
    outside = tmp_path / "secret.txt"
    workspace.mkdir()
    outside.write_text("top-secret", encoding="utf-8")
    (workspace / "escape_link.txt").symlink_to(outside)

    client = _client()
    root = str(workspace)

    assert client.get("/admin/api/code/files/read", params={"root": root, "path": "../secret.txt"}).status_code == 400
    assert client.get("/admin/api/code/files/read", params={"root": root, "path": "/etc/passwd"}).status_code == 400
    assert client.get("/admin/api/code/files/read", params={"root": root, "path": "escape_link.txt"}).status_code == 400
    assert client.post("/admin/api/code/files/delete", json={"root": root, "path": ""}).status_code == 422
    assert client.post("/admin/api/code/files/delete", json={"root": root, "path": "."}).status_code == 400
