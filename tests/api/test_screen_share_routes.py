from __future__ import annotations

import base64
import json
from pathlib import Path

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from free_claude_code.api import screen_share
from free_claude_code.api.app import create_app
from free_claude_code.api.screen_share import (
    MAX_FRAME_BYTES,
    ScreenShareSnapshot,
    ScreenShareStore,
    build_caption,
)

EXPECTED_STATE_KEYS = {
    "active",
    "harness",
    "session_id",
    "revision",
    "last_injected_revision",
    "frame_count",
    "timestamps",
    "width",
    "height",
    "updated_at_ms",
    "last_heartbeat_ms",
}


def _build_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    client_addr: tuple[str, int] = ("127.0.0.1", 12345),
    base_url: str = "http://127.0.0.1:8082",
) -> tuple[TestClient, ScreenShareStore]:
    store = ScreenShareStore(cache_dir=tmp_path)
    monkeypatch.setattr(screen_share, "SCREEN_SHARE_STORE", store)
    app = FastAPI()
    app.include_router(screen_share.router)
    return TestClient(app, base_url=base_url, client=client_addr), store


@pytest.mark.asyncio
async def test_start_frame_claim_and_change_gating(tmp_path: Path) -> None:
    store = ScreenShareStore(cache_dir=tmp_path)
    store.start("claude", "sess-1")
    jpeg = b"\xff\xd8\xff\xe0test-jpeg\xff\xd9"
    res = store.update_frame(
        harness="claude",
        session_id="sess-1",
        revision=1,
        frame_count=2,
        timestamps="#1 -2.0s, #2 AGORA",
        width=940,
        height=1200,
        jpeg_bytes=jpeg,
    )
    assert res == {"ok": True, "revision": 1, "last_injected_revision": 0}
    assert (tmp_path / "latest.jpg").read_bytes() == jpeg

    state_data = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert set(state_data.keys()) == EXPECTED_STATE_KEYS
    assert state_data["active"] is True
    assert state_data["revision"] == 1
    assert state_data["last_injected_revision"] == 0

    snap = await store.claim_for_injection(harness="claude", session_id="sess-1")
    assert isinstance(snap, ScreenShareSnapshot)
    assert snap.revision == 1
    assert snap.last_injected_revision == 1
    assert snap.frame_count == 2
    assert snap.timestamps == "#1 -2.0s, #2 AGORA"
    assert snap.width == 940
    assert snap.height == 1200
    assert snap.storyboard_b64 == base64.b64encode(jpeg).decode("ascii")

    state_after_claim = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state_after_claim["last_injected_revision"] == 1

    # Second claim without a new revision returns None ("só injete quando algo mudar")
    assert await store.claim_for_injection(harness="claude", session_id="sess-1") is None

    expected_caption = (
        "[Compartilhamento de tela ao vivo — atualização automática (rev 1)]\n"
        "Esta imagem única contém 2 capturas cronológicas recentes da tela real do celular "
        "do usuário (#1 -2.0s, #2 AGORA), da esquerda para a direita / cima para baixo. "
        'O último quadro marcado como "AGORA" é o estado atual da tela. '
        "Use isso como feedback visual em tempo real para o seu trabalho atual."
    )
    assert build_caption(snap) == expected_caption


@pytest.mark.asyncio
async def test_claim_matching_rules_for_session_and_harness(tmp_path: Path) -> None:
    store = ScreenShareStore(cache_dir=tmp_path)
    store.start("claude", "sess-1")
    store.update_frame(
        harness="claude",
        session_id="sess-1",
        revision=1,
        frame_count=1,
        timestamps="#1 AGORA",
        width=720,
        height=1280,
        jpeg_bytes=b"\xff\xd8ok\xff\xd9",
    )

    # Mismatched harness or session must not match or consume the revision
    assert await store.claim_for_injection(harness="codex", session_id="sess-1") is None
    assert await store.claim_for_injection(harness="claude", session_id="sess-2") is None
    assert await store.claim_for_injection(harness="claude", session_id=None) is None

    snap = await store.claim_for_injection(harness="claude", session_id="sess-1")
    assert snap is not None and snap.revision == 1

    # Empty/None stored session_id matches any session for the matching harness
    store.start("codex", None)
    store.update_frame(
        harness="codex",
        session_id=None,
        revision=2,
        frame_count=1,
        timestamps="#1 AGORA",
        width=720,
        height=1280,
        jpeg_bytes=b"\xff\xd8ok2\xff\xd9",
    )
    snap2 = await store.claim_for_injection(harness="codex", session_id="any-sess")
    assert snap2 is not None and snap2.revision == 2


@pytest.mark.asyncio
async def test_stale_heartbeat_expires_injection(tmp_path: Path) -> None:
    clock = [1_000_000]
    store = ScreenShareStore(
        cache_dir=tmp_path,
        stale_timeout_ms=35_000,
        now_ms=lambda: clock[0],
    )
    store.start("codex", "sess-2")
    store.update_frame(
        harness="codex",
        session_id="sess-2",
        revision=1,
        frame_count=1,
        timestamps="#1 AGORA",
        width=720,
        height=1280,
        jpeg_bytes=b"\xff\xd8ok\xff\xd9",
    )
    clock[0] += 36_000
    assert await store.claim_for_injection(harness="codex", session_id="sess-2") is None
    assert store.status()["active"] is False
    assert not (tmp_path / "latest.jpg").exists()
    state_data = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state_data["active"] is False


@pytest.mark.asyncio
async def test_heartbeat_refreshes_ttl_and_stop_clears_cache(tmp_path: Path) -> None:
    clock = [2_000_000]
    store = ScreenShareStore(
        cache_dir=tmp_path,
        stale_timeout_ms=35_000,
        now_ms=lambda: clock[0],
    )
    store.start("claude", "sess-hb")
    store.update_frame(
        harness="claude",
        session_id="sess-hb",
        revision=1,
        frame_count=1,
        timestamps="#1 AGORA",
        width=720,
        height=1280,
        jpeg_bytes=b"\xff\xd8ok\xff\xd9",
    )
    clock[0] += 25_000
    hb = store.heartbeat("claude")
    assert hb["ok"] is True
    clock[0] += 25_000

    snap = await store.claim_for_injection(harness="claude", session_id="sess-hb")
    assert snap is not None and snap.revision == 1

    # Stopping another harness does not clear the active claude share
    wrong_stop = store.stop("codex")
    assert wrong_stop["ok"] is False
    assert store.status()["active"] is True

    stopped = store.stop("claude")
    assert stopped["ok"] is True
    assert store.status()["active"] is False
    assert not (tmp_path / "latest.jpg").exists()


def test_http_endpoints_lifecycle_and_loopback_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote_client, _ = _build_client(
        tmp_path,
        monkeypatch,
        client_addr=("203.0.113.10", 54321),
        base_url="http://example.com:8082",
    )
    unauth = remote_client.get("/admin/api/code/screen-share/status")
    assert unauth.status_code == 401

    client, _store = _build_client(tmp_path, monkeypatch)

    start_resp = client.post(
        "/admin/api/code/screen-share/start",
        json={"harness": "claude", "session_id": "sess-http"},
    )
    assert start_resp.status_code == 200
    assert start_resp.json()["active"] is True

    jpeg = b"\xff\xd8\xff\xe0http-jpeg\xff\xd9"
    frame_resp = client.post(
        "/admin/api/code/screen-share/frame",
        content=jpeg,
        headers={
            "Content-Type": "image/jpeg",
            "X-Screen-Share-Harness": "claude",
            "X-Screen-Share-Session-Id": "sess-http",
            "X-Screen-Share-Revision": "3",
            "X-Screen-Share-Frame-Count": "2",
            "X-Screen-Share-Timestamps": "#1 -1.5s, #2 AGORA",
            "X-Screen-Share-Width": "940",
            "X-Screen-Share-Height": "1200",
        },
    )
    assert frame_resp.status_code == 200
    assert frame_resp.json() == {"ok": True, "revision": 3, "last_injected_revision": 0}
    assert (tmp_path / "latest.jpg").read_bytes() == jpeg

    status_resp = client.get("/admin/api/code/screen-share/status")
    assert status_resp.status_code == 200
    status_json = status_resp.json()
    assert status_json["active"] is True
    assert status_json["harness"] == "claude"
    assert status_json["session_id"] == "sess-http"
    assert status_json["revision"] == 3
    assert status_json["frame_count"] == 2

    hb_resp = client.post("/admin/api/code/screen-share/heartbeat", json={"harness": "claude"})
    assert hb_resp.status_code == 200
    assert hb_resp.json()["ok"] is True

    hb_empty_resp = client.post("/admin/api/code/screen-share/heartbeat")
    assert hb_empty_resp.status_code == 200
    assert hb_empty_resp.json()["ok"] is True

    stop_resp = client.post("/admin/api/code/screen-share/stop", json={"harness": "claude"})
    assert stop_resp.status_code == 200
    assert stop_resp.json()["active"] is False
    assert not (tmp_path / "latest.jpg").exists()


def test_frame_rejects_non_jpeg_and_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _store = _build_client(tmp_path, monkeypatch)
    client.post(
        "/admin/api/code/screen-share/start",
        json={"harness": "claude", "session_id": "sess-err"},
    )

    headers = {
        "Content-Type": "image/jpeg",
        "X-Screen-Share-Harness": "claude",
        "X-Screen-Share-Session-Id": "sess-err",
        "X-Screen-Share-Revision": "1",
        "X-Screen-Share-Frame-Count": "1",
        "X-Screen-Share-Timestamps": "#1 AGORA",
        "X-Screen-Share-Width": "720",
        "X-Screen-Share-Height": "1280",
    }

    bad_magic = client.post(
        "/admin/api/code/screen-share/frame",
        content=b"\x89PNG\r\n\x1a\nnot-a-jpeg",
        headers=headers,
    )
    assert bad_magic.status_code == 400

    oversized = b"\xff\xd8" + (b"a" * MAX_FRAME_BYTES)
    assert len(oversized) > MAX_FRAME_BYTES
    too_large = client.post(
        "/admin/api/code/screen-share/frame",
        content=oversized,
        headers=headers,
    )
    assert too_large.status_code == 413


@pytest.mark.asyncio
async def test_start_expires_stale_draft_share_instead_of_preserving_pending(
    tmp_path: Path,
) -> None:
    clock = [3_000_000]
    store = ScreenShareStore(
        cache_dir=tmp_path,
        stale_timeout_ms=35_000,
        now_ms=lambda: clock[0],
    )
    store.start("claude", None)
    store.update_frame(
        harness="claude",
        session_id=None,
        revision=4,
        frame_count=2,
        timestamps="#1 -2.0s, #2 AGORA",
        width=720,
        height=1280,
        jpeg_bytes=b"\xff\xd8stale-frame\xff\xd9",
    )
    assert (tmp_path / "latest.jpg").exists()

    clock[0] += 36_000
    restarted = store.start("claude", "sess-1")
    assert restarted["active"] is True
    assert restarted["session_id"] == "sess-1"
    assert restarted["revision"] == 0
    assert restarted["frame_count"] == 0
    assert not (tmp_path / "latest.jpg").exists()
    assert await store.claim_for_injection(harness="claude", session_id="sess-1") is None


def test_create_app_mounts_screen_share_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ScreenShareStore(cache_dir=tmp_path)
    monkeypatch.setattr(screen_share, "SCREEN_SHARE_STORE", store)
    app = create_app(SimpleNamespace())  # type: ignore[arg-type]
    client = TestClient(app, base_url="http://127.0.0.1:8082", client=("127.0.0.1", 12345))
    resp = client.get("/admin/api/code/screen-share/status")
    assert resp.status_code == 200
    assert resp.json()["active"] is False
