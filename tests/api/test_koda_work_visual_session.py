"""The same Work ingress and mobile history used by Koda; no paid inference."""
import asyncio
import json
import uuid
from contextlib import closing, ExitStack
from unittest.mock import AsyncMock

import pytest

from free_claude_code import graphics
from free_claude_code.api import routes
from free_claude_code.providers.openai_responses import local_video
from tests.api.test_code_sessions_routes import code_api

@pytest.mark.asyncio
async def test_work_final_is_private_until_valid_and_scoped_to_original_run(code_api, monkeypatch):
    client, code, harness, directory, _ = code_api
    monkeypatch.setattr(code, "_generate_ai_title", AsyncMock())
    monkeypatch.setenv("KODA_GRAPHICS_DB", str(directory / "visual.db"))
    monkeypatch.setattr(local_video, "local_key", lambda: "media-test")
    session = await code.create_session(str(uuid.uuid4()), str(directory), "codex")
    run = await code.send(session.id, str(uuid.uuid4()), session.revision,
                          "Create a UI", expected_epoch=code.epoch)
    await asyncio.wait_for(harness.started.wait(), 3)
    conn = harness.connections[0]
    conn.work_visual_key = "test-owned-capability"
    path = f"/s/{session.id}/v1/responses"
    body = {"model": "test", "input": "Create a UI", "stream": True}
    captured = []
    async def observe(services, data, *, request_headers, request_id):
        assert "x-fcc-work-visual" not in request_headers
        captured.append(local_video.request_visual_sink(request_id))
        local_video.unbind_request_session(request_id)
        return {"stub": True}
    monkeypatch.setattr(routes, "_create_responses_response", observe)
    # Media privilege, wrong session, or generic URL is not visual privilege.
    headers = {"X-FCC-Local-Video": "media-test", "X-FCC-Work-Visual": conn.work_visual_key}
    for url, hdr in [
        (path, {}), (path, {"X-FCC-Local-Video": "media-test"}),
        (path, {**headers, "X-FCC-Local-Video": "wrong"}),
        (path, {**headers, "X-FCC-Work-Visual": "different"}),
        (f"/s/{uuid.uuid4()}/v1/responses", headers),
        ("/v1/responses", headers),
    ]:
        response = await client.post(url, json=body, headers=hdr)
        assert response.status_code == 200
        assert captured[-1] is None
    assert (await client.post(path, json=body, headers=headers)).status_code == 200
    deliver = captured[-1]
    assert callable(deliver)
    args = json.dumps({"parts": [{"text":"Status: "},
                                 {"id":"v1", "markup":'<badge color="success">OK</badge>'},
                                 {"id":"v2", "miniapp":"<main>Olá</main>"}]})
    await deliver("fc_demo", args[:-4], status="streaming")
    await deliver("cancelled", args, status="aborted")
    with pytest.raises(ValueError):
        await deliver("invalid", '{"parts":[{"id":"v1","unknown":1}]}', status="completed")
    assert [i.kind for i in (await code.get_detail(session.id)).items] == ["user"]
    await deliver("fc_demo", args, status="completed")
    await deliver("fc_demo", args, status="completed")
    with pytest.raises(ValueError):
        await deliver("fc_demo", args+" ", status="completed")
    detail = await code.get_detail(session.id)
    items = detail.items
    assert [it.kind for it in items] == ["user","tool_call","tool_result","tool_call","tool_result","text"]
    assert [it.title for it in items if it.kind=="tool_call"] == ["register_ui","register_graphics"]
    answer = items[-1]
    assert answer.complete and answer.text.count("Status: ") == 1
    assert '<koda-span' in answer.text and '<main>Olá</main>' in answer.text
    assert all(it.run_id == run.id for it in items)
    assert set(graphics.closed_visual_ids(answer.text)) == {
        ("ui",json.loads(items[1].text)["ids"][i]) for i in (0,1)
    }
    with closing(graphics._db()) as db:
        assert set(db.execute("SELECT scope,run_id FROM graphics_owners")) == {("fcc:"+session.id, run.id)}
    # A closed run cannot receive late provider events.
    await conn.finish("turn-1")
    await code.wait_idle(session.id)
    with pytest.raises(ValueError):
        await deliver("late", args, status="completed")
    harness.started.clear()
    # Plain regeneration intentionally reuses run.id. Reject stale connection too.
    current = await code.get_detail(session.id)
    restarted = await code.regenerate(session.id, answer.id, current.session.revision)
    assert restarted.id == run.id
    await asyncio.wait_for(harness.started.wait(), 3)
    conn2 = harness.connections[-1]
    assert conn2 is not conn
    conn2.work_visual_key = "new-test-key"
    with pytest.raises(ValueError):
        await deliver("stale-after-rewind", args, status="completed")
    assert [i.kind for i in (await code.get_detail(session.id)).items] == ["user"]
    await code.stop(session.id, run.id)
    assert not code.allows_proxy_visual(session.id, conn2.work_visual_key)
    await conn2.finish("turn-2", "interrupted")

def test_work_header_only_for_owned_loopback_launcher(tmp_path, monkeypatch):
    from pathlib import Path
    from free_claude_code.harnesses.codex import prepare_codex_launch
    from free_claude_code.harnesses.resources import LaunchResources
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    (tmp_path / ".fcc").mkdir()
    (tmp_path / ".fcc/local-video-client-key").write_text("test-media-only")
    with ExitStack() as stack:
        for url, key, enabled in [
            ("http://127.0.0.1:8082/s/session", "work-secret", True),
            ("http://127.0.0.1:8082", None, False),
            ("https://remote.example/s/session", "work-secret", False),
        ]:
            launch = prepare_codex_launch(binary_path="codex", proxy_root_url=url, model="test",
                models=(), base_env={"FCC_WORK_VISUAL_KEY":"never-inherit"}, args=[],
                files=LaunchResources(stack), work_visual_key=key)
            assert ("FCC_WORK_VISUAL_KEY" in launch.env) is enabled
            assert ("X-FCC-Work-Visual" in str(launch.command)) is enabled
            assert "work-secret" not in str(launch.command)
            if enabled:
                assert launch.env["FCC_WORK_VISUAL_KEY"] == key
