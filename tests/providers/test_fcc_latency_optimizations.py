import asyncio
import json
import os
import time

import httpx2
import pytest

from free_claude_code.application.context_runtime import RequestContextRuntime
from free_claude_code.application.execution import ProviderExecutor
from free_claude_code.application.routing import ModelRouter
from free_claude_code.config.settings import Settings
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    build_native_responses_request,
)
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.openai_responses import (
    OpenAIResponsesTransport,
    local_skills,
    local_video,
)
from openai import AsyncOpenAI


def _write_skill(root, name, description="Initial", body="Body"):
    folder = root / ".agents/skills" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n{body}\n",
        encoding="utf-8",
    )
    return path


def test_local_skills_catalog_caches_and_invalidates_on_change(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    path = _write_skill(tmp_path, "alpha-skill", "First version")

    cat1 = local_skills.catalog(tmp_path)
    assert cat1["alpha-skill"][1]["description"] == "First version"

    # Update content and bump mtime_ns deterministically.
    st = path.stat()
    path.write_text(
        "---\nname: alpha-skill\ndescription: Updated version\n---\nNew body\n",
        encoding="utf-8",
    )
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    cat2 = local_skills.catalog(tmp_path)
    assert cat2["alpha-skill"][1]["description"] == "Updated version"

    # Add a new skill directory and verify root mtime invalidates dir cache.
    root = tmp_path / ".agents/skills"
    root_st = root.stat()
    _write_skill(tmp_path, "beta-skill", "Second skill")
    os.utime(root, ns=(root_st.st_atime_ns, root_st.st_mtime_ns + 1_000_000))
    cat3 = local_skills.catalog(tmp_path)
    assert {"alpha-skill", "beta-skill"}.issubset(cat3)


def test_build_native_responses_request_excludes_none_and_copies_on_id_strip():
    original_item = {
        "type": "custom_tool_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "exec",
        "input": "ls",
    }
    req = OpenAIResponsesRequest(
        model="gpt-6.3-astra",
        input=[original_item],
        instructions=None,
        prompt_cache_key="cache-1",
    )
    body = build_native_responses_request(
        req,
        model="gpt-6.3-astra",
        reasoning=DEFAULT_REASONING_POLICY,
    )
    assert "instructions" not in body
    assert body["prompt_cache_key"] == "cache-1"
    assert "id" not in body["input"][0]
    assert original_item["id"] == "fc_1"


@pytest.mark.asyncio
async def test_stream_responses_skips_token_estimation_for_openai():
    called = False

    def fail_counter(_req):
        nonlocal called
        called = True
        raise AssertionError("estimate_responses_input_tokens must be skipped for openai")

    class FakeProvider:
        def stream_responses(self, request, *, input_tokens, **_kw):
            assert input_tokens == 0
            assert request.model == "gpt-6.3-astra"

            async def gen():
                yield "data: [DONE]\n\n"

            return gen()

    async def resolver(provider_id):
        assert provider_id == "openai"
        return FakeProvider()

    executor = ProviderExecutor(
        resolver,
        progress_timeout_seconds=30.0,
        responses_token_counter=fail_counter,
    )
    routed = ModelRouter(Settings()).resolve_responses_request(
        OpenAIResponsesRequest(model="openai/gpt-6.3-astra", input="hi")
    )
    chunks = [
        chunk
        async for chunk in executor.stream_responses(
            routed,
            raw_log_payload=lambda: {},
            request_id="req-skip-est",
        )
    ]
    assert chunks == ["data: [DONE]\n\n"]
    assert not called


@pytest.mark.asyncio
async def test_context_runtime_skips_estimation_when_codex_managed(monkeypatch):
    def fail_estimate(_values):
        raise AssertionError("_estimate_messages must not run when codex_managed is True")

    async def resolver(_):
        raise AssertionError("resolver should not be called")

    runtime = RequestContextRuntime(
        Settings(context_management_enabled=True),
        resolver,
        request_id="req-codex-managed",
        request_headers={"session-id": "sess-1"},
        model_info_lookup=lambda *_: None,
    )
    monkeypatch.setattr(runtime, "_estimate_messages", fail_estimate)
    body = {"model": "gpt-6.3-astra", "input": "hello", "prompt_cache_key": "sess-1"}
    assert await runtime.prepare("responses", body, "OpenAI") == body


@pytest.mark.asyncio
async def test_native_responses_streams_text_deltas_before_completed(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "demo-skill", "Demo")
    release_completed = asyncio.Event()
    seen_before_completed = []

    def sse(event):
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()

    class PausedStream(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield sse({"type": "response.created", "sequence_number": 0, "response": {"id": "resp_1", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}})
            yield sse({"type": "response.output_text.delta", "sequence_number": 1, "output_index": 0, "item_id": "msg_1", "content_index": 0, "delta": "hello"})
            await asyncio.sleep(0.8)
            yield sse({"type": "response.output_text.delta", "sequence_number": 2, "output_index": 0, "item_id": "msg_1", "content_index": 0, "delta": " world"})
            await release_completed.wait()
            yield sse({"type": "response.completed", "sequence_number": 3, "response": {"id": "resp_1", "model": "gpt-6.3-astra", "status": "completed", "output": []}})

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda _req: httpx2.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=PausedStream(),
                )
            )
        ),
    )
    transport = OpenAIResponsesTransport(
        client=client,
        admission=ProviderAdmissionController(provider_name="TEST"),
        provider_name="TEST",
        read_timeout_s=5.0,
        log_raw_sse_events=False,
    )
    try:
        stream = transport.stream_responses(
            OpenAIResponsesRequest(model="gpt-6.3-astra", input="say hello"),
            input_tokens=0,
            request_id="req-live",
            response_model="openai/gpt-6.3-astra",
            reasoning=DEFAULT_REASONING_POLICY,
            local_video=True,
            skill_workspace=str(tmp_path),
        )
        first = await asyncio.wait_for(anext(stream), timeout=2.0)
        second = await asyncio.wait_for(anext(stream), timeout=2.0)
        seen_before_completed.extend([first, second])
        assert "response.output_text.delta" in second and "hello" in second
        release_completed.set()
        rest = [chunk async for chunk in stream]
        assert any("response.completed" in chunk for chunk in rest)
    finally:
        local_video.unbind_request_session("req-live")
        await client.close()


def test_local_skills_and_video_preserve_parallel_tool_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "demo-skill", "Demo")
    body = {"model": "gpt-6.3-astra", "input": "watch video demo.mp4", "parallel_tool_calls": True}
    vid_body, _defs, _text = local_video.setup(body)
    assert vid_body["parallel_tool_calls"] is True
    sk_body, _sdefs = local_skills.setup(vid_body, tmp_path)
    assert sk_body["parallel_tool_calls"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("skill_first", [True, False])
async def test_mixed_local_skill_and_client_tool_calls_succeed_and_restore(
    tmp_path, monkeypatch, skill_first
):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "mix-skill", "Mixed", body="MIXED_SKILL_BODY")

    def sse(event):
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    skill_item = {
        "type": "function_call",
        "id": "fc_sk",
        "call_id": "call_sk",
        "name": "Skill",
        "arguments": json.dumps({"skill": "mix-skill"}),
        "status": "completed",
    }
    client_item = {
        "type": "function_call",
        "id": "fc_cl",
        "call_id": "call_cl",
        "name": "exec_command",
        "arguments": json.dumps({"cmd": "pwd"}),
        "status": "completed",
    }
    ordered = [skill_item, client_item] if skill_first else [client_item, skill_item]
    seen_bodies = []

    def handler(req):
        body = json.loads(req.content)
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            assert body.get("parallel_tool_calls") is True
            events = [
                {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_mix", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
            ]
            seq = 1
            for idx, item in enumerate(ordered):
                events.append({"type": "response.output_item.added", "sequence_number": seq, "output_index": idx, "item": {**item, "arguments": "", "status": "in_progress"}})
                seq += 1
                events.append({"type": "response.function_call_arguments.delta", "sequence_number": seq, "output_index": idx, "item_id": item["id"], "delta": item["arguments"]})
                seq += 1
                events.append({"type": "response.output_item.done", "sequence_number": seq, "output_index": idx, "item": item})
                seq += 1
            events.append({"type": "response.completed", "sequence_number": seq, "response": {"id": "resp_mix", "model": "gpt-6.3-astra", "status": "completed", "output": ordered}})
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text="".join(sse(e) for e in events))
        # Second request should have restored the hidden Skill call and output before client_item.
        inp_text = json.dumps(body["input"])
        assert "MIXED_SKILL_BODY" in inp_text
        assert "call_sk" in inp_text and "call_cl" in inp_text
        events = [
            {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_2", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
            {"type": "response.output_text.delta", "sequence_number": 1, "output_index": 0, "item_id": "m2", "content_index": 0, "delta": "all done"},
            {"type": "response.completed", "sequence_number": 2, "response": {"id": "resp_2", "model": "gpt-6.3-astra", "status": "completed", "output": []}},
        ]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text="".join(sse(e) for e in events))

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    transport = OpenAIResponsesTransport(
        client=client,
        admission=ProviderAdmissionController(provider_name="TEST"),
        provider_name="TEST",
        read_timeout_s=5.0,
        log_raw_sse_events=False,
    )
    events_log = []

    async def sink(*args, **kw):
        events_log.append((args, kw))

    sid = f"mix-session-{skill_first}"
    try:
        local_video.bind_request_session("req-mix-1", sid, sink, run_id="run1", workspace=str(tmp_path))
        s1 = transport.stream_responses(
            OpenAIResponsesRequest(model="gpt-6.3-astra", input=[{"role": "user", "content": "run"}], parallel_tool_calls=True),
            input_tokens=0,
            request_id="req-mix-1",
            response_model="openai/gpt-6.3-astra",
            reasoning=DEFAULT_REASONING_POLICY,
            local_video=True,
            skill_workspace=str(tmp_path),
        )
        out1 = "".join([c async for c in s1])
        assert "exec_command" in out1 and "call_cl" in out1
        assert "call_sk" not in out1 and '"name": "Skill"' not in out1
        assert len(seen_bodies) == 1
        # Verify shifted output_index == 0 on client tool events even when Skill was index 0.
        cl_events = [
            json.loads(line[6:])
            for line in out1.splitlines()
            if line.startswith("data: ") and '"fc_cl"' in line
        ]
        indexed_cl = [ev for ev in cl_events if "output_index" in ev]
        assert len(indexed_cl) == 3 and all(ev["output_index"] == 0 for ev in indexed_cl)

        local_video.bind_request_session("req-mix-2", sid, sink, run_id="run1", workspace=str(tmp_path))
        s2 = transport.stream_responses(
            OpenAIResponsesRequest(
                model="gpt-6.3-astra",
                input=[
                    {"role": "user", "content": "run"},
                    client_item,
                    {"type": "function_call_output", "call_id": "call_cl", "output": "/tmp"},
                ],
                parallel_tool_calls=True,
            ),
            input_tokens=0,
            request_id="req-mix-2",
            response_model="openai/gpt-6.3-astra",
            reasoning=DEFAULT_REASONING_POLICY,
            local_video=True,
            skill_workspace=str(tmp_path),
        )
        out2 = "".join([c async for c in s2])
        assert "all done" in out2
        assert len(seen_bodies) == 2
    finally:
        local_video.unbind_request_session("req-mix-1")
        local_video.unbind_request_session("req-mix-2")
        await client.close()


def test_codex_model_catalog_enables_code_mode_and_unified_exec_for_astra_63():
    from free_claude_code.cli.launchers.catalog_http import catalog_models_from_response
    from free_claude_code.harnesses.codex_model_catalog import build_codex_model_catalog

    candidates = catalog_models_from_response(
        {"data": [{"id": "openai/gpt-6.3-astra", "provider_model_ref": "openai/gpt-6.3-astra", "display_name": "openai/gpt-6.3-astra"}]}
    )
    astra = build_codex_model_catalog(candidates)["models"][0]
    assert astra["shell_type"] == "unified_exec"
    assert astra["tool_mode"] == "code_mode_only"
    assert astra["multi_agent_version"] == "v2"
    assert astra["multi_agent_reasoning_effort"] == "xhigh"
    assert "multi_agent_v2_in_code_mode" in astra["experimental_supported_tools"]
    assert "literature_search_query" not in astra["experimental_supported_tools"]


def test_openai_codex_provider_uses_http2_and_extended_keepalive():
    from free_claude_code.providers.openai_codex.provider import (
        _CODEX_POOL_LIMITS,
        _HTTP2_AVAILABLE,
    )

    assert _HTTP2_AVAILABLE is True
    assert _CODEX_POOL_LIMITS.keepalive_expiry == 60.0


@pytest.mark.asyncio
async def test_live_continuation_keeps_response_id_output_indices_and_no_duplicates(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "cont-skill", "Cont", body="CONT_BODY")

    def sse(event):
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    rs0 = {"type": "reasoning", "id": "rs_0", "summary": []}
    sk0 = {
        "type": "function_call",
        "id": "fc_sk0",
        "call_id": "call_sk0",
        "name": "Skill",
        "arguments": json.dumps({"skill": "cont-skill"}),
        "status": "completed",
    }
    rs1 = {"type": "reasoning", "id": "rs_1", "summary": []}
    msg1 = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Final answer"}],
    }
    round_num = 0

    def handler(_req):
        nonlocal round_num
        round_num += 1
        if round_num == 1:
            events = [
                {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_r0", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
                {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": rs0},
                {"type": "response.output_item.done", "sequence_number": 2, "output_index": 0, "item": rs0},
                {"type": "response.output_item.added", "sequence_number": 3, "output_index": 1, "item": {**sk0, "arguments": "", "status": "in_progress"}},
                {"type": "response.function_call_arguments.delta", "sequence_number": 4, "output_index": 1, "item_id": "fc_sk0", "delta": sk0["arguments"]},
                {"type": "response.output_item.done", "sequence_number": 5, "output_index": 1, "item": sk0},
                {"type": "response.completed", "sequence_number": 6, "response": {"id": "resp_r0", "model": "gpt-6.3-astra", "status": "completed", "output": [rs0, sk0]}},
            ]
        else:
            events = [
                {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_r1", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
                {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": rs1},
                {"type": "response.output_item.done", "sequence_number": 2, "output_index": 0, "item": rs1},
                {"type": "response.output_item.added", "sequence_number": 3, "output_index": 1, "item": {**msg1, "status": "in_progress", "content": []}},
                {"type": "response.output_text.delta", "sequence_number": 4, "output_index": 1, "item_id": "msg_1", "content_index": 0, "delta": "Final answer"},
                {"type": "response.output_item.done", "sequence_number": 5, "output_index": 1, "item": msg1},
                {"type": "response.completed", "sequence_number": 6, "response": {"id": "resp_r1", "model": "gpt-6.3-astra", "status": "completed", "output": [rs1, msg1]}},
            ]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text="".join(sse(e) for e in events))

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    transport = OpenAIResponsesTransport(
        client=client,
        admission=ProviderAdmissionController(provider_name="TEST"),
        provider_name="TEST",
        read_timeout_s=5.0,
        log_raw_sse_events=False,
    )
    try:
        stream = transport.stream_responses(
            OpenAIResponsesRequest(model="gpt-6.3-astra", input="test continuation"),
            input_tokens=0,
            request_id="req-cont",
            response_model="openai/gpt-6.3-astra",
            reasoning=DEFAULT_REASONING_POLICY,
            local_video=True,
            skill_workspace=str(tmp_path),
        )
        raw_out = "".join([c async for c in stream])
        parsed = [
            json.loads(line[6:])
            for line in raw_out.splitlines()
            if line.startswith("data: ")
        ]
        created = [e for e in parsed if e["type"] == "response.created"]
        assert len(created) == 1 and created[0]["response"]["id"] == "resp_r0"
        done_indices = [(e["item"]["id"], e["output_index"]) for e in parsed if e["type"] == "response.output_item.done"]
        assert done_indices == [("rs_0", 0), ("rs_1", 1), ("msg_1", 2)]
        seqs = [e["sequence_number"] for e in parsed if "sequence_number" in e]
        assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))
        completed = [e for e in parsed if e["type"] == "response.completed"]
        assert len(completed) == 1
        assert completed[0]["response"]["id"] == "resp_r0"
        assert [i["id"] for i in completed[0]["response"]["output"]] == ["rs_0", "rs_1", "msg_1"]
    finally:
        local_video.unbind_request_session("req-cont")
        await client.close()


@pytest.mark.asyncio
async def test_unbound_session_forces_sequential_and_rejects_mixed_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "seq-skill", "Seq")

    def sse(event):
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    seen_parallel = []
    skill_item = {"type": "function_call", "id": "fc_sk", "call_id": "call_sk", "name": "Skill", "arguments": '{"skill":"seq-skill"}', "status": "completed"}
    client_item = {"type": "function_call", "id": "fc_cl", "call_id": "call_cl", "name": "exec_command", "arguments": "{}", "status": "completed"}

    def handler(req):
        body = json.loads(req.content)
        seen_parallel.append(body.get("parallel_tool_calls"))
        events = [
            {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_u", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
            {"type": "response.output_item.done", "sequence_number": 1, "output_index": 0, "item": skill_item},
            {"type": "response.output_item.done", "sequence_number": 2, "output_index": 1, "item": client_item},
            {"type": "response.completed", "sequence_number": 3, "response": {"id": "resp_u", "model": "gpt-6.3-astra", "status": "completed", "output": [skill_item, client_item]}},
        ]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text="".join(sse(e) for e in events))

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    transport = OpenAIResponsesTransport(
        client=client,
        admission=ProviderAdmissionController(provider_name="TEST"),
        provider_name="TEST",
        read_timeout_s=5.0,
        log_raw_sse_events=False,
    )
    from free_claude_code.application.errors import InvalidRequestError

    try:
        stream = transport.stream_responses(
            OpenAIResponsesRequest(model="gpt-6.3-astra", input="hi", parallel_tool_calls=True),
            input_tokens=0,
            request_id="req-unbound-mix",
            response_model="openai/gpt-6.3-astra",
            reasoning=DEFAULT_REASONING_POLICY,
            local_video=True,
            skill_workspace=str(tmp_path),
        )
        with pytest.raises(InvalidRequestError, match="mixed with client tools"):
            _ = [c async for c in stream]
        assert seen_parallel == [False]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_live_streaming_preserves_order_of_web_search_and_annotation_events(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "ws-skill", "WS")

    def sse(event):
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    ws_item = {"type": "web_search_call", "id": "ws_1", "status": "completed"}
    msg_item = {"type": "message", "id": "m_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "found"}]}
    events = [
        {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_ws", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": {**ws_item, "status": "in_progress"}},
        {"type": "response.web_search_call.in_progress", "sequence_number": 2, "output_index": 0, "item_id": "ws_1"},
        {"type": "response.web_search_call.searching", "sequence_number": 3, "output_index": 0, "item_id": "ws_1"},
        {"type": "response.web_search_call.completed", "sequence_number": 4, "output_index": 0, "item_id": "ws_1"},
        {"type": "response.output_item.done", "sequence_number": 5, "output_index": 0, "item": ws_item},
        {"type": "response.output_item.added", "sequence_number": 6, "output_index": 1, "item": {**msg_item, "status": "in_progress", "content": []}},
        {"type": "response.output_text.delta", "sequence_number": 7, "output_index": 1, "item_id": "m_1", "content_index": 0, "delta": "found"},
        {"type": "response.output_text.annotation.added", "sequence_number": 8, "output_index": 1, "item_id": "m_1", "content_index": 0, "annotation_index": 0, "annotation": {"type": "url_citation", "url": "https://example.test"}},
        {"type": "response.output_item.done", "sequence_number": 9, "output_index": 1, "item": msg_item},
        {"type": "response.completed", "sequence_number": 10, "response": {"id": "resp_ws", "model": "gpt-6.3-astra", "status": "completed", "output": [ws_item, msg_item]}},
    ]
    client = AsyncOpenAI(
        api_key="test",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda _req: httpx2.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text="".join(sse(e) for e in events),
                )
            )
        ),
    )
    transport = OpenAIResponsesTransport(
        client=client,
        admission=ProviderAdmissionController(provider_name="TEST"),
        provider_name="TEST",
        read_timeout_s=5.0,
        log_raw_sse_events=False,
    )
    try:
        stream = transport.stream_responses(
            OpenAIResponsesRequest(model="gpt-6.3-astra", input="search"),
            input_tokens=0,
            request_id="req-ws",
            response_model="openai/gpt-6.3-astra",
            reasoning=DEFAULT_REASONING_POLICY,
            local_video=True,
            skill_workspace=str(tmp_path),
        )
        raw_out = "".join([c async for c in stream])
        seqs = [
            json.loads(line[6:])["sequence_number"]
            for line in raw_out.splitlines()
            if line.startswith("data: ")
        ]
        assert seqs == list(range(11))
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_live_continuation_through_public_response_stream_preserves_single_revision(
    tmp_path, monkeypatch
):
    from free_claude_code.api.stream_delivery import DeliveryObservedStream, PublicResponseStream
    from free_claude_code.core.stream_delivery import StreamDeliveryState

    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "pub-skill", "Pub", body="PUB_BODY")

    def sse(event):
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    rs0 = {"type": "reasoning", "id": "rs_0", "summary": []}
    sk0 = {"type": "function_call", "id": "fc_sk0", "call_id": "call_sk0", "name": "Skill", "arguments": '{"skill":"pub-skill"}', "status": "completed"}
    msg1 = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Done"}]}
    round_num = 0

    def handler(_req):
        nonlocal round_num
        round_num += 1
        if round_num == 1:
            events = [
                {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_pub", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
                {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": rs0},
                {"type": "response.output_item.done", "sequence_number": 2, "output_index": 0, "item": rs0},
                {"type": "response.output_item.added", "sequence_number": 3, "output_index": 1, "item": {**sk0, "arguments": "", "status": "in_progress"}},
                {"type": "response.output_item.done", "sequence_number": 4, "output_index": 1, "item": sk0},
                {"type": "response.completed", "sequence_number": 5, "response": {"id": "resp_pub", "model": "gpt-6.3-astra", "status": "completed", "output": [rs0, sk0]}},
            ]
        else:
            events = [
                {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_pub_2", "model": "gpt-6.3-astra", "status": "in_progress", "output": []}},
                {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": {**msg1, "status": "in_progress", "content": []}},
                {"type": "response.output_text.delta", "sequence_number": 2, "output_index": 0, "item_id": "msg_1", "content_index": 0, "delta": "Done"},
                {"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": msg1},
                {"type": "response.completed", "sequence_number": 4, "response": {"id": "resp_pub_2", "model": "gpt-6.3-astra", "status": "completed", "output": [msg1]}},
            ]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text="".join(sse(e) for e in events))

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    transport = OpenAIResponsesTransport(
        client=client,
        admission=ProviderAdmissionController(provider_name="TEST"),
        provider_name="TEST",
        read_timeout_s=5.0,
        log_raw_sse_events=False,
    )
    try:
        state = StreamDeliveryState()
        observed = DeliveryObservedStream(
            transport.stream_responses(
                OpenAIResponsesRequest(model="gpt-6.3-astra", input="go"),
                input_tokens=0,
                request_id="req-pub",
                response_model="openai/gpt-6.3-astra",
                reasoning=DEFAULT_REASONING_POLICY,
                local_video=True,
                skill_workspace=str(tmp_path),
            ),
            state,
        )
        first = await anext(observed)
        async def replay():
            yield first
            async for chunk in observed:
                yield chunk
        public = PublicResponseStream(
            replay(),
            state,
            wire_api="responses",
            first_chunk=first,
            terminal_frame=None,
            terminal_failure_observer=None,
        )
        raw_out = "".join([c async for c in public])
        assert state.attempt_revision == 1
        assert "Done" in raw_out and "call_sk0" not in raw_out
        parsed = [json.loads(line[6:]) for line in raw_out.splitlines() if line.startswith("data: ")]
        assert len([e for e in parsed if e["type"] == "response.created"]) == 1
        assert len([e for e in parsed if e["type"] == "response.completed"]) == 1
    finally:
        await client.close()


def test_local_skills_cache_returns_isolated_meta_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda _ws: [(tmp_path / ".agents/skills", "", None)])
    _write_skill(tmp_path, "iso-skill", "Original")
    cat1 = local_skills.catalog(tmp_path)
    cat1["iso-skill"][1]["description"] = "POISONED"
    cat2 = local_skills.catalog(tmp_path)
    assert cat2["iso-skill"][1]["description"] == "Original"


def test_codex_model_catalog_respects_disable_code_mode_env(monkeypatch):
    from free_claude_code.cli.launchers.catalog_http import catalog_models_from_response
    from free_claude_code.harnesses.codex_model_catalog import build_codex_model_catalog

    monkeypatch.setenv("FCC_CODEX_DISABLE_CODE_MODE", "1")
    candidates = catalog_models_from_response(
        {"data": [{"id": "openai/gpt-6.3-astra", "provider_model_ref": "openai/gpt-6.3-astra", "display_name": "openai/gpt-6.3-astra"}]}
    )
    astra = build_codex_model_catalog(candidates)["models"][0]
    assert astra["shell_type"] == "shell_command"
    assert "tool_mode" not in astra
    assert "multi_agent_v2_in_code_mode" not in astra["experimental_supported_tools"]
