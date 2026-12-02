from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Scope

from free_claude_code.api import routes, screen_share
from free_claude_code.api.dependencies import (
    get_services,
    require_anthropic_proxy_auth,
    require_proxy_auth,
)
from free_claude_code.api.request_ids import RequestCorrelationMiddleware
from free_claude_code.api.request_lifetime import ClientRequestLifetimeMiddleware
from free_claude_code.api.screen_share import (
    FCC_MAIN_AGENT_MARKER,
    ScreenShareSnapshot,
    ScreenShareStore,
    inject_claude_storyboard,
    inject_codex_storyboard,
    is_eligible_claude_request,
    is_eligible_codex_request,
    normalize_session_proxy_path,
)
from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_catalog import CatalogModel
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.runtime.claude_agent import _ClaudeSelection
from free_claude_code.runtime.codex_app_server import _CodexSelection


def _sample_snapshot(
    *,
    harness: str = "claude",
    session_id: str | None = "sess-1",
    revision: int = 2,
) -> ScreenShareSnapshot:
    jpeg = b"\xff\xd8\xff\xe0sample-storyboard\xff\xd9"
    return ScreenShareSnapshot(
        active=True,
        harness=harness,
        session_id=session_id,
        revision=revision,
        last_injected_revision=revision,
        frame_count=2,
        timestamps="#1 -2.0s, #2 AGORA",
        width=940,
        height=1200,
        storyboard_b64=base64.b64encode(jpeg).decode("ascii"),
        updated_at_ms=1000,
        last_heartbeat_ms=1000,
    )


def test_claude_injection_preserves_tool_result_order_and_shallow_copies() -> None:
    sample_snapshot = _sample_snapshot(harness="claude", session_id="sess-1")
    raw = {
        "model": "anthropic/claude-sonnet",
        "tools": [{"name": "Bash"}],
        "system": [{"type": "text", "text": f"base {FCC_MAIN_AGENT_MARKER}"}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
                ],
            }
        ],
    }
    assert is_eligible_claude_request(raw, {}, "sess-1") is True
    injected = inject_claude_storyboard(raw, sample_snapshot)
    blocks = injected["messages"][-1]["content"]
    assert blocks[0]["type"] == "tool_result"
    assert (
        blocks[-2]["type"] == "text"
        and "Compartilhamento de tela ao vivo" in blocks[-2]["text"]
    )
    assert (
        blocks[-1]["type"] == "image"
        and blocks[-1]["source"]["media_type"] == "image/jpeg"
        and blocks[-1]["source"]["data"] == sample_snapshot.storyboard_b64
    )
    assert len(raw["messages"][-1]["content"]) == 1  # original unmutated


def test_claude_injection_handles_string_content_and_trailing_assistant() -> None:
    sample_snapshot = _sample_snapshot(harness="claude", session_id="sess-1")

    raw_str = {
        "model": "anthropic/claude-sonnet",
        "tools": [{"name": "Bash"}],
        "system": FCC_MAIN_AGENT_MARKER,
        "messages": [{"role": "user", "content": "olá"}],
    }
    injected_str = inject_claude_storyboard(raw_str, sample_snapshot)
    assert raw_str["messages"][0]["content"] == "olá"
    blocks = injected_str["messages"][-1]["content"]
    assert blocks[0] == {"type": "text", "text": "olá"}
    assert blocks[1]["type"] == "text"
    assert blocks[2]["type"] == "image"

    raw_assistant = {
        "model": "anthropic/claude-sonnet",
        "tools": [{"name": "Bash"}],
        "system": FCC_MAIN_AGENT_MARKER,
        "messages": [
            {"role": "user", "content": "oi"},
            {"role": "assistant", "content": "certo"},
        ],
    }
    injected_asst = inject_claude_storyboard(raw_assistant, sample_snapshot)
    assert len(raw_assistant["messages"]) == 2
    assert len(injected_asst["messages"]) == 3
    assert injected_asst["messages"][-1]["role"] == "user"
    assert injected_asst["messages"][-1]["content"][-1]["type"] == "image"


def test_claude_excludes_subagent_helper_and_unscoped_cli() -> None:
    assert (
        is_eligible_claude_request(
            {"tools": [{"name": "Bash"}], "system": "subagent prompt"}, {}, "sess-1"
        )
        is False
    )
    assert (
        is_eligible_claude_request(
            {"tools": [], "system": "[fcc:main-agent]"}, {}, "sess-1"
        )
        is False
    )
    assert (
        is_eligible_claude_request(
            {"tools": [{"name": "Bash"}], "system": "[fcc:main-agent]"}, {}, None
        )
        is False
    )
    assert (
        is_eligible_claude_request(
            {"tools": [{"name": "Bash"}], "system": "[fcc:main-agent]"},
            {"X-FCC-No-Screen-Share": "1"},
            "sess-1",
        )
        is False
    )
    assert (
        is_eligible_claude_request(
            {"tools": [{"name": "Bash"}], "system": "[fcc:main-agent]", "messages": []},
            {},
            "sess-1",
        )
        is False
    )
    assert (
        is_eligible_claude_request(
            {"tools": [{"name": "Bash"}], "system": "[fcc:main-agent]"},
            {},
            "sess-1",
        )
        is True
    )


def test_codex_injection_appends_input_image_and_excludes_unscoped() -> None:
    sample_snapshot = _sample_snapshot(harness="codex", session_id="sess-1")
    req = OpenAIResponsesRequest(
        model="gpt-5",
        tools=[{"type": "function"}],
        input=[{"type": "message", "role": "user", "content": "oi"}],
    )
    assert is_eligible_codex_request(req, {}, "sess-1") is True
    assert is_eligible_codex_request(req, {}, None) is False
    assert (
        is_eligible_codex_request(req, {"X-FCC-No-Screen-Share": "1"}, "sess-1")
        is False
    )
    assert (
        is_eligible_codex_request(
            OpenAIResponsesRequest(
                model="gpt-5",
                tools=[],
                input=[{"type": "message", "role": "user", "content": "oi"}],
            ),
            {},
            "sess-1",
        )
        is False
    )

    updated = inject_codex_storyboard(req, sample_snapshot)
    tail = updated.input[-1]
    assert tail["role"] == "user" and tail["content"][1]["type"] == "input_image"
    assert tail["content"][0]["type"] == "input_text"
    assert "Compartilhamento de tela ao vivo" in tail["content"][0]["text"]
    assert tail["content"][1]["image_url"].startswith("data:image/jpeg;base64,")
    assert len(req.input) == 1  # original unmutated

    # String input is normalized to list before appending the screen-share user message
    str_req = OpenAIResponsesRequest(
        model="gpt-5", tools=[{"type": "function"}], input="olá codex"
    )
    updated_str = inject_codex_storyboard(str_req, sample_snapshot)
    assert isinstance(updated_str.input, list)
    assert updated_str.input[0]["role"] == "user"
    assert updated_str.input[-1]["content"][1]["type"] == "input_image"
    assert str_req.input == "olá codex"


def _make_fake_services() -> tuple[SimpleNamespace, AsyncMock]:
    release = AsyncMock()
    lease = SimpleNamespace(
        settings=SimpleNamespace(),
        generation_id=1,
        model_info=None,
        wait_for_token_estimation=AsyncMock(),
        release=release,
    )
    services = SimpleNamespace(
        requests=SimpleNamespace(acquire=AsyncMock(return_value=lease)),
        web_tools=SimpleNamespace(),
        admin=SimpleNamespace(record_token_usage=lambda *args, **kwargs: None),
    )
    return services, release


def _make_route_app(services: SimpleNamespace) -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_services] = lambda: services
    app.dependency_overrides[require_anthropic_proxy_auth] = lambda: None
    app.dependency_overrides[require_proxy_auth] = lambda: None
    return TestClient(app)


def _seed_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    harness: str,
    session_id: str | None,
    revision: int = 1,
) -> ScreenShareStore:
    store = ScreenShareStore(cache_dir=tmp_path)
    store.start(harness, session_id)
    store.update_frame(
        harness=harness,
        session_id=session_id,
        revision=revision,
        frame_count=2,
        timestamps="#1 -2.0s, #2 AGORA",
        width=940,
        height=1200,
        jpeg_bytes=b"\xff\xd8\xff\xe0live-frame\xff\xd9",
    )
    monkeypatch.setattr(screen_share, "SCREEN_SHARE_STORE", store)
    return store


def test_session_scoped_claude_route_injects_once_per_revision_and_supports_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _seed_store(tmp_path, monkeypatch, harness="claude", session_id="sess-1")
    services, _release = _make_fake_services()

    seen_requests: list[object] = []

    class FakeRouter:
        def __init__(self, _settings: object) -> None:
            pass

        def resolve(self, model: str) -> SimpleNamespace:
            return SimpleNamespace(
                original_model=model,
                primary=SimpleNamespace(provider_id="openrouter", provider_model=model),
            )

    class FakeMessagesHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def create(self, request_data: object, *, request_id: str) -> JSONResponse:
            seen_requests.append(request_data)
            return JSONResponse({"id": "msg_1", "type": "message"})

    class FakeTokenCountHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def count(self, *_args: object, **_kwargs: object) -> dict[str, int]:
            return {"input_tokens": 42}

    monkeypatch.setattr(routes, "ModelRouter", FakeRouter)
    monkeypatch.setattr(routes, "MessagesHandler", FakeMessagesHandler)
    monkeypatch.setattr(routes, "TokenCountHandler", FakeTokenCountHandler)
    monkeypatch.setattr(routes, "supports_native_messages", lambda _pid: False)

    client = _make_route_app(services)

    # Probe endpoints work on session-scoped paths
    assert client.options("/s/sess-1/v1/messages").status_code == 204
    assert client.head("/s/sess-1/v1/messages").status_code == 204
    assert client.options("/s/sess-1/v1/messages/count_tokens").status_code == 204

    payload = {
        "model": "openrouter/claude-sonnet",
        "max_tokens": 256,
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
        "system": [{"type": "text", "text": f"base {FCC_MAIN_AGENT_MARKER}"}],
        "messages": [{"role": "user", "content": "verifique a tela"}],
    }

    # count_tokens on session-scoped route does NOT consume screen share revision
    ct = client.post("/s/sess-1/v1/messages/count_tokens", json=payload)
    assert ct.status_code == 200
    assert ct.json() == {"input_tokens": 42}
    assert store.status()["last_injected_revision"] == 0

    # Unscoped /v1/messages (CLI) must NOT inject or consume revision
    r_cli = client.post("/v1/messages", json=payload)
    assert r_cli.status_code == 200
    assert store.status()["last_injected_revision"] == 0
    assert seen_requests[-1].messages[-1].content == "verifique a tela"  # type: ignore[attr-defined]

    # Wrong session must NOT inject or consume revision
    r_other = client.post("/s/other-sess/v1/messages", json=payload)
    assert r_other.status_code == 200
    assert store.status()["last_injected_revision"] == 0
    assert seen_requests[-1].messages[-1].content == "verifique a tela"  # type: ignore[attr-defined]

    # Matching session injects storyboard once
    r1 = client.post("/s/sess-1/v1/messages", json=payload)
    assert r1.status_code == 200
    assert store.status()["last_injected_revision"] == 1
    first_content = seen_requests[-1].messages[-1].content  # type: ignore[attr-defined]
    assert isinstance(first_content, list)
    assert first_content[-1].type == "image"
    assert first_content[-1].source["media_type"] == "image/jpeg"

    # Second call with same revision does NOT re-inject
    r2 = client.post("/s/sess-1/v1/messages", json=payload)
    assert r2.status_code == 200
    assert seen_requests[-1].messages[-1].content == "verifique a tela"  # type: ignore[attr-defined]


def test_session_scoped_codex_route_injects_once_per_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _seed_store(tmp_path, monkeypatch, harness="codex", session_id="sess-codex")
    services, _release = _make_fake_services()
    seen_requests: list[OpenAIResponsesRequest] = []

    class FakeResponsesHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def create(
            self, request_data: OpenAIResponsesRequest, *, request_id: str
        ) -> JSONResponse:
            seen_requests.append(request_data)
            return JSONResponse({"id": "resp_1", "status": "completed"})

    monkeypatch.setattr(routes, "ResponsesHandler", FakeResponsesHandler)
    client = _make_route_app(services)

    assert client.options("/s/sess-codex/v1/responses").status_code == 204
    assert client.head("/s/sess-codex/v1/responses").status_code == 204

    payload = {
        "model": "gpt-5",
        "tools": [{"type": "function", "name": "shell"}],
        "input": [{"type": "message", "role": "user", "content": "olha o app"}],
    }

    # Unscoped /v1/responses does not inject
    r_cli = client.post("/v1/responses", json=payload)
    assert r_cli.status_code == 200
    assert len(seen_requests[-1].input) == 1  # type: ignore[arg-type]
    assert store.status()["last_injected_revision"] == 0

    # Scoped /s/sess-codex/v1/responses injects once
    r1 = client.post("/s/sess-codex/v1/responses", json=payload)
    assert r1.status_code == 200
    assert store.status()["last_injected_revision"] == 1
    assert seen_requests[-1].input[-1]["content"][1]["type"] == "input_image"  # type: ignore[index]

    # Second call with same revision does NOT inject again
    r2 = client.post("/s/sess-codex/v1/responses", json=payload)
    assert r2.status_code == 200
    assert len(seen_requests[-1].input) == 1  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_unsupported_vision_model_400_retries_once_without_screen_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Claude non-native path: handler.create raises InvalidRequestError(400) mentioning image
    _seed_store(tmp_path, monkeypatch, harness="claude", session_id="sess-vision")
    services, release = _make_fake_services()
    calls: list[object] = []

    class FakeRouter:
        def __init__(self, _settings: object) -> None:
            pass

        def resolve(self, model: str) -> SimpleNamespace:
            return SimpleNamespace(
                original_model=model,
                primary=SimpleNamespace(provider_id="openrouter", provider_model=model),
            )

    class FakeMessagesHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def create(self, request_data: object, *, request_id: str) -> JSONResponse:
            calls.append(request_data)
            if len(calls) == 1:
                raise InvalidRequestError("Model does not support image inputs")
            return JSONResponse({"id": "msg_retry_ok"})

    monkeypatch.setattr(routes, "ModelRouter", FakeRouter)
    monkeypatch.setattr(routes, "MessagesHandler", FakeMessagesHandler)
    monkeypatch.setattr(routes, "supports_native_messages", lambda _pid: False)

    raw_payload = {
        "model": "openrouter/text-only-model",
        "max_tokens": 128,
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
        "system": [{"type": "text", "text": f"base {FCC_MAIN_AGENT_MARKER}"}],
        "messages": [{"role": "user", "content": "oi"}],
    }
    resp = await routes._create_messages_response(
        services,
        raw_payload,
        request_id="req_1",
        request_headers={},
        fcc_session_id="sess-vision",
    )
    assert isinstance(resp, JSONResponse)
    assert resp.status_code == 200
    assert len(calls) == 2
    assert isinstance(calls[0].messages[-1].content, list)  # type: ignore[attr-defined]
    assert calls[0].messages[-1].content[-1].type == "image"  # type: ignore[attr-defined]
    assert calls[1].messages[-1].content == "oi"  # type: ignore[attr-defined]
    release.assert_awaited_once()

    # 2. Claude native path: handler.create_native returns HTTP 400 JSONResponse mentioning vision
    _seed_store(
        tmp_path, monkeypatch, harness="claude", session_id="sess-native", revision=2
    )
    services2, release2 = _make_fake_services()
    native_calls: list[dict[str, object]] = []

    class FakeNativeRouter:
        def __init__(self, _settings: object) -> None:
            pass

        def resolve(self, model: str) -> SimpleNamespace:
            return SimpleNamespace(
                original_model=model,
                primary=SimpleNamespace(provider_id="anthropic", provider_model=model),
            )

        def route_native_messages(self, native_req: object, _resolved: object) -> object:
            return native_req

    class FakeNativeHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def create_native(
            self, routed: object, *, request_id: str
        ) -> JSONResponse:
            native_calls.append(routed.body)  # type: ignore[attr-defined]
            if len(native_calls) == 1:
                return JSONResponse(
                    status_code=400,
                    content={
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "This model does not support vision/image blocks",
                        },
                    },
                )
            return JSONResponse({"id": "msg_native_ok"})

    monkeypatch.setattr(routes, "ModelRouter", FakeNativeRouter)
    monkeypatch.setattr(routes, "MessagesHandler", FakeNativeHandler)
    monkeypatch.setattr(routes, "supports_native_messages", lambda _pid: True)

    resp_native = await routes._create_messages_response(
        services2,
        raw_payload,
        request_id="req_2",
        request_headers={},
        fcc_session_id="sess-native",
    )
    assert isinstance(resp_native, JSONResponse)
    assert resp_native.status_code == 200
    assert len(native_calls) == 2
    assert native_calls[0]["messages"][-1]["content"][-1]["type"] == "image"  # type: ignore[index]
    assert native_calls[1]["messages"][-1]["content"] == "oi"  # type: ignore[index]
    release2.assert_awaited_once()

    # 3. Codex Responses path: handler.create raises InvalidRequestError(400) mentioning vision
    _seed_store(
        tmp_path, monkeypatch, harness="codex", session_id="sess-codex-v", revision=3
    )
    services3, release3 = _make_fake_services()
    codex_calls: list[OpenAIResponsesRequest] = []

    class FakeCodexHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def create(
            self, request_data: OpenAIResponsesRequest, *, request_id: str
        ) -> JSONResponse:
            codex_calls.append(request_data)
            if len(codex_calls) == 1:
                raise InvalidRequestError("Unsupported input_image for non-vision model")
            return JSONResponse({"id": "resp_retry_ok"})

    monkeypatch.setattr(routes, "ResponsesHandler", FakeCodexHandler)
    req_codex = OpenAIResponsesRequest(
        model="gpt-5-text-only",
        tools=[{"type": "function"}],
        input=[{"type": "message", "role": "user", "content": "oi"}],
    )
    resp_codex = await routes._create_responses_response(
        services3,
        req_codex,
        request_id="req_3",
        request_headers={},
        fcc_session_id="sess-codex-v",
    )
    assert isinstance(resp_codex, JSONResponse)
    assert resp_codex.status_code == 200
    assert len(codex_calls) == 2
    assert codex_calls[0].input[-1]["content"][1]["type"] == "input_image"  # type: ignore[index]
    assert len(codex_calls[1].input) == 1  # type: ignore[arg-type]
    release3.assert_awaited_once()

    # 4. Unrelated 400 (not mentioning image/vision/media) must NOT retry
    _seed_store(
        tmp_path, monkeypatch, harness="codex", session_id="sess-codex-err", revision=4
    )
    services4, _release4 = _make_fake_services()
    unrelated_calls = 0

    class FakeUnrelatedErrorHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def create(
            self, request_data: OpenAIResponsesRequest, *, request_id: str
        ) -> JSONResponse:
            nonlocal unrelated_calls
            unrelated_calls += 1
            raise InvalidRequestError("max_output_tokens must be positive")

    monkeypatch.setattr(routes, "ResponsesHandler", FakeUnrelatedErrorHandler)
    resp_err = await routes._create_responses_response(
        services4,
        req_codex,
        request_id="req_4",
        request_headers={},
        fcc_session_id="sess-codex-err",
    )
    assert isinstance(resp_err, JSONResponse)
    assert resp_err.status_code == 400
    assert unrelated_calls == 1


@pytest.mark.asyncio
async def test_harness_selection_open_appends_session_id_to_proxy_root_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = CatalogModel(
        wire_slug="claude-sonnet",
        provider_model_ref="anthropic/claude-sonnet",
        display_name="Claude Sonnet",
        supports_reasoning=True,
        context_window_tokens=200_000,
        max_output_tokens=8192,
    )
    fake_runtime = SimpleNamespace(
        wait_for_catalog=AsyncMock(return_value=SimpleNamespace(settings=SimpleNamespace()))
    )
    monkeypatch.setattr(
        "free_claude_code.runtime.claude_agent.read_model_catalog",
        lambda _snap, _settings: SimpleNamespace(models=(model,)),
    )

    claude_sel = _ClaudeSelection(
        runtime=fake_runtime,  # type: ignore[arg-type]
        binary_path="/usr/bin/claude",
        proxy_root_url="http://127.0.0.1:8082",
        auth_token="tok",
        base_env={},
        model=model.provider_model_ref,
        reasoning_effort=None,
        mode="config",
        configuration_key="k",
    )
    async def _noop_sink(_ev: object) -> None:
        return None

    conn_scoped = await claude_sel.open("/tmp", _noop_sink, session_id="sess-c1")
    assert conn_scoped._env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8082/s/sess-c1"

    conn_unscoped = await claude_sel.open("/tmp", _noop_sink)
    assert conn_unscoped._env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8082"

    # Codex selection
    codex_sel = _CodexSelection(
        binary_path="/usr/bin/codex",
        proxy_root_url="http://127.0.0.1:8082",
        base_env={},
        models=(model,),
        model=model.provider_model_ref,
        configuration_key="k",
        fingerprints={},
        reasoning_effort=None,
        mode="config",
    )
    captured_urls: list[str] = []

    class FakeCodexAppServer:
        def __init__(self, command: list[str], *_args: object, **_kwargs: object) -> None:
            for item in command:
                if "model_providers.fcc.base_url=" in item:
                    captured_urls.append(item)
            self._resources = _kwargs.get("resources")

        async def start(self) -> None:
            if self._resources is not None:
                self._resources.close()

        async def close(self) -> None:
            pass

    monkeypatch.setattr(
        "free_claude_code.runtime.codex_app_server.CodexAppServer",
        FakeCodexAppServer,
    )

    await codex_sel.open("/tmp", _noop_sink, session_id="sess-x1")
    await codex_sel.open("/tmp", _noop_sink)
    assert (
        captured_urls[0]
        == 'model_providers.fcc.base_url="http://127.0.0.1:8082/s/sess-x1/v1"'
    )
    assert (
        captured_urls[1]
        == 'model_providers.fcc.base_url="http://127.0.0.1:8082/v1"'
    )


def test_js_worker_main_agent_marker_and_progress_summary_env_stripping(
    tmp_path: Path,
) -> None:
    from free_claude_code.runtime import claude_agent

    worker = Path(claude_agent.__file__).with_name("claude_agent_worker.cjs")
    summaries_mod = Path(claude_agent.__file__).with_name("claude_progress_summaries.cjs")

    # 1. Main agent includes [fcc:main-agent] and preserves image guidance; inlineEdit excludes marker
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {
      createSdkMcpServer: config => config,
      tool: (name, description, schema, handler) => ({name, handler}),
      query: async function* ({options}) {
        yield {
          type: 'result',
          subtype: 'success',
          result: JSON.stringify({systemPrompt: options.systemPrompt}),
        };
      },
    };
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)
    env.pop("PREFIX", None)
    env.pop("FCC_PLAYWRIGHT_MCP", None)
    env["FCC_CODEX_MCP"] = "0"

    main_res = subprocess.run(
        ["node", "-e", script, str(worker)],
        input=json.dumps({"prompt": "oi", "sessionId": "sess-1"}) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
        env=env,
    )
    main_frames = [json.loads(line) for line in main_res.stdout.splitlines()]
    main_prompt = json.loads(
        next(f["result"] for f in main_frames if f["type"] == "result")
    )["systemPrompt"]
    assert FCC_MAIN_AGENT_MARKER in main_prompt["append"]
    assert "admin/api/code/files/preview" in main_prompt["append"]

    inline_res = subprocess.run(
        ["node", "-e", script, str(worker)],
        input=json.dumps(
            {
                "prompt": "[FCC_INLINE_EDIT:/tmp/demo.py]\nfix line 1",
                "sessionId": "sess-1",
            }
        )
        + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
        env=env,
    )
    inline_frames = [json.loads(line) for line in inline_res.stdout.splitlines()]
    inline_prompt = json.loads(
        next(f["result"] for f in inline_frames if f["type"] == "result")
    )["systemPrompt"]
    assert isinstance(inline_prompt, str)
    assert FCC_MAIN_AGENT_MARKER not in inline_prompt

    # 2. Progress summaries strip /s/<id> from ANTHROPIC_BASE_URL without mutating caller env
    summary_script = r"""
const {progressSummaries} = require(process.argv[1]);
(async () => {
  const originalEnv = {ANTHROPIC_BASE_URL: 'http://127.0.0.1:8082/s/sess-1', KEEP: 'ok'};
  let seenEnv = null;
  const s = progressSummaries({
    options: {model: 'heavy', env: originalEnv},
    summaryModel: 'fast',
    userPrompt: 'Testar resumo',
    publish: () => {},
    query: async function* ({options}) {
      seenEnv = options.env;
      yield {type: 'result', subtype: 'success', result: 'Testando envio de resumo'};
    },
  });
  s.accept({type: 'assistant', message: {content: [{type: 'tool_use', name: 'Bash', input: {command: 'ls'}}]}});
  await new Promise(r => setTimeout(r, 40));
  s.stop();
  console.log(JSON.stringify({seenEnv, originalBase: originalEnv.ANTHROPIC_BASE_URL}));
})();
"""
    sum_res = subprocess.run(
        ["node", "-e", summary_script, str(summaries_mod)],
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    sum_out = json.loads(sum_res.stdout.strip())
    assert sum_out["seenEnv"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8082"
    assert sum_out["seenEnv"]["KEEP"] == "ok"
    assert sum_out["originalBase"] == "http://127.0.0.1:8082/s/sess-1"


def test_normalize_session_proxy_path() -> None:
    assert normalize_session_proxy_path("/s/abc-123/v1/messages") == "/v1/messages"
    assert normalize_session_proxy_path("/s/abc-123/v1/responses") == "/v1/responses"
    assert (
        normalize_session_proxy_path("/s/abc-123/v1/messages/count_tokens")
        == "/v1/messages/count_tokens"
    )
    assert normalize_session_proxy_path("/s/abc-123/v1/models") == "/v1/models"
    assert normalize_session_proxy_path("/v1/messages") == "/v1/messages"
    assert normalize_session_proxy_path("/v1/responses") == "/v1/responses"
    assert normalize_session_proxy_path("/health") == "/health"
    assert normalize_session_proxy_path("/s//v1/messages") == "/s//v1/messages"
    assert normalize_session_proxy_path("/s/a/b/v1/messages") == "/s/a/b/v1/messages"


def _make_http_scope(path: str, *, method: str = "POST") -> Scope:
    return cast(
        Scope,
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [],
            "client": None,
            "server": None,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/s/sess-1/v1/messages"),
        ("POST", "/s/sess-1/v1/responses"),
        ("POST", "/s/sess-1/v1/messages/count_tokens"),
        ("GET", "/s/sess-1/v1/models"),
    ],
)
async def test_client_request_lifetime_middleware_cancels_session_scoped_paths(
    method: str, path: str
) -> None:
    started = asyncio.Event()
    cancelled = False

    async def app(_scope: Scope, _receive, _send) -> None:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def receive() -> Message:
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(_message: Message) -> None:
        return None

    await ClientRequestLifetimeMiddleware(cast(ASGIApp, app))(
        _make_http_scope(path, method=method), receive, send
    )
    assert cancelled is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "expects_openai_header"),
    [
        ("POST", "/s/sess-1/v1/messages", False),
        ("POST", "/s/sess-1/v1/responses", True),
        ("GET", "/s/sess-1/v1/models", True),
    ],
)
async def test_request_correlation_middleware_handles_session_scoped_paths(
    method: str, path: str, expects_openai_header: bool
) -> None:
    sent: list[Message] = []
    seen_request_id: str | None = None

    async def app(scope: Scope, _receive, send) -> None:
        nonlocal seen_request_id
        seen_request_id = scope["state"]["fcc_request_id"]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    await RequestCorrelationMiddleware(cast(ASGIApp, app))(
        _make_http_scope(path, method=method), receive, send
    )

    assert seen_request_id is not None
    headers = Headers(raw=sent[0]["headers"])
    assert headers["request-id"] == seen_request_id
    if expects_openai_header:
        assert headers["x-request-id"] == seen_request_id
    else:
        assert "x-request-id" not in headers


@pytest.mark.asyncio
async def test_unrelated_400_with_immediate_does_not_trigger_vision_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_store(
        tmp_path, monkeypatch, harness="codex", session_id="sess-immediate", revision=5
    )
    services, release = _make_fake_services()
    calls = 0

    class FakeImmediateErrorHandler:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def create(
            self, request_data: OpenAIResponsesRequest, *, request_id: str
        ) -> JSONResponse:
            nonlocal calls
            calls += 1
            raise InvalidRequestError("immediate action required")

    monkeypatch.setattr(routes, "ResponsesHandler", FakeImmediateErrorHandler)
    req_codex = OpenAIResponsesRequest(
        model="gpt-5",
        tools=[{"type": "function"}],
        input=[{"type": "message", "role": "user", "content": "oi"}],
    )
    resp = await routes._create_responses_response(
        services,
        req_codex,
        request_id="req_immediate",
        request_headers={},
        fcc_session_id="sess-immediate",
    )
    assert isinstance(resp, JSONResponse)
    assert resp.status_code == 400
    assert calls == 1
    assert routes._VISION_REJECTION_RE.search("remediate this immediate failure") is None
    release.assert_awaited_once()
