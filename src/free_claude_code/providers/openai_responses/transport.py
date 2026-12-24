"""Shared OpenAI Responses execution over the official SDK."""

import asyncio
import json
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import cast

import httpx2
from openai import AsyncOpenAI, AsyncStream
from loguru import logger
from openai.types.responses import ResponseInputParam, ResponseStreamEvent
from openai.types.responses.response_create_params import ResponseCreateParamsStreaming

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.diagnostics import extract_upstream_error_detail, format_user_error_preview
from free_claude_code.core.failures import ExecutionFailure, FailureKind, find_execution_failure
from free_claude_code.core.context_hook import (
    current_context_input_estimate,
    prepare_outbound_context,
    record_provider_usage,
)
from free_claude_code.core.history_replay import (
    prepare_history,
    preserve_responses_reasoning,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ResponsesConversionError,
    ResponsesProviderStream,
    ResponsesStreamFailure,
    ResponsesToolAdapter,
    ResponsesToolPolicy,
    build_native_responses_request,
    build_responses_provider_request,
    responses_stream_failure_from_event,
)
from free_claude_code.core.openai_tool_names import OpenAIToolNameCodec
from free_claude_code.core.reasoning import ReasoningControl, ReasoningPolicy
from free_claude_code.core.stream_delivery import bind_stream_delivery
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.core.trace import trace_event
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderExecution,
    ProviderOperationKind,
)
from free_claude_code.providers.continuation import (
    ContinuationRequest,
    SourceRecoveryState,
    public_recovery,
    public_stream_failure,
)
from free_claude_code.providers.endpoint import RequestEndpoint
from free_claude_code.providers.endpoint_types import EndpointContext
from free_claude_code.providers.failure_policy import (
    RetryableProviderProtocolError,
    classify_provider_failure,
    context_window_exceeded_provider_failure,
    is_context_window_error_code,
    is_retryable_stream_error,
    provider_authentication_status,
    reports_context_window_incomplete,
)
from free_claude_code.providers.history_replay import (
    normalize_messages_history,
    replay_origin,
    validate_history,
)
from free_claude_code.providers.http import ProviderAttemptScope, maybe_await_aclose
from free_claude_code.providers.openai_client import OpenAIRequestClient
from free_claude_code.providers.openai_stream import OpenAIStreamAdapter
from free_claude_code.providers.openai_responses.prompt_cache import (
    add_explicit_prompt_cache_breakpoint,
    is_prompt_cache_options_error,
    mark_explicit_prompt_cache_unsupported,
    strip_explicit_prompt_cache,
)
from free_claude_code.providers.reasoning_compatibility import (
    ReasoningCorrection,
    prepare_messages_reasoning,
)
from free_claude_code.providers.request_recovery import (
    RequestCorrections,
    RequestRecovery,
    workspace_credit_limit,
)
from free_claude_code.providers.stream_recovery import (
    RecoveryController,
    RecoveryFailureAction,
)

from . import local_skills as fcc_skills
from . import local_video as fcc_video
from . import local_visual as fcc_visual
from .presentation import (
    MessagesResponsesPresenter,
    NativeResponsesPresenter,
    ResponsesExecutionOutcome,
    ResponsesPresenterFactory,
)

type ResponsesEventAdapter = Callable[[str, JsonObject], JsonObject]


class _TruncatedResponsesStream(RetryableProviderProtocolError):
    """A Responses stream ended without a terminal lifecycle event."""


class OpenAIResponsesTransport:
    """Execute public Responses requests with provider-owned retry semantics."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        admission: ProviderAdmissionController,
        provider_name: str,
        read_timeout_s: float,
        log_raw_sse_events: bool,
        endpoint_transport: httpx2.AsyncBaseTransport | None = None,
        event_adapter_factory: Callable[[], ResponsesEventAdapter] | None = None,
        request_correction: Callable[
            [Exception, JsonObject, JsonObject], JsonObject | None
        ]
        | None = None,
        omitted_request_fields: frozenset[str] = frozenset(),
        tool_policy: ResponsesToolPolicy = ResponsesToolPolicy(),
    ) -> None:
        self._client = client
        self._endpoint_transport = endpoint_transport
        self._event_adapter_factory = event_adapter_factory
        self._request_correction = request_correction
        self._omitted_request_fields = omitted_request_fields
        self._tool_policy = tool_policy
        self._admission = admission
        self._provider_name = provider_name
        self._read_timeout_s = read_timeout_s
        self._log_raw_sse_events = log_raw_sse_events

    def stream_messages(
        self,
        request: MessagesRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        response_model: str,
        reasoning: ReasoningPolicy,
        endpoint_context: EndpointContext | None = None,
        extra_headers: Mapping[str, str] | None = None,
        model_info: ProviderModelInfo | None = None,
        can_disable_reasoning: bool = True,
        continuation: ContinuationSeed | None = None,
        local_video: bool = False,
    ) -> AsyncIterator[str]:
        prepared, wire_reasoning = prepare_messages_reasoning(
            request,
            reasoning,
            model_info=model_info,
            can_disable=can_disable_reasoning,
            normal_max_tokens=None,
        )
        body = self._build_messages_body(prepared, reasoning=wire_reasoning)
        correction = (
            ReasoningCorrection((("reasoning",),), "max_output_tokens", None)
            if reasoning.control is ReasoningControl.PREFER_OFF
            and wire_reasoning.control is ReasoningControl.OFF
            else None
        )
        tool_names = OpenAIToolNameCodec.from_request(request)
        message_id = f"msg_{uuid.uuid4()}"
        return self._run_stream(
            body,
            reasoning_correction=correction,
            endpoint_context=endpoint_context,
            extra_headers=dict(extra_headers or {}),
            request_id=request_id,
            response_model=response_model,
            presenter_factory=lambda pad_empty: MessagesResponsesPresenter(
                ResponsesProviderStream(
                    message_id=message_id,
                    model=response_model,
                    input_tokens=input_tokens,
                    tool_names=tool_names,
                    log_raw_events=self._log_raw_sse_events,
                    pad_empty=pad_empty,
                )
            ),
            continuation=continuation,
            local_video=local_video,
        )

    def stream_responses(
        self,
        request: OpenAIResponsesRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        response_model: str,
        reasoning: ReasoningPolicy,
        endpoint_context: EndpointContext | None = None,
        extra_headers: Mapping[str, str] | None = None,
        continuation: ContinuationSeed | None = None,
        local_video: bool = False,
        skill_workspace: str | None = None,
    ) -> AsyncIterator[str]:
        del input_tokens
        body, tools = self._build_native_body(request, reasoning=reasoning)
        return self._run_stream(
            body,
            endpoint_context=endpoint_context,
            extra_headers=dict(extra_headers or {}),
            request_id=request_id,
            response_model=response_model,
            presenter_factory=lambda _pad_empty: NativeResponsesPresenter(
                public_model=response_model, tool_events=tools.event_adapter()
            ),
            continuation=continuation,
            local_video=local_video,
            native_skills=local_video,
            skill_workspace=skill_workspace,
        )

    def _build_messages_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy,
        model_info: ProviderModelInfo | None = None,
        can_disable_reasoning: bool = True,
    ) -> JsonObject:
        request = normalize_messages_history(request)
        request, reasoning = prepare_messages_reasoning(
            request,
            reasoning,
            model_info=model_info,
            can_disable=can_disable_reasoning,
            normal_max_tokens=None,
        )
        try:
            return self._prepare_body(
                cast(
                    JsonObject,
                    cast(
                        ResponseCreateParamsStreaming,
                        build_responses_provider_request(request, reasoning=reasoning),
                    ),
                )
            )
        except ResponsesConversionError as exc:
            raise InvalidRequestError(str(exc)) from exc

    def _build_native_body(
        self,
        request: OpenAIResponsesRequest,
        *,
        reasoning: ReasoningPolicy,
    ) -> tuple[JsonObject, ResponsesToolAdapter]:
        if not request.model.strip():
            raise InvalidRequestError("Responses request model must not be empty.")
        if request.input is None or request.input == "" or request.input == []:
            raise InvalidRequestError("Responses request input must not be empty.")
        try:
            tools = ResponsesToolAdapter(request, self._tool_policy)
        except ResponsesConversionError as error:
            raise InvalidRequestError(str(error)) from error
        body = self._prepare_body(
            build_native_responses_request(
                tools.request,
                model=request.model,
                reasoning=reasoning,
            )
        )
        validate_history(body)
        return body, tools

    def _prepare_body(self, body: JsonObject) -> JsonObject:
        for field in self._omitted_request_fields:
            body.pop(field, None)
        return body

    async def _run_stream(self, body: JsonObject, *, local_video=False, native_skills=False, skill_workspace=None, **kwargs):
        # Only explicit local launcher opt-in. Keep Claude Code's own Skill tool unchanged.
        is_new_response = kwargs.get("continuation") is None
        req_id = kwargs.get("request_id")
        upload_paths=fcc_video.request_uploaded_paths(req_id)
        configured = (fcc_video.setup(body,uploaded_only=True) if upload_paths else fcc_video.setup(body)) if (
            local_video and str(body.get("model","")).startswith("gpt-6.3-astra") and is_new_response
        ) else None
        body, media_definitions, text = configured or (body, {}, "")
        workspace = fcc_video.request_workspace(req_id) or skill_workspace
        skills_enabled = native_skills and is_new_response
        try:
            manual_skill = await asyncio.to_thread(fcc_skills.manual_invocation, body, workspace) if skills_enabled else None
        except ValueError as exc:
            fcc_video.unbind_request_session(req_id)
            raise InvalidRequestError(str(exc)) from exc
        body, skill_definitions = await asyncio.to_thread(fcc_skills.setup, body, workspace, manual=manual_skill) if skills_enabled else (body, {})
        visual_sink = fcc_video.request_visual_sink(req_id) if native_skills and local_video and is_new_response else None
        visual_enabled = False
        if visual_sink:
            body, visual_enabled = fcc_visual.setup(body)
        manual_skill = manual_skill if skill_definitions else None
        has_session = fcc_video.request_session(req_id) is not None
        had_parallel = "parallel_tool_calls" in body
        orig_parallel = body.get("parallel_tool_calls")
        if manual_skill:
            body = {**body, "tool_choice": {"type": "function", "name": fcc_skills.SKILL}, "parallel_tool_calls": False}
        definitions = {**media_definitions, **skill_definitions}
        if visual_enabled:
            definitions.update({fcc_visual.NAME: True, fcc_visual.PREVIEW: True})
        if not definitions:
            fcc_video.unbind_request_session(req_id)
            async for chunk in self._run_stream_once(body, **kwargs):
                yield chunk
            return
        if not has_session:
            # Mixed local+client calls require a bound session for remember_media_history.
            body = {**body, "parallel_tool_calls": False}
        authorized = fcc_video.AuthorizedMedia(text,allowed_uploads=upload_paths)
        original_factory = kwargs["presenter_factory"]
        round_index = 0
        history,local_audio_call_ids,seen_calls=fcc_video.restore_media_history(req_id,body.get("input"))
        if local_audio_call_ids:
            try: history,_,_=fcc_video.fit_audio_history(history,local_audio_call_ids)
            except ValueError as exc:
                fcc_video.unbind_request_session(req_id)
                raise ExecutionFailure(FailureKind.INVALID_REQUEST,422,str(exc),False) from exc
            available={item.get("call_id") for item in history if isinstance(item,dict) and item.get("type")=="function_call_output" and isinstance(item.get("output"),list) and any(isinstance(p,dict) and p.get("type") in ("input_audio","input_image") for p in item["output"])}
            seen_calls={k:v for k,v in seen_calls.items() if v[0] in available}
            logger.info("FCC native media restored history: calls={}",len(local_audio_call_ids))
        if history is not body.get("input"):
            body = {**body, "input": history}
        # Track only new hidden items, not the caller's transcript or earlier groups.
        hidden_start=len(body["input"]) if isinstance(body.get("input"),list) else 1

        duplicate_streak = 0
        visual_repairs = 0
        preview_count = 0
        visual_scope = fcc_video.request_visual_scope(req_id)
        captured = None
        audio_page_seconds = None
        last_media = None
        explicitly_activated = ()
        active_skill_documents = fcc_skills.restored_active_skills(history)
        emitted_live = False
        emitted_items = 0
        emitted_done_items: list[dict] = []
        live_response_id: str | None = None
        last_seq = -1
        try:
            while True:
                captured = None
                def factory(pad):
                    nonlocal captured
                    inner = original_factory(pad)
                    captured = (fcc_visual.VisualCapture(inner, visual_sink)
                                if visual_enabled and isinstance(inner, NativeResponsesPresenter)
                                else fcc_video.CapturePresenter(inner, isinstance(inner, NativeResponsesPresenter)))
                    return captured
                chunks = []
                preamble_chunks: list[tuple[str, str, dict]] = []
                round_started_live = emitted_live
                round_output_offset = emitted_items
                prior_done_items = list(emitted_done_items)
                live_allowed = bool(
                    native_skills and not visual_enabled and not (manual_skill and round_index == 0)
                )
                hidden_indices: set[int] = set()
                hidden_ids: set[str] = set()
                live_open_indices: set[int] = set()
                local_seen = False
                round_emitted_any = False
                try:
                    raw_round_stream = self._run_stream_once(body, **{**kwargs,"presenter_factory":factory})
                    round_stream = _mask_stream_delivery(raw_round_stream) if round_started_live else raw_round_stream
                    async for chunk in round_stream:
                        if not live_allowed:
                            chunks.append(chunk)
                            continue
                        kind, data = _parse_sse_chunk(chunk)
                        if not kind.startswith("response.") or kind in _DEFERRED_TERMINAL_EVENTS or not isinstance(data, dict):
                            chunks.append(chunk)
                            continue
                        if kind in ("response.created", "response.in_progress"):
                            if round_started_live or emitted_live:
                                continue
                            preamble_chunks.append((chunk, kind, data))
                            continue
                        idx = data.get("output_index")
                        if kind in ("response.output_item.added", "response.output_item.done"):
                            item = data.get("item")
                            if (
                                isinstance(item, dict)
                                and item.get("type") in ("function_call", "custom_tool_call")
                                and item.get("name") in definitions
                            ):
                                local_seen = True
                                if isinstance(idx, int):
                                    hidden_indices.add(idx)
                                item_id = item.get("id")
                                if isinstance(item_id, str) and item_id:
                                    hidden_ids.add(item_id)
                                continue
                        elif (hidden_indices or hidden_ids) and (
                            (isinstance(idx, int) and idx in hidden_indices)
                            or data.get("item_id") in hidden_ids
                        ):
                            continue
                        if local_seen and not (isinstance(idx, int) and idx in live_open_indices):
                            chunks.append(chunk)
                            continue
                        if preamble_chunks:
                            for pchunk, _pkind, pdata in preamble_chunks:
                                presp = pdata.get("response")
                                if isinstance(presp, dict) and isinstance(presp.get("id"), str) and presp["id"]:
                                    live_response_id = presp["id"]
                                if isinstance(pdata.get("sequence_number"), int):
                                    last_seq = max(last_seq, pdata["sequence_number"])
                                emitted_live = True
                                round_emitted_any = True
                                yield pchunk
                            preamble_chunks.clear()
                        if kind == "response.output_item.added" and isinstance(idx, int):
                            live_open_indices.add(idx)
                        elif kind == "response.output_item.done":
                            if isinstance(idx, int):
                                live_open_indices.discard(idx)
                            item = data.get("item")
                            if isinstance(item, dict):
                                emitted_items += 1
                                emitted_done_items.append(item)
                        if round_started_live:
                            chunk, last_seq = _rewrite_continuation_chunk(
                                kind, data, output_offset=round_output_offset,
                                last_seq=last_seq, response_id=live_response_id,
                            )
                        elif isinstance(data.get("sequence_number"), int):
                            last_seq = max(last_seq, data["sequence_number"])
                        emitted_live = True
                        round_emitted_any = True
                        yield chunk
                except Exception as exc:
                    failure = find_execution_failure(exc)
                    status = failure.status_code if failure else 500
                    if round_index and (status >= 500 or (round_started_live and status == 429)):
                        logger.warning("FCC native media continuation failed: round={}, status={}, type={}, detail={}",
                                       round_index,status,type(exc).__name__,format_user_error_preview(exc,max_len=400))
                        if last_media is not None and audio_page_seconds is None and status >= 500 and not round_emitted_any:
                            output_index, call, args, media_chars = last_media
                            if (media_chars > 12_800_000 and isinstance(args,dict)
                                and args.get("modalities")==["audio"]
                                and fcc_video.engine_name(call["name"]) in ("video_view","sample_video","read_video")):
                                audio_page_seconds = 300
                                logger.info("FCC native media: retrying continuation once with a 300-second audio page, without replaying the original turn")
                                parts = await asyncio.to_thread(fcc_video.execute,call["name"],args,authorized,audio_page_seconds=audio_page_seconds)
                                summary_output = "\n".join(p.get("text","") for p in parts if p.get("type")=="input_text")
                                await fcc_video.emit_tool_event(req_id,call["call_id"],call["name"],args,status="completed",output_text=summary_output)
                                history=list(body["input"])
                                history[output_index]={"type":"function_call_output","call_id":call["call_id"],"output":parts}
                                history,retired,unknown=fcc_video.fit_audio_history(history,local_audio_call_ids,protected_call_ids={call["call_id"]})
                                body={**body,"input":history}
                                seen_calls[fcc_video.call_key(call["name"],args)]=(call["call_id"],False,fcc_video.result_metadata(parts))
                                last_media=None
                                continue
                        # Codex retries HTTP 5xx even with x-should-retry=false. Do not
                        # cause the original tool operation to be executed over and over.
                        raise ExecutionFailure(
                            FailureKind.RATE_LIMIT if status == 429 else FailureKind.UPSTREAM,
                            429 if status == 429 else 422,
                            f"FCC local tool continuation failed (upstream/status {status}); the previous operation will not be replayed automatically. For media, use a smaller interval; otherwise retry explicitly. {format_user_error_preview(exc,max_len=400)}",
                            False,
                        ) from exc
                    raise
                calls = [i for i in (captured.output if captured else [])
                         if i.get("type") in ("function_call","custom_tool_call")]
                local = [i for i in calls if i.get("name") in definitions]
                logger.info("FCC native media round {}: calls={}, intercepted={}", round_index, len(calls), len(local))
                if manual_skill and round_index == 0 and not (
                    len(calls) == 1 and len(local) == 1 and local[0].get("name") == fcc_skills.SKILL
                    and local[0].get("type") == "function_call" and captured and captured.success
                ):
                    raise InvalidRequestError("FCC did not activate the requested skill. Retry before proceeding.")
                if not local:
                    if round_index and captured and captured.success and captured.native_protocol and isinstance(body.get("input"),list):
                        anchors = [*prior_done_items, *captured.output] if round_started_live else captured.output
                        fcc_video.remember_media_history(req_id,anchors,body["input"][hidden_start:],prior_history=body["input"])
                    for pchunk, _pkind, _pdata in preamble_chunks:
                        yield pchunk
                    for chunk in chunks:
                        if round_started_live:
                            kind, data = _parse_sse_chunk(chunk)
                            if isinstance(data, dict):
                                chunk, last_seq = _rewrite_continuation_chunk(
                                    kind, data, output_offset=round_output_offset, last_seq=last_seq,
                                    response_id=live_response_id,
                                    prepend_output=prior_done_items if kind in ("response.completed", "response.incomplete") else None,
                                )
                        yield chunk
                    return
                if visual_enabled and any(fcc_visual.is_private(call) for call in local):
                    if not captured.success or not all(fcc_visual.is_private(c) for c in local):
                        raise InvalidRequestError("Complete Koda visuals separately from local media or skill operations.")
                    current = body["input"] if isinstance(body["input"], list) else [{"role":"user","content":body["input"]}]
                    receipts = []
                    invalid = rehearsed = False
                    for call in local:
                        if call["name"] == fcc_visual.PREVIEW:
                            # Private: the source and actual screenshot go to the model,
                            # not the mobile chat or the Codex CLI's event stream.
                            preview_count += 1
                            if preview_count > 6:
                                raise InvalidRequestError("Private miniapp preview limit reached; no final visual was published.")
                            try:
                                args = json.loads(call.get("arguments", ""))
                                if not isinstance(args, dict):
                                    raise ValueError("Preview parameters must be an object.")
                            except (TypeError, ValueError, RecursionError):
                                result = [{"type":"input_text","text":'{"ok":false,"error":"Invalid preview arguments."}'}]
                            else:
                                result = await fcc_visual.work_preview.execute(args)
                                fcc_visual.record_preview(visual_scope, args, result)
                            rehearsed = True
                        else:
                            try:
                                if len(local) != 1:
                                    raise ValueError("Publish one final composition after the private preview has been inspected.")
                                await captured.finish(call, visual_scope)
                                result = "The Koda response is displayed. Do not repeat its visuals or prose."
                            except (ValueError, TypeError, RecursionError) as exc:
                                invalid = True
                                result = "Koda did not display this visual: " + str(exc)[:320]
                        receipts.append({"type":"function_call_output","call_id":call.get("call_id"),"output":result})
                    if len(local) != len(calls) or (not invalid and not rehearsed):
                        # A real shell/client call is returned intact and can resume with
                        # private results at its verified anchor. Otherwise this is the
                        # terminal, successful final: no redundant model inference.
                        anchors = [i for i in captured.output if not fcc_visual.is_private(i)]
                        hidden = list(current[hidden_start:]) + local + receipts
                        if not rehearsed and not invalid:
                            hidden = fcc_visual.without_rehearsals(hidden)
                        fcc_video.remember_media_history(req_id, anchors, hidden, prior_history=current)
                        for pchunk, _pkind, _pdata in preamble_chunks:
                            yield pchunk
                        for chunk in chunks:
                            if round_started_live:
                                kind, data = _parse_sse_chunk(chunk)
                                if isinstance(data, dict):
                                    chunk, last_seq = _rewrite_continuation_chunk(
                                        kind, data, output_offset=round_output_offset, last_seq=last_seq,
                                        response_id=live_response_id,
                                        prepend_output=prior_done_items if kind == "response.completed" else None,
                                    )
                            yield chunk
                        return
                    if invalid:
                        if visual_repairs >= 2:
                            raise InvalidRequestError("Koda could not publish a valid final visual after repair.")
                        visual_repairs += 1
                    body = {**body, "input": [*current, *captured.output, *receipts]}
                    round_index += 1
                    continue
                mixed_client = len(local) != len(calls)
                if (
                    not captured.success
                    or any(i.get("type") != "function_call" for i in local)
                    or (mixed_client and (not captured.native_protocol or not has_session))
                ):
                    raise InvalidRequestError("FCC local tool call was incomplete or mixed with client tools; retry separately.")
                current = list(body["input"]) if isinstance(body.get("input"),list) else [{"role":"user","content":body["input"]}]
                history = list(current)
                if manual_skill and round_index == 0:
                    for local_call in local:
                        if local_call.get("name") == fcc_skills.SKILL:
                            local_call["arguments"] = json.dumps(manual_skill, ensure_ascii=False)
                history.extend(local if mixed_client else captured.output)
                local_outputs: list[dict] = []
                last_media=None
                for call in local:
                    try: args=json.loads(call.get("arguments",""))
                    except (ValueError,TypeError): args=None
                    explicit = manual_skill if round_index == 0 and call["name"] == fcc_skills.SKILL else None
                    if explicit:
                        args = explicit
                    key=fcc_video.call_key(call["name"],args)
                    previous=seen_calls.get(key)
                    if previous is not None:
                        duplicate_streak+=1
                        parts=fcc_video.duplicate_result(*previous)
                        logger.info("FCC native media duplicate skipped: tool={}, previous_call_id={}",call["name"],previous[0])
                        summary_output=parts[0]["text"]
                        await fcc_video.emit_tool_event(req_id,call["call_id"],call["name"],args,status="skipped",output_text=summary_output)
                    else:
                        duplicate_streak=0
                        await fcc_video.emit_tool_event(req_id, call["call_id"], call["name"], args, status="running")
                        is_skill = call["name"] in skill_definitions
                        if is_skill:
                            reasoning = body.get("reasoning")
                            effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
                            parts, status = await asyncio.to_thread(
                                fcc_skills.execute, call["name"], args, workspace,
                                manual=fcc_skills.manual_selection(explicit) if explicit else (
                                    explicitly_activated if call["name"] == fcc_skills.REFERENCE else None
                                ),
                                activated=frozenset(active_skill_documents),
                                session_id=fcc_video.request_session(req_id),
                                effort=effort if isinstance(effort,str) else None,
                            )
                            if explicit and status == "completed":
                                explicitly_activated = fcc_skills.manual_selection(explicit)
                            if call["name"] == fcc_skills.SKILL:
                                active_skill_documents.update(fcc_skills.activated_names(parts))
                                parts, skipped = fcc_skills.deduplicate_loaded_parts(call["name"], args, parts, history)
                                skill_summary = fcc_skills.activation_summary(args, parts, status, skipped=skipped)
                            elif call["name"] == fcc_skills.REFERENCE:
                                parts, skipped = fcc_skills.deduplicate_loaded_parts(call["name"], args, parts, history)
                                skill_summary = fcc_skills.reference_summary(args, parts, status, skipped=skipped)
                            else:
                                skill_summary = "Catálogo de skills consultado." if status == "completed" else "Não foi possível consultar as skills."
                        else:
                            parts = await asyncio.to_thread(fcc_video.execute, call["name"],args,authorized,audio_page_seconds=audio_page_seconds)
                            status = "failed" if any(p.get("text","").startswith("FCC local media error:") for p in parts if isinstance(p,dict) and p.get("type")=="input_text") else "completed"
                        text_parts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "input_text"]
                        summary_output = "\n".join(t for t in text_parts if t)
                        seen_calls[key]=(call["call_id"],status=="failed",fcc_video.result_metadata(parts))
                        summary = skill_summary if is_skill else summary_output
                        await fcc_video.emit_tool_event(req_id, call["call_id"], call["name"], args, status=status, output_text=summary)
                        if explicit and status != "completed":
                            raise InvalidRequestError("FCC could not load all explicitly requested skills.")
                        if len(local)==1 and not is_skill:
                            last_media=(len(history),call,args,fcc_video.audio_url_chars(parts))
                    output_item = {"type":"function_call_output","call_id":call["call_id"],"output":parts}
                    history.append(output_item)
                    local_outputs.append(output_item)
                    if call["name"] in media_definitions:
                        local_audio_call_ids.add(call["call_id"])
                try:
                    history,retired,unknown=fcc_video.fit_audio_history(history,local_audio_call_ids,protected_call_ids={call["call_id"] for call in local})
                except ValueError as exc:
                    raise ExecutionFailure(FailureKind.INVALID_REQUEST,422,str(exc),False) from exc
                if retired or unknown:
                    logger.info("FCC audio budget: retired_blocks={}, unmeasured_blocks={}",retired,unknown)
                if mixed_client:
                    # Execute local tools now, remember their hidden results anchored to
                    # client tool calls, and return only the client calls cleanly.
                    local_call_ids = {c.get("call_id") for c in local if isinstance(c.get("call_id"), str)}
                    client_items = [i for i in captured.output if i not in local]
                    anchors = [*prior_done_items, *client_items] if round_started_live else client_items
                    hidden = history[hidden_start:]
                    fcc_video.remember_media_history(req_id, anchors, hidden, prior_history=current)
                    for pchunk, _pkind, pdata in preamble_chunks:
                        presp = pdata.get("response")
                        if isinstance(presp, dict) and isinstance(presp.get("id"), str) and presp["id"]:
                            live_response_id = presp["id"]
                        if isinstance(pdata.get("sequence_number"), int):
                            last_seq = max(last_seq, pdata["sequence_number"])
                        yield pchunk
                    for chunk in chunks:
                        kind, data = _parse_sse_chunk(chunk)
                        if isinstance(data, dict):
                            chunk, last_seq = _rewrite_mixed_chunk(
                                kind, data,
                                hidden_indices=hidden_indices,
                                hidden_ids=hidden_ids,
                                local_names=definitions,
                                local_call_ids=local_call_ids,
                                output_offset=round_output_offset if round_started_live else 0,
                                last_seq=last_seq,
                                response_id=live_response_id if round_started_live else None,
                                prepend_output=prior_done_items if round_started_live and kind in ("response.completed", "response.incomplete") else None,
                            )
                            if chunk is None:
                                continue
                        yield chunk
                    return
                body={**body,"input":history}
                if manual_skill and round_index == 0:
                    body = {**body, "tool_choice": "auto"}
                    if not has_session:
                        body["parallel_tool_calls"] = False
                    elif had_parallel:
                        body["parallel_tool_calls"] = orig_parallel
                    else:
                        body.pop("parallel_tool_calls", None)
                if duplicate_streak>=2:
                    # Keep ordinary client tools enabled. Give the model a chance
                    # to answer from the results instead of spinning on media.
                    body={**body,"tools":[t for t in body.get("tools",[]) if not isinstance(t,dict) or t.get("name") not in definitions]}
                    logger.warning("FCC native media tools temporarily disabled after repeated duplicate calls")
                round_index += 1
        finally:
            fcc_video.unbind_request_session(req_id)

    async def _run_stream_once(
        self,
        body: JsonObject,
        *,
        request_id: str | None,
        response_model: str,
        presenter_factory: ResponsesPresenterFactory,
        endpoint_context: EndpointContext | None = None,
        extra_headers: Mapping[str, str] | None = None,
        reasoning_correction: ReasoningCorrection | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[str]:
        execution = self._admission.start_execution(request_id=request_id)
        outcome = ResponsesExecutionOutcome()
        endpoint = (
            RequestEndpoint(endpoint_context) if endpoint_context is not None else None
        )
        request_client = OpenAIRequestClient(self._endpoint_transport)
        provider_stream = self._run_execution(
            body,
            reasoning_correction=reasoning_correction,
            request_id=request_id,
            response_model=response_model,
            presenter_factory=presenter_factory,
            execution=execution,
            outcome=outcome,
            endpoint=endpoint,
            request_client=request_client,
            extra_headers=extra_headers,
            continuation=continuation,
        )
        try:
            async for event in provider_stream:
                yield event
        except asyncio.CancelledError:
            raise
        except Exception as error:
            execution.fail(error)
            raise
        else:
            if outcome.failure is None:
                execution.succeed()
            else:
                execution.fail(outcome.failure)
        finally:
            try:
                await maybe_await_aclose(provider_stream)
            finally:
                try:
                    await request_client.aclose()
                finally:
                    execution.abandon()

    async def _run_execution(
        self,
        body: JsonObject,
        *,
        request_id: str | None,
        response_model: str,
        presenter_factory: ResponsesPresenterFactory,
        execution: ProviderExecution,
        outcome: ResponsesExecutionOutcome,
        endpoint: RequestEndpoint | None = None,
        request_client: OpenAIRequestClient,
        extra_headers: Mapping[str, str] | None = None,
        reasoning_correction: ReasoningCorrection | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[str]:
        recovery = RecoveryController(execution.delivery)
        request_recovery = RequestRecovery(
            execution, endpoint=endpoint, stream=recovery
        )
        corrections = RequestCorrections("responses", reasoning_correction)
        continuation_request = ContinuationRequest("responses")
        operation_kind = ProviderOperationKind.GENERATION
        if continuation is not None:
            body = continuation_request.build(
                body, continuation.text, continuation.thinking
            )
            operation_kind = ProviderOperationKind.CONTINUATION
        trace_event(
            stage="provider",
            event="provider.request.sent",
            source="provider",
            provider=self._provider_name,
            request_id=request_id,
            execution_id=execution.execution_id,
            gateway_model=response_model,
            downstream_model=body.get("model"),
            transport="responses",
        )

        source: SourceRecoveryState | None = None
        while execution.can_attempt:
            normal_stop_seen = False
            source = SourceRecoveryState(execution, previous=source)
            presenter = presenter_factory(
                operation_kind is ProviderOperationKind.GENERATION
            )
            start_events = tuple(presenter.start())
            presenter_started = False
            adapt_event = (
                self._event_adapter_factory()
                if self._event_adapter_factory is not None
                else None
            )

            scope: ProviderAttemptScope | None = None
            stream_opened = False
            provider_usage: Mapping[str, object] | None = None
            try:
                client = (
                    request_client.for_endpoint(self._client, await endpoint.resolve())
                    if endpoint is not None
                    else self._client
                )
                origin = replay_origin(
                    self._provider_name,
                    "responses",
                    str(body["model"]),
                    client=client,
                    endpoint=endpoint.snapshot if endpoint is not None else None,
                )
                sent_body = prepare_history(body, origin)
                sent_body = await prepare_outbound_context(
                    "responses", sent_body, self._provider_name
                )
                prompt_cache_injected = False
                if self._provider_name.lower() == "openai" and "session-id" not in (extra_headers or {}):
                    with_cache = add_explicit_prompt_cache_breakpoint(sent_body)
                    prompt_cache_injected = with_cache != sent_body
                    sent_body = with_cache
                attempt = await execution.open_attempt(operation_kind)
                scope = ProviderAttemptScope(
                    attempt,
                    provider_name=self._provider_name,
                    request_id=request_id,
                )
                sdk_stream = await self._create_sdk_stream(
                    sent_body,
                    client=client,
                    request_client=request_client,
                    extra_headers=extra_headers,
                )
                stream = scope.retain(OpenAIStreamAdapter(sdk_stream))
                stream_opened = True

                async for upstream_event in stream:
                    normal_stop_seen |= upstream_event.type in {
                        "response.completed",
                        "response.incomplete",
                    }
                    if not scope.attempt.accepted:
                        await scope.attempt.accept()
                    if not presenter_started:
                        presenter_started = True
                        for event in start_events:
                            for held in recovery.push(event):
                                yield held
                    payload = cast(
                        JsonObject,
                        upstream_event.to_dict(mode="json"),
                    )
                    failed = upstream_event.type in {
                        "response.failed",
                        "error",
                        "response.error",
                    }
                    context_exceeded = reports_context_window_incomplete(
                        upstream_event.type, payload
                    )
                    # Failed snapshots constrain recovery without replacing the
                    # provider's own error with an output-eligibility failure.
                    source.observe(
                        "responses",
                        payload,
                        continuing=operation_kind is ProviderOperationKind.CONTINUATION
                        and not (failed or context_exceeded),
                    )
                    if failed:
                        stream_failure = responses_stream_failure_from_event(
                            upstream_event.type,
                            payload,
                        )
                        if adapt_event is not None:
                            try:
                                stream_failure.payload = adapt_event(
                                    upstream_event.type, payload
                                )
                            except RetryableProviderProtocolError:
                                # Preserve the upstream failure classification.
                                # Synthesize the terminal event if partial output
                                # cannot retain a consistent public identity.
                                stream_failure.payload = None
                        raise stream_failure
                    if context_exceeded:
                        raise context_window_exceeded_provider_failure()
                    if adapt_event is not None:
                        payload = adapt_event(upstream_event.type, payload)
                    response = payload.get("response")
                    if (
                        isinstance(response, dict)
                        and isinstance(response.get("model"), str)
                        and response["model"]
                    ):
                        origin = replace(origin, model=response["model"])
                    if isinstance(response, dict) and isinstance(response.get("usage"), dict):
                        provider_usage = response["usage"]
                    if not isinstance(presenter, NativeResponsesPresenter) and not getattr(presenter,"native_protocol",False):
                        payload = preserve_responses_reasoning(payload, origin)
                    for event in presenter.feed(upstream_event.type, payload):
                        for held in recovery.push(event):
                            yield held
                    if presenter.completed:
                        break
                if not presenter.completed:
                    raise _TruncatedResponsesStream(
                        "Provider Responses stream ended without a terminal event."
                    )
                for event in recovery.flush():
                    yield event
                actual_input = _usage_number(provider_usage, "input_tokens")
                cached_input = (
                    _usage_number(
                        provider_usage.get("input_tokens_details"), "cached_tokens"
                    ) if provider_usage is not None else None
                )
                cache_write_input = (
                    _usage_number(
                        provider_usage.get("input_tokens_details"), "cache_write_tokens"
                    ) if provider_usage is not None else None
                )
                output_count = (
                    _usage_number(provider_usage, "output_tokens")
                    if provider_usage is not None else None
                )
                total_count = (
                    _usage_number(provider_usage, "total_tokens")
                    if provider_usage is not None else None
                )
                await record_provider_usage(
                    provider=self._provider_name,
                    model=str(sent_body.get("model", "unknown")),
                    protocol="responses",
                    actual_input_tokens=actual_input,
                    normal_input_tokens=(
                        actual_input - cached_input
                        if actual_input is not None and cached_input is not None
                        and 0 <= cached_input <= actual_input else None
                    ),
                    cached_input_tokens=cached_input,
                    cache_creation_input_tokens=cache_write_input,
                    output_tokens=output_count,
                    total_tokens=total_count,
                )
                context_estimate = current_context_input_estimate()
                trace_event(
                    stage="provider",
                    event="provider.response.completed",
                    source="provider",
                    provider=self._provider_name,
                    request_id=request_id,
                    transport="responses",
                    actual_input_tokens=actual_input,
                    context_input_estimate_tokens=context_estimate,
                    context_input_estimate_delta=(
                        actual_input - context_estimate
                        if actual_input is not None and context_estimate is not None
                        else None
                    ),
                    normal_input_tokens=(
                        actual_input - cached_input
                        if actual_input is not None and cached_input is not None
                        and 0 <= cached_input <= actual_input else None
                    ),
                    cached_input_tokens=cached_input,
                    cache_hit_fraction=(
                        cached_input / actual_input
                        if actual_input is not None and actual_input > 0
                        and cached_input is not None and 0 <= cached_input <= actual_input
                        else None
                    ),
                    output_tokens=(
                        _usage_number(provider_usage, "output_tokens")
                        if provider_usage is not None else None
                    ),
                    total_tokens=(
                        _usage_number(provider_usage, "total_tokens")
                        if provider_usage is not None else None
                    ),
                )
                return
            except asyncio.CancelledError, GeneratorExit:
                raise
            except Exception as raw_error:
                error = _effective_error(raw_error)
                if scope is not None:
                    corrected_body = await request_recovery.retry_request(
                        error,
                        provider_authentication_status(error),
                        scope.attempt,
                        body,
                        operation_kind=operation_kind,
                        normal_stop_seen=normal_stop_seen,
                        propose_correction=partial(
                            corrections.next_body,
                            raw_error,
                            body,
                            sent_body=sent_body,
                            reasoning_error=raw_error,
                            after_common=partial(
                                self._provider_retry_body,
                                raw_error,
                                body,
                                sent_body,
                                prompt_cache_injected=prompt_cache_injected,
                            ),
                        ),
                    )
                    if corrected_body is not None:
                        body = corrected_body
                        recovery.discard()
                        continue
                attempt_failure = None
                if scope is not None and not scope.attempt.accepted:
                    attempt_failure = await scope.attempt.fail(error)
                if attempt_failure is not None and attempt_failure.retry_allowed:
                    recovery.discard()
                    _trace_early_retry(
                        provider_name=self._provider_name,
                        request_id=request_id,
                        execution=execution,
                    )
                    continue

                retryable = (
                    attempt_failure.retryable
                    if attempt_failure is not None
                    else is_retryable_stream_error(error)
                )
                decision = recovery.advance_failure(
                    retryable=retryable,
                    stream_opened=stream_opened,
                    generated_output=recovery.committed,
                    complete_tool_salvageable=False,
                    attempts_remaining=execution.attempts_remaining,
                    normal_stop_seen=normal_stop_seen,
                )
                if decision.action is RecoveryFailureAction.EARLY_RETRY:
                    recovery.discard()
                    _trace_early_retry(
                        provider_name=self._provider_name,
                        request_id=request_id,
                        execution=execution,
                    )
                    continue

                if scope is not None:
                    await scope.aclose(active_error=error)
                recovered = public_recovery(
                    execution,
                    body=body,
                    request=continuation_request,
                    retryable=decision.retryable,
                    normal_stop_seen=normal_stop_seen,
                    source=source,
                )
                if recovered is not None:
                    recovery.discard()
                    if recovered.body is None:
                        return
                    body = recovered.body
                    operation_kind = ProviderOperationKind.CONTINUATION
                    corrections = RequestCorrections("responses", reasoning_correction)
                    continue

                failure = classify_provider_failure(
                    error,
                    provider_name=self._provider_name,
                    read_timeout_s=self._read_timeout_s,
                    request_id=request_id,
                )
                trace_event(
                    stage="provider",
                    event="provider.response.error",
                    source="provider",
                    provider=self._provider_name,
                    request_id=request_id,
                    transport="responses",
                    exc_type=type(error).__name__,
                    failure_kind=failure.kind.value,
                    status_code=failure.status_code,
                    provider_retryable=failure.retryable,
                )
                if execution.delivery is not None:
                    recovery.discard()
                    raise public_stream_failure(
                        failure,
                        source=source,
                        body=body,
                        protocol="responses",
                        normal_stop_seen=normal_stop_seen,
                        responses_failure_payload=presenter.failure_payload(
                            raw_error, failure
                        ),
                    ) from raw_error
                if not decision.committed:
                    recovery.discard()
                    raise failure from raw_error
                for event in presenter.terminal_failure(raw_error, failure):
                    yield event
                if presenter.terminal_failure_completes_wire:
                    outcome.failure = failure
                    return
                raise failure from raw_error
            finally:
                if scope is not None:
                    await scope.aclose(active_error=sys.exception())

        if execution.last_failure is not None:
            raise execution.last_failure
        raise RuntimeError("Responses execution ended without a terminal result.")

    def _provider_retry_body(
        self,
        error: Exception,
        body: JsonObject,
        sent_body: JsonObject,
        used_retry_kinds: set[str],
        *,
        prompt_cache_injected: bool = False,
    ) -> JsonObject | None:
        if (
            (prompt_cache_injected or "prompt_cache_options" in sent_body)
            and "prompt_cache_options" not in used_retry_kinds
            and is_prompt_cache_options_error(error)
        ):
            used_retry_kinds.add("prompt_cache_options")
            model_name = sent_body.get("model") or body.get("model")
            if isinstance(model_name, str) and model_name.strip():
                mark_explicit_prompt_cache_unsupported(model_name)
            return strip_explicit_prompt_cache(body)
        if self._request_correction is None:
            return None
        return self._request_correction(error, body, sent_body)

    async def _create_sdk_stream(
        self,
        body: JsonObject,
        *,
        client: AsyncOpenAI,
        request_client: OpenAIRequestClient,
        extra_headers: Mapping[str, str] | None = None,
    ) -> AsyncStream[ResponseStreamEvent]:
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise InvalidRequestError("Responses request model must not be empty.")
        input_value = cast(str | ResponseInputParam, body.get("input"))
        extra_body = {
            key: value
            for key, value in body.items()
            if key not in {"model", "input", "stream", "store"}
        }
        return await client.responses.create(
            model=model,
            input=input_value,
            stream=True,
            store=False,
            extra_body=extra_body or None,
            extra_headers={
                **(extra_headers or {}),
                **request_client.openai_headers(),
            }
            or None,
        )


def _effective_error(error: Exception) -> Exception:
    if not isinstance(error, ResponsesStreamFailure):
        return error
    message = (
        extract_upstream_error_detail(error).exception_text
        or "Provider response failed."
    )
    if is_context_window_error_code(error.code):
        return context_window_exceeded_provider_failure()
    auth_status = provider_authentication_status(error)
    if auth_status is not None:
        return ExecutionFailure(
            FailureKind.AUTHENTICATION
            if auth_status == 401
            else FailureKind.PERMISSION,
            auth_status,
            message,
            False,
        )
    code = (error.code or "").lower()
    if workspace_credit_limit(error):
        return ExecutionFailure(FailureKind.RATE_LIMIT, 429, "Your workspace is out of credits.", True)
    if "rate" in code or "429" in code:
        return ExecutionFailure(FailureKind.RATE_LIMIT, 429, message, True)
    if any(marker in code for marker in ("overload", "capacity", "529")):
        return ExecutionFailure(FailureKind.OVERLOADED, 529, message, True)
    retryable = any(
        marker in code for marker in ("server", "internal", "unavailable", "timeout")
    )
    return ExecutionFailure(FailureKind.UPSTREAM, 502, message, retryable)


def _usage_number(value: object, key: str) -> int | None:
    if not isinstance(value, Mapping):
        return None
    number = value.get(key)
    return number if isinstance(number, int) and not isinstance(number, bool) else None


_DEFERRED_TERMINAL_EVENTS = frozenset({
    "response.completed",
    "response.incomplete",
    "response.failed",
    "error",
    "response.error",
})


async def _mask_stream_delivery(stream: AsyncIterator[str]) -> AsyncIterator[str]:
    """Run continuation rounds without mutating PublicResponseStream's attempt revision."""
    iterator = stream.__aiter__()
    try:
        while True:
            try:
                with bind_stream_delivery(None):
                    chunk = await anext(iterator)
            except StopAsyncIteration:
                return
            yield chunk
    finally:
        with bind_stream_delivery(None):
            await maybe_await_aclose(iterator)


def _parse_sse_chunk(chunk: str) -> tuple[str, dict | None]:
    kind = ""
    data_line = None
    for line in chunk.splitlines():
        if line.startswith("event:"):
            kind = line[6:].strip()
        elif line.startswith("data:"):
            data_line = line[5:].strip()
    if data_line is None or data_line == "[DONE]":
        return kind, None
    try:
        parsed = json.loads(data_line)
    except ValueError:
        return kind, None
    if isinstance(parsed, dict) and not kind:
        raw_type = parsed.get("type")
        if isinstance(raw_type, str):
            kind = raw_type
    return kind, parsed if isinstance(parsed, dict) else None


def _rewrite_continuation_chunk(
    kind: str,
    data: dict,
    *,
    output_offset: int,
    last_seq: int,
    response_id: str | None = None,
    prepend_output: list[dict] | None = None,
) -> tuple[str, int]:
    patched = dict(data)
    if isinstance(patched.get("output_index"), int) and output_offset:
        patched["output_index"] = patched["output_index"] + output_offset
    response = patched.get("response")
    if isinstance(response, dict) and (response_id or prepend_output):
        response = dict(response)
        if response_id:
            response["id"] = response_id
        if prepend_output and isinstance(response.get("output"), list):
            response["output"] = [*prepend_output, *response["output"]]
        patched["response"] = response
    if isinstance(patched.get("sequence_number"), int):
        last_seq += 1
        patched["sequence_number"] = last_seq
    prefix = f"event: {kind}\n" if kind else ""
    return f"{prefix}data: {json.dumps(patched, ensure_ascii=False)}\n\n", last_seq


def _rewrite_mixed_chunk(
    kind: str,
    data: dict,
    *,
    hidden_indices: set[int],
    hidden_ids: set[str],
    local_names: Mapping[str, object],
    local_call_ids: set[str],
    output_offset: int,
    last_seq: int,
    response_id: str | None = None,
    prepend_output: list[dict] | None = None,
) -> tuple[str | None, int]:
    item = data.get("item")
    if isinstance(item, dict) and (
        (
            item.get("type") in ("function_call", "custom_tool_call")
            and item.get("name") in local_names
        )
        or item.get("call_id") in local_call_ids
    ):
        return None, last_seq
    idx = data.get("output_index")
    if (isinstance(idx, int) and idx in hidden_indices) or data.get("item_id") in hidden_ids:
        return None, last_seq
    patched = dict(data)
    if isinstance(idx, int):
        shifted = idx - sum(h < idx for h in hidden_indices) + output_offset
        patched["output_index"] = shifted
    response = patched.get("response")
    if isinstance(response, dict):
        response = dict(response)
        if response_id:
            response["id"] = response_id
        if isinstance(response.get("output"), list):
            filtered = [
                entry
                for entry in response["output"]
                if not (
                    isinstance(entry, dict)
                    and (
                        entry.get("name") in local_names
                        or entry.get("call_id") in local_call_ids
                    )
                )
            ]
            response["output"] = [*prepend_output, *filtered] if prepend_output else filtered
        patched["response"] = response
    if isinstance(patched.get("sequence_number"), int):
        last_seq += 1
        patched["sequence_number"] = last_seq
    prefix = f"event: {kind}\n" if kind else ""
    return f"{prefix}data: {json.dumps(patched, ensure_ascii=False)}\n\n", last_seq


def _trace_early_retry(
    *,
    provider_name: str,
    request_id: str | None,
    execution: ProviderExecution,
) -> None:
    trace_event(
        stage="provider",
        event="provider.recovery.early_retry",
        source="provider",
        provider=provider_name,
        request_id=request_id,
        transport="responses",
        attempts_started=execution.attempts_started,
        max_attempts=execution.max_attempts,
    )
