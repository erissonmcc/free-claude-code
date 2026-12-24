"""Server-owned coding sessions, independent of HTTP and browser lifetimes."""

import base64
import inspect
import hashlib
import json
import re
import secrets
import time
import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from loguru import logger

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.application.readiness import InitializationWait
from free_claude_code.application.session_events import (
    EventPublisher,
    EventSubscription,
)
from free_claude_code.config.paths import linked_project_cwd
from free_claude_code import graphics as chart_feedback
from free_claude_code.core import rate_limit_wait
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.visual_preview_delivery import HEADER as VISUAL_PREVIEW_HEADER, issue_visual_preview

from . import cli_history
from .activity import _description
from .attachments import IMAGE_EXTENSIONS, VIDEO_SUFFIXES, SessionAttachments, image_attachment_inputs
from .models import (
    ACTIVE_RUN_STATUSES,
    CodeCatalog,
    CodeConflictError,
    CodeDetail,
    CodeItem,
    CodeNotFoundError,
    CodePage,
    CodePrompt,
    CodeRun,
    CodeSession,
    CodeUnavailableError,
    CodeValidationError,
    now_ms,
    HarnessEvent,
    ItemUpdate,
    NativeHistoryMissing,
    NativeThread,
    RunStatus,
)
from .ports import CodeStore, HarnessConnection, HarnessFactory, HarnessSelection
from .state import SessionProgress, SessionState


@dataclass(slots=True)
class _SessionGate:
    on_idle: Callable[[], None]
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0

    async def __aenter__(self) -> _SessionGate:
        self.users += 1
        try:
            await self.lock.acquire()
        except BaseException:
            self.users -= 1
            self.on_idle()
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        self.lock.release()
        self.users -= 1
        self.on_idle()


@dataclass(slots=True)
class _SessionRuntime:
    state: SessionState
    lock: _SessionGate
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    graphics_signal: asyncio.Event = field(default_factory=asyncio.Event)
    instant_run_id: str | None = None
    instant_stop: asyncio.Event = field(default_factory=asyncio.Event)
    instant_progress_at: float = 0.0
    graphics_context: tuple[str, str] | None = None
    graphics_steers: list[str] = field(default_factory=list)
    connection: HarnessConnection | None = None
    connection_cwd: str | None = None
    generation: str | None = None
    job: asyncio.Task[None] | None = None
    flush_task: asyncio.Task[None] | None = None
    interrupt_task: asyncio.Task[None] | None = None
    interrupt_for: str | None = None
    loaded_thread_id: str | None = None
    storage_failed: bool = False
    failure_task: asyncio.Task[None] | None = None
    deleted: bool = False
    last_activity: tuple[str, str, str] | None = None
    quota_task: asyncio.Task[None] | None = None
    subagent_quota_task: asyncio.Task[None] | None = None
    waiting_subagents: set[str] = field(default_factory=set)
    rate_limit_waits: set[tuple[str, str]] = field(default_factory=set)
    persistent_minutes: int | None = None
    graphics_delivery_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    work_visuals: dict[str, bytes] = field(default_factory=dict)
    restart_candidate: str | None = None


def _restart_boundary_clear(owner: _SessionRuntime, run: CodeRun) -> bool:
    # Text/reasoning may stream across a boundary; an outstanding operation
    # may already have effects that the native history cannot yet confirm.
    return not (owner.state.pending or owner.state.active_review_ids(owner.generation)) and not any(
        item.run_id == run.id and (
            item.detail == "uncertain" and item.kind == "user"
            or not item.complete and item.kind not in {"reasoning", "text"}
        ) for item in owner.state.items.values()
    )


def _can_continue(run: CodeRun) -> bool:
    return run.status == "interrupted" or (
        run.status == "failed" and bool(run.native_turn_id) and not run.stop_requested
    )


_NEW_TURN_QUOTA_ERROR = "A cota acabou. Este turno ainda não começou."
_NEW_TURN_QUOTA_POLL_SECONDS = 60.0


def _new_turn_quota_offer(reset: int | None, minutes: int | None, paths: Sequence[Path] = ()) -> JsonObject:
    return {
        "fcc_waiting_quota": True, "fcc_new_turn_quota": "offered",
        "fcc_quota_reset_at_ms": reset, "fcc_persistent_minutes": minutes,
        # Use actual resolved attachments, not file names inferred from user text.
        "fcc_quota_attachments": [p.stem for p in paths],
    }


_QUOTA_WAIT_LABEL = "Aguardando renovação da cota…"
_SUBAGENT_QUOTA_WAIT_LABEL = "Subagente aguardando renovação da cota…"
_QUOTA_RESUME_INITIAL_DELAY = 60.0
_WORK_CLOCK_CHECKPOINT_SECONDS = 15.0


def _quota_failure(message: str | None, details: JsonObject | None = None) -> bool:
    """Only resume after an explicit temporary rate/usage-limit failure."""
    text = (message or "").lower()
    # Never retry a permanent billing/credential error as a quota reset.
    if any(word in text for word in ("insufficient_quota", "billing", "invalid api key",
                                     "account deactivated", "permission denied")):
        return False
    info = (details or {}).get("codexErrorInfo")
    if isinstance(info, dict):
        for key in ("responseTooManyFailedAttempts", "responseStreamConnectionFailed",
                    "responseStreamDisconnected", "httpConnectionFailed"):
            value = info.get(key)
            if isinstance(value, dict) and value.get("httpStatusCode") == 429:
                return True
        if "usageLimitExceeded" in info:
            return True
    elif info == "usageLimitExceeded":
        return True
    return bool(re.search(r"\b(?:http|status(?: code)?|status:)\s*[:=]?\s*429\b", text)
                or "429 too many requests" in text
                or "usage_limit_reached" in text or "usage limit has been reached" in text
                or "rate_limit_error" in text or "rate_limit_exceeded" in text
                or "rate limit reached" in text
                # With every account rate-limited the proxy retries until its
                # progress timeout and reports a 504 instead of the upstream 429.
                # quota_resume_delay() verifies real availability before resuming.
                or "made no progress for" in text)


class CodeService:
    def __init__(
        self,
        store: CodeStore,
        harness: HarnessFactory | dict[str, HarnessFactory],
        *,
        default_harness: str = "codex",
        attachments: SessionAttachments | None = None,
        quota_resume_delay: Callable[[], Coroutine[Any, Any, float | None]] | None = None,
        new_turn_quota: Callable[[], Coroutine[Any, Any, tuple[bool | None, int | None]]] | None = None,
        restart_ready: asyncio.Event | None = None,
    ) -> None:
        self._store = store
        self._quota_resume_delay = quota_resume_delay
        self._new_turn_quota = new_turn_quota
        self._cli_sessions: dict[str, CodeSession] = {}
        self._attachments = attachments or SessionAttachments()
        self._harnesses = harness if isinstance(harness, dict) else {default_harness: harness}
        self._default_harness = default_harness
        self._owners: dict[str, _SessionRuntime] = {}
        self._gates: dict[str, _SessionGate] = {}
        self._version = 0
        self._events = EventPublisher()
        self._remove_wait_listener = rate_limit_wait.add_listener(self._on_rate_limit_wait)
        self._restart_ready = restart_ready
        self._restart_dispatch: asyncio.Task[None] | None = None
        self.epoch = str(uuid.uuid4())
        self._commands: set[asyncio.Task] = set()
        self._jobs: set[asyncio.Task] = set()
        self._accepting = False
        self._started = False
        self._stopping = False
        self._start_task: asyncio.Task[None] | None = None
        self._storage_state = "starting"
        self._message: str | None = "Code sessions is starting."
        self._close_task: asyncio.Task[None] | None = None
        self._instant_fallback_efforts: dict[str, str] = {}
        self._clock_checkpoint_task: asyncio.Task[None] | None = None

    def _ensure_start(self) -> asyncio.Task[None]:
        if self._start_task is None:
            self._start_task = asyncio.create_task(self._start())
        return self._start_task

    async def start(self) -> None:
        await asyncio.shield(self._ensure_start())

    def storage_status(self) -> JsonObject:
        return {"state": self._storage_state, "message": self._message}

    async def _wait_for_store(self) -> None:
        if self._started:
            return
        if self._stopping:
            raise CodeUnavailableError("Code sessions is stopping.")
        try:
            await InitializationWait().wait(self._ensure_start())
        except ApplicationUnavailableError as exc:
            raise CodeUnavailableError(exc.message) from None
        self._require_available()

    async def _start(self) -> None:
        if self._started:
            return
        try:
            await self._store.start()
            pending = await self._store.pending_deletions()
            quota_waits = await self._store.waiting_quota_sessions()
            restarts = await self._store.claim_restart_continuations()
            self._started = True
        except Exception as exc:
            await self._store.close()
            self._started = False
            self._message = _error_message(exc)
            self._storage_state = "failed"
            return
        except BaseException:
            await self._store.close()
            raise
        if self._stopping:
            return
        self._accepting = True
        self._storage_state = "ready"
        self._message = None
        self._clock_checkpoint_task = asyncio.create_task(
            self._checkpoint_work_clocks(), name="fcc-work-clock-checkpoint",
        )
        for session in pending:
            owner = await self._owner(session.id)
            owner.finished = asyncio.Event()
            owner.job = self._job(self._delete_native(owner, reconcile=True))
        for session_id in quota_waits:
            owner = await self._owner(session_id)
            async with self._locked(owner):
                run = owner.state.run
                if run is None or not owner.state.busy:
                    continue
                if run.error_details.get("fcc_new_turn_quota") == "offered":
                    continue  # Persisted but never enrolled; boot must not grant consent.
                if run.error_details.get("fcc_new_turn_quota") == "scheduled" and self._new_turn_quota is not None:
                    owner.quota_task = self._job(self._wait_for_new_turn(owner, run.id))
                elif self._quota_resume_delay is not None and not run.error_details.get("fcc_new_turn_quota"):
                    owner.waiting_subagents.update(
                        tid for tid in run.error_details.get("fcc_waiting_subagents", ())
                        if isinstance(tid, str) and tid
                    )
                    owner.quota_task = self._job(self._wait_for_quota(owner, run.id))
                else:
                    await self._finish_locked(owner, "interrupted", "A retomada automática de cota não está disponível.")

        if restarts:
            self._restart_dispatch = self._job(self._dispatch_restarts(restarts))

    async def _dispatch_restarts(self, restarts: tuple[tuple[str, str, int, int | None], ...]) -> None:
        if self._restart_ready is not None:
            await self._restart_ready.wait()
        if self._stopping:
            return
        for session_id, run_id, revision, minutes in restarts:
            self._job(self._resume_after_restart(session_id, run_id, revision, minutes))

    async def _resume_after_restart(
        self, session_id: str, run_id: str, revision: int, minutes: int | None,
    ) -> None:
        async def ignore_history_event(event: HarnessEvent) -> None:
            pass

        try:
            if self._stopping:
                return
            owner = await self._owner(session_id)
            session = owner.state.session
            parent = await self._store.latest_run(session_id)
            if (session.revision != revision or not session.native_thread_id or
                    not parent or parent.id != run_id or not parent.native_turn_id):
                return
            # Shutdown acknowledged interruption; check the native log did
            # not advance independently while FCC was offline.
            history = await self._factory(session.harness).open_history(session.cwd, ignore_history_event)
            try:
                native = await history.read_thread(session.native_thread_id)
            finally:
                await history.close()
            if (native.id != session.native_thread_id or not native.turns or
                    native.turns[-1].id != parent.native_turn_id or
                    native.turns[-1].status != "interrupted"):
                return
            # Same epoch/revision, latest-run check and empty/native input
            # as the app's Continue button. No new user message or replay.
            await self._send(session_id, str(uuid.uuid4()), revision, "", self.epoch,
                             continue_of=run_id, persistent_minutes=minutes,
                             restart_parent=parent)
        except Exception as exc:
            # Never retry a failed admission across future boots.
            logger.warning("Server-restart continuation not admitted: {}", type(exc).__name__)

    def _factory(self, harness: str) -> HarnessFactory:
        try:
            return self._harnesses[harness]
        except KeyError:
            raise CodeValidationError("Choose a supported coding agent.") from None

    def availability(self, harness: str = "codex") -> tuple[bool, str | None]:
        if not self._accepting:
            return False, self._message
        return self._factory(harness).availability()

    def catalog(self, harness: str = "codex") -> CodeCatalog:
        return self._factory(harness).catalog()

    def begin_shutdown(self) -> None:
        if not self._stopping and self._started:
            # The local model proxy itself is an HTTP request. Signal Codex
            # before Uvicorn drains/cancels it, not only at lifespan teardown.
            for owner in tuple(self._owners.values()):
                run = owner.state.run
                if (run and run.status == "running" and not run.stop_requested
                        and owner.state.session.harness == "codex" and run.native_turn_id
                        and not owner.storage_failed and not run.error_details.get("fcc_waiting_quota")):
                    self._job(self._interrupt_for_shutdown(owner.state.session.id, run.id))
        self._stopping = True
        if self._clock_checkpoint_task is not None:
            self._clock_checkpoint_task.cancel()
        if self._restart_dispatch is not None:
            self._restart_dispatch.cancel()
        self._storage_state = "stopping"
        self._accepting = False
        self._message = "Code sessions is stopping."
        self._events.disconnect_subscribers()

    async def _interrupt_for_shutdown(self, session_id: str, run_id: str) -> None:
        try:
            await self._stop(session_id, run_id, shutting_down=True)
        except Exception as exc:
            # Final teardown owns the fallback and its storage-failure reporting.
            logger.warning("Early shutdown interrupt not confirmed: {}", type(exc).__name__)

    async def close(self) -> None:
        self._remove_wait_listener()
        self.begin_shutdown()
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close(), name="fcc-code-close")
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        if self._clock_checkpoint_task is not None:
            await asyncio.gather(self._clock_checkpoint_task, return_exceptions=True)
        if self._start_task is not None:
            if not self._start_task.done():
                self._start_task.cancel()
            await asyncio.gather(self._start_task, return_exceptions=True)
        if self._commands:
            await asyncio.gather(*tuple(self._commands), return_exceptions=True)
        owners = tuple(self._owners.values())
        for owner in owners:
            if owner.subagent_quota_task is not None:
                owner.subagent_quota_task.cancel()
                owner.subagent_quota_task = None
            if (
                owner.state.busy
                and owner.state.run is not None
                and owner.state.run.error_details.get("fcc_waiting_quota") is True
                and not owner.state.run.stop_requested
            ):
                if owner.quota_task is not None:
                    owner.quota_task.cancel()
                    owner.quota_task = None
                owner.finished.set()
                continue
            if (
                owner.state.busy
                and owner.state.run is not None
                and not owner.storage_failed
            ):
                try:
                    await self._stop(
                        owner.state.session.id, owner.state.run.id, shutting_down=True
                    )
                except Exception as exc:
                    self._mark_storage_failed(owner, "stop_run", exc)
                    await self._close_connection(owner)
                    self._notify_storage_failure(owner)
        jobs = [owner.job for owner in owners if owner.job is not None]
        if jobs:
            await asyncio.wait(jobs, timeout=5)
        await asyncio.gather(*(self._close_connection(owner) for owner in owners))
        for owner in owners:
            async with self._locked(owner):
                if (
                    owner.state.busy and not owner.storage_failed
                    and not (owner.state.run is not None
                             and owner.state.run.error_details.get("fcc_waiting_quota") is True
                             and not owner.state.run.stop_requested)
                ):
                    try:
                        await self._finish_locked(
                            owner,
                            "interrupted",
                            "FCC stopped before this turn finished.",
                        )
                    except Exception as exc:
                        self._mark_storage_failed(owner, "finish_run", exc)
                        self._notify_storage_failure(owner)
        if self._jobs:
            await asyncio.gather(*tuple(self._jobs), return_exceptions=True)
        self._events.close()
        await self._store.close()
        self._started = False
        self._message = "Code sessions is stopped."

    async def _command[T](self, work: Coroutine[object, object, T]) -> T:
        task = asyncio.create_task(work)
        self._commands.add(task)
        task.add_done_callback(self._command_done)
        return await asyncio.shield(task)

    def _command_done(self, task: asyncio.Task) -> None:
        self._commands.discard(task)
        if not task.cancelled():
            task.exception()

    def _job(self, work: Coroutine[object, object, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work)
        self._jobs.add(task)
        task.add_done_callback(self._job_done)
        return task

    def _job_done(self, task: asyncio.Task) -> None:
        self._jobs.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.warning(
                "Code session task failed: exc_type={}", type(error).__name__
            )

    def _require_available(self) -> None:
        if not self._accepting:
            raise CodeUnavailableError(self._message or "Code sessions is unavailable.")

    def _require_available_for(self, harness: str) -> None:
        self._require_available()
        available, message = self._factory(harness).availability()
        if not available:
            raise CodeUnavailableError(message or f"{harness} is unavailable.")

    def _gate(self, session_id: str) -> _SessionGate:
        if session_id not in self._gates:
            self._gates[session_id] = _SessionGate(
                lambda: self._discard_gate(session_id)
            )
        return self._gates[session_id]

    def _discard_gate(self, session_id: str) -> None:
        gate = self._gates.get(session_id)
        if gate is not None and not gate.users and session_id not in self._owners:
            del self._gates[session_id]

    @asynccontextmanager
    async def _locked(self, owner: _SessionRuntime) -> AsyncIterator[None]:
        async with owner.lock:
            try:
                yield
            finally:
                if not owner.storage_failed:
                    owner.state.prune()

    async def _owner(self, session_id: str) -> _SessionRuntime:
        await self._wait_for_store()
        _validate_id(session_id)
        async with self._gate(session_id) as gate:
            owner = self._owners.get(session_id)
            if owner is None:
                seed = await self._store.execution_seed(session_id)
                owner = _SessionRuntime(
                    SessionState(
                        seed.session,
                        seed.run,
                        seed.items,
                        seed.prompts,
                        seed.runs,
                        sequence=seed.sequence,
                    ),
                    gate,
                )
                if not owner.state.busy:
                    owner.finished.set()
                self._owners[session_id] = owner
        if owner.deleted:
            raise CodeNotFoundError("Code session was deleted.")
        return owner

    async def create_session(
        self, session_id: str, cwd: str, harness: str | None = None
    ) -> CodeSession:
        return await self._command(
            self._create(session_id, cwd, harness or self._default_harness)
        )

    async def _create(self, session_id: str, cwd: str, harness: str) -> CodeSession:
        await self._wait_for_store()
        self._require_available_for(harness)
        _validate_id(session_id)
        try:
            folder = Path(cwd).expanduser().resolve(strict=True)
            if not folder.is_dir():
                raise ValueError
        except OSError, ValueError, RuntimeError:
            raise CodeValidationError(
                "Choose an existing folder on the FCC computer."
            ) from None
        catalog = self.catalog(harness)
        session = await self._store.create(
            CodeSession(
                id=session_id,
                cwd=str(folder),
                model=catalog.default_model,
                harness=harness,
            )
        )
        owner = await self._owner(session.id)
        async with self._locked(owner):
            self._publish(owner, "session.updated")
        return session

    async def _prepare_turn(self, session: CodeSession, minutes: int | None) -> HarnessSelection:
        options = {}
        if minutes is not None:
            if session.harness != "codex" or session.reasoning_effort != "persistent":
                raise CodeValidationError("O prazo personalizado exige o modo Persistente do Codex.")
            options["persistent_minutes"] = minutes
        return await self._factory(session.harness).prepare(
            session.model, session.reasoning_effort, session.mode, session.service_tier, **options
        )

    async def regenerate(self, session_id: str, item_id: str, revision: int, search: bool = False, *, edited_text: str | None = None, persistent_minutes: int | None = None, attachment_ids: Sequence[str] = (), keep_existing_attachments: bool = True) -> CodeRun:
        return await self._command(self._regenerate(session_id, item_id, revision, search, edited_text, persistent_minutes, attachment_ids, keep_existing_attachments))

    async def _regenerate(self, session_id: str, item_id: str, revision: int, search: bool, edited_text: str | None, persistent_minutes: int | None, attachment_ids: Sequence[str], keep_existing_attachments: bool) -> CodeRun:
        owner = await self._owner(session_id)
        async with self._locked(owner):
            self._editable(owner, revision)
            owner.state.check_can_send()
            source = await self._sync_project_cwd_locked(owner)
            revision = source.revision
            item = await self._store.get_item(session_id, item_id)
            edit = edited_text is not None
            if item is None or item.kind != ("user" if edit else "text") or not item.complete:
                raise CodeValidationError("A mensagem selecionada não pode ser alterada.")
            if edit and item.raw.get("retry_of"):
                raise CodeValidationError("Selecione uma mensagem original para editar.")
            if not edit and (attachment_ids or not keep_existing_attachments):
                raise CodeValidationError("Anexos só podem ser alterados ao editar a mensagem original.")
            original = await self._store.get_run(session_id, item.run_id)
            if original is None:
                raise CodeValidationError("A solicitação original não foi encontrada.")
            selection = await self._prepare_turn(source, persistent_minutes)
            native = None
            can_fork_claude = (
                not edit and source.harness == "claude"
                and bool(source.native_thread_id)
                and bool(item.native_item_id)
                and not str(item.native_item_id).startswith("instant-")
            )
            if can_fork_claude:
                assert source.native_thread_id is not None and item.native_item_id is not None
                connection = await self._factory(source.harness).open_history(source.cwd, lambda event: self._event(owner, event))
                try:
                    native = await connection.fork_thread(source.native_thread_id, item.native_item_id, source.title, prompt=original.text)
                finally:
                    await connection.close()
            instruction = "\n\nPesquise na web antes de responder. Cite as fontes consultadas e seus links. Se não houver ferramenta de pesquisa disponível, informe essa limitação sem inventar fontes."
            visible_text = edited_text.strip() if edited_text is not None else None
            paths = (
                await self._attachments.resolve_prompt_attachments(session_id, original.text)
                if not edit or keep_existing_attachments else ()
            )
            if attachment_ids:
                additions = await self._attachments.resolve(session_id, list(attachment_ids))
                paths = tuple(dict.fromkeys((*paths, *additions)))
            if visible_text is not None and not (visible_text or paths):
                raise CodeValidationError("Informe o novo texto ou adicione um anexo.")
            text = visible_text if visible_text is not None else original.text
            if not edit and paths:
                text = text.rpartition("\n\nAttachments:\n")[0]
            text = text.removesuffix(instruction) + (instruction if search else "")
            if paths:
                text += "\n\nAttachments:\n" + "\n".join(str(path) for path in paths)
            if len(text) > 1_000_000:
                raise CodeValidationError("Informe uma mensagem de até 1.000.000 caracteres.")
            updated = source.model_copy(update={"native_thread_id": native.id if native else None,
                "native_permission_defaults": source.native_permission_defaults, "native_may_have_input": bool(native),
                "context_used_tokens": None, "revision": source.revision + 1})
            watermark = owner.state.next_sequence() - 1
            discarded_graphics_runs = [r.id for r in await self._store.runs(session_id) if r.ordinal >= original.ordinal]
            run = await self._store.regenerate(updated, revision, item_id, text, edited_message=visible_text)
            previous_connection = self._detach_connection_locked(owner)
            await asyncio.to_thread(chart_feedback.discard_run_feedback,"fcc:"+session_id,discarded_graphics_runs)
            seed = await self._store.execution_seed(session_id)
            owner.state = SessionState(seed.session, seed.run, seed.items, seed.prompts, seed.runs, sequence=max(seed.sequence, watermark))
            owner.loaded_thread_id = None
            owner.graphics_context = None
            owner.graphics_steers.clear()
            owner.finished = asyncio.Event()
            truncated_seq = item.sequence
            if not edit:
                user_seqs = [entry.sequence for entry in seed.items if entry.run_id == run.id and entry.kind == "user"]
                if user_seqs:
                    truncated_seq = min(user_seqs) + 1
            replacement = next(
                (entry for entry in seed.items if entry.run_id == run.id and entry.kind == "user"), None,
            ) if edit else None
            self._publish(owner, "session.rewound", truncated_sequence=truncated_seq,
                **({"item": replacement.model_dump(mode="json")} if replacement is not None else {}),
            )
            owner.persistent_minutes = persistent_minutes
            owner.job = self._job(self._work(owner, run.id, selection, paths))
        if previous_connection is not None:
            await previous_connection.close()
        return run

    async def fork_session(self, session_id: str, new_session_id: str, item_id: str, revision: int) -> CodeSession:
        return await self._command(self._fork(session_id, new_session_id, item_id, revision))

    async def _fork(self, session_id: str, new_session_id: str, item_id: str, revision: int) -> CodeSession:
        _validate_id(new_session_id)
        owner = await self._owner(session_id)
        async with self._locked(owner):
            self._editable(owner, revision)
            if owner.state.busy or owner.state.pending:
                raise CodeConflictError("Aguarde a conversa ficar ociosa para ramificar.")
            source = owner.state.session
            item = await self._store.get_item(session_id, item_id)
            if item is None or item.kind != "text" or not item.complete or not item.native_item_id:
                raise CodeValidationError("Esta resposta não tem um ponto de ramificação nativo disponível.")
            if source.harness != "claude" or not source.native_thread_id:
                raise CodeValidationError("Ramificação disponível apenas para conversas Claude com histórico nativo.")
            connection = await self._factory(source.harness).open_history(source.cwd, lambda event: self._event(owner, event))
            try:
                native = await connection.fork_thread(source.native_thread_id, item.native_item_id, source.title)
            finally:
                await connection.close()
            session = CodeSession(id=new_session_id, cwd=source.cwd, model=source.model,
                reasoning_effort=source.reasoning_effort, service_tier=source.service_tier, mode=source.mode, harness=source.harness,
                title=source.title, auto_title=False, native_thread_id=native.id,
                native_permission_defaults={}, native_may_have_input=True)
            session = await self._store.fork(session_id, revision, session, item_id)
        fork_owner = await self._owner(session.id)
        async with self._locked(fork_owner):
            self._publish(fork_owner, "session.updated")
        return session

    async def list_sessions(
        self, cursor: tuple[int, str] | None = None, limit: int = 25, query: str = "", *, include_cli: bool = False
    ) -> CodePage:
        await self._wait_for_store()
        page = await self._store.list_sessions(cursor, max(1, min(limit, 25)), query)
        last_user = dict(page.last_user_message_at)
        active_runs = dict(page.active_run_statuses)
        changed = False
        for session in page.sessions:
            owner = self._owners.get(session.id)
            if owner is None or owner.deleted:
                continue
            run = owner.state.run
            if run is not None and run.status in ACTIVE_RUN_STATUSES:
                active_runs[session.id] = run.status
            else:
                active_runs.pop(session.id, None)
            live_ts = _owner_last_user_message_at(owner)
            if live_ts is not None and live_ts > last_user.get(session.id, 0):
                last_user[session.id] = live_ts
                changed = True
        sessions = page.sessions
        if include_cli and not cursor and not query and "codex" in self._harnesses:
            candidates = await asyncio.to_thread(cli_history.discover, self.catalog("codex"))
            listed = {entry.id: entry for entry in sessions}
            for entry, _ in candidates:
                if await self._store.is_deleted(entry.id):
                    continue
                self._cli_sessions[entry.id] = entry
                listed.setdefault(entry.id, entry)
                last_user[entry.id] = max(last_user.get(entry.id, 0), entry.updated_at)
            sessions = tuple(listed.values())
            changed = True
        if changed:
            sessions = tuple(
                sorted(
                    sessions,
                    key=lambda s: (last_user.get(s.id, s.created_at), s.id),
                    reverse=True,
                )
            )
        return CodePage(sessions, page.next_cursor, last_user, active_runs)

    async def subscribe(
        self, last_event_id: str | None = None
    ) -> tuple[EventSubscription, JsonObject]:
        await self._wait_for_store()
        self._require_available()
        parsed_cursor: int | None = None
        epoch_mismatch = False
        if last_event_id:
            raw = last_event_id.strip()
            if ":" in raw:
                req_epoch, req_seq = raw.split(":", 1)
                if req_epoch != self.epoch:
                    epoch_mismatch = True
                elif req_seq.isdigit():
                    parsed_cursor = int(req_seq)
            elif raw.isdigit():
                parsed_cursor = int(raw)
        if epoch_mismatch:
            subscription = self._events.subscribe()
            replayed, resync_needed = (), True
        else:
            subscription, replayed, resync_needed = self._events.subscribe_from(
                parsed_cursor
            )
        summaries = [
            self._summary(owner)
            for owner in tuple(self._owners.values())
            if not owner.deleted
            and (
                owner.state.busy
                or owner.state.pending
                or owner.state.active_review_ids(owner.generation)
                or owner.state.session.status != "ready"
            )
        ]
        return subscription, {
            "epoch": self.epoch,
            "cursor": subscription.cursor,
            "resync_needed": resync_needed,
            "replayed": replayed,
            "sessions": summaries,
        }

    @property
    def cursor(self) -> int:
        return self._events.cursor

    async def get_detail(
        self,
        session_id: str,
        *,
        before: tuple[int, int] | None = None,
        include_item_ids: Sequence[str] = (),
    ) -> CodeDetail:
        await self._wait_for_store()
        _validate_id(session_id)
        if before is None and linked_project_cwd(session_id) is not None and session_id not in self._cli_sessions:
            await self.sync_project_cwd(session_id)
        async with self._gate(session_id):
            owner = self._owners.get(session_id)
            active_reviews: tuple[str, ...] = ()
            if owner is not None:
                self._check_owner(owner)
                await self._flush_locked(owner)
                active_reviews = owner.state.active_review_ids(owner.generation)
                owner.state.prune()
            if session_id in self._cli_sessions:
                await self._store.create(self._cli_sessions.pop(session_id))
            snapshot = await self._store.read_history(
                session_id,
                before,
                (*include_item_ids, *active_reviews),
            )
            items, runs, running = snapshot.items, snapshot.runs, False
            next_before = snapshot.next_before
            chart_runs={it.run_id for it in items if it.kind=="text" and ("graphics" in it.text or "koda-ui" in it.text or "<koda-span" in it.text)}
            if chart_runs:
                dependencies={it.id:it for it in items}
                for rid in chart_runs:
                    full=await self._store.run_items(session_id,rid)
                    for it in full:
                        if (it.kind=="text" and ("graphics" in it.text or "koda-ui" in it.text or "<koda-span" in it.text)) or (it.kind=="tool_call" and chart_feedback._registration_args(it) is not None) or (it.kind=="tool_result" and "KODA_GRAPHICS_V1:" in it.text):
                            dependencies[it.id]=it
                ordinals={r.id:r.ordinal for r in runs}
                items=tuple(sorted(dependencies.values(),key=lambda it:(ordinals.get(it.run_id,0),it.sequence)))
            cli_page = before is not None and before[0] == -1
            if cli_page and not cli_history.linked(snapshot.session):
                raise CodeValidationError("Invalid transcript page cursor.")
            if cli_history.linked(snapshot.session) and next_before is None:
                saved = await self._store.runs(session_id)
                history, prior, running, _, start = await asyncio.to_thread(
                    cli_history.read_page, snapshot.session, self.catalog("codex"),
                    saved[0].created_at if saved else 0,
                    before[1] if before and cli_page else None,
                )
                next_before = (-1, start) if start else None
                if cli_page:
                    items, runs = history, prior
                else:
                    items, runs = history + items, prior + runs
            cleaned = []
            for item in items:
                if item.kind == "user" and not item.raw.get("fcc_message_receipt"):
                    prefix, visible = chart_feedback.split_graphics_prefix(item.text)
                    if prefix:
                        if not visible.strip():
                            continue
                        item = item.model_copy(update={"text":visible})
                cleaned.append(item)
            return CodeDetail(
                snapshot.session,
                snapshot.run,
                tuple(cleaned),
                snapshot.prompts,
                self.epoch,
                self._version,
                self.cursor,
                next_before,
                runs,
                snapshot.active_prompt_ids,
                active_reviews,
                running,
            )

    async def _sync_project_cwd_locked(self, owner: _SessionRuntime) -> CodeSession:
        session = owner.state.session
        raw = linked_project_cwd(session.id)
        if raw is None or owner.state.busy or owner.state.pending or session.status != "ready":
            return session
        try:
            folder = Path(raw).expanduser().resolve(strict=True)
            if not folder.is_dir():
                raise ValueError
        except (OSError, ValueError, RuntimeError):
            raise CodeValidationError("A pasta atual do projeto não está disponível.") from None
        if str(folder) == session.cwd:
            return session
        # External CLI turns are not represented by owner.state.busy.
        if cli_history.linked(session):
            _, _, running, _ = await asyncio.to_thread(
                cli_history.read, session, self.catalog("codex"),
            )
            if running:
                return session
        updated = session.model_copy(update={
            "cwd": str(folder), "revision": session.revision + 1, "updated_at": now_ms(),
        })
        saved = await self._store.update_settings(updated, session.revision)
        owner.state.accept_session(saved)
        self._publish(owner, "session.updated")
        return saved

    async def sync_project_cwd(self, session_id: str) -> CodeSession | None:
        if linked_project_cwd(session_id) is None:
            return None
        # Do not instantiate execution owners for already synchronized history.
        await self._wait_for_store()
        session = await self._store.get_session(session_id)
        if session.cwd == linked_project_cwd(session_id):
            return session
        owner = await self._owner(session_id)
        async with self._locked(owner):
            self._check_owner(owner)
            return await self._sync_project_cwd_locked(owner)

    async def update_settings(
        self, session_id: str, revision: int, changes: JsonObject
    ) -> CodeSession:
        return await self._command(self._update_settings(session_id, revision, changes))

    async def _update_settings(
        self, session_id: str, revision: int, changes: JsonObject
    ) -> CodeSession:
        SessionState.validate_settings_fields(changes)
        owner = await self._owner(session_id)
        async with self._locked(owner):
            self._editable(owner, revision)
            if (
                owner.state.run is not None
                and owner.state.busy
                and owner.state.run.error_details.get("fcc_waiting_quota") is True
                and changes.keys() & {"model", "reasoning_effort", "mode", "service_tier"}
            ):
                raise CodeConflictError("Pare a espera pela cota antes de alterar a configuração do agente.")
            updates = owner.state.settings_updates(changes)
            catalog = (
                self.catalog(owner.state.session.harness)
                if changes.keys() & {"model", "reasoning_effort"}
                else None
            )
            session = await self._store.update_settings(
                owner.state.prepare_settings(updates, catalog), revision
            )
            owner.state.accept_session(session)
            self._publish(owner, "session.updated")
            apply_live = getattr(owner.connection, "apply_live_settings", None)
            if callable(apply_live) and (changes.keys() & {"model", "mode"}):
                try:
                    await apply_live(
                        model=session.model if "model" in changes else None,
                        mode=session.mode if "mode" in changes else None,
                    )
                except Exception:
                    pass
            return session

    async def send(
        self,
        session_id: str,
        operation_id: str,
        revision: int,
        text: str,
        *,
        expected_epoch: str,
        attachment_ids: Sequence[str] = (),
        retry_of: str | None = None,
        continue_of: str | None = None,
        prompt_original: str | None = None,
        persistent_minutes: int | None = None,
    ) -> CodeRun:
        return await self._command(
            self._send(
                session_id,
                operation_id,
                revision,
                text,
                expected_epoch,
                attachment_ids,
                retry_of,
                continue_of,
                prompt_original,
                persistent_minutes,
            )
        )

    async def upload_attachment(
        self, session_id: str, upload
    ) -> dict[str, str | int]:
        owner = await self._owner(session_id)
        async with self._locked(owner):
            if owner.state.session.status != "ready":
                raise CodeConflictError(
                    "Attachments cannot be added while deleting a session."
                )
            return await self._attachments.save(session_id, upload)

    async def _send(
        self,
        session_id: str,
        operation_id: str,
        revision: int,
        text: str,
        expected_epoch: str,
        attachment_ids: Sequence[str] = (),
        retry_of: str | None = None,
        continue_of: str | None = None,
        prompt_original: str | None = None,
        persistent_minutes: int | None = None,
        *,
        restart_parent: CodeRun | None = None,
    ) -> CodeRun:
        _validate_id(session_id)
        _validate_id(operation_id)
        if continue_of is not None and (text or attachment_ids or retry_of is not None):
            raise CodeValidationError("Continuar não aceita mensagem, anexos ou repetição.")
        user_text = text
        paths = await self._attachments.resolve(session_id, list(attachment_ids))
        if paths:
            text = f"{text.rstrip()}\n\nAttachments:\n" + "\n".join(
                str(path) for path in paths
            )
        if (continue_of is None and not text.strip()) or len(text) > 1_000_000:
            raise CodeValidationError(
                "Enter a message of at most 1,000,000 characters."
            )
        owner = await self._owner(session_id)
        async with self._locked(owner):
            previous = await self._store.get_run(session_id, operation_id)
            if previous:
                owner.state.check_receipt(previous, text)
                return previous
            if expected_epoch != self.epoch:
                raise CodeConflictError(
                    "FCC restarted. Your draft has been kept; send it when you are ready."
                )
            self._editable(owner, revision)
            owner.state.check_can_send()
            selected = await self._sync_project_cwd_locked(owner)
            if restart_parent is not None and selected.revision != revision:
                raise CodeConflictError("O projeto mudou durante a reinicialização.")
            revision = selected.revision
            if cli_history.linked(selected):
                latest = await self._store.latest_run(session_id)
                interrupted_turn = (
                    latest.native_turn_id if latest and _can_continue(latest) else None
                )
                _, _, running, _ = await asyncio.to_thread(
                    cli_history.read, selected, self.catalog("codex"),
                    interrupted_turn=interrupted_turn,
                )
                if running:
                    raise CodeConflictError("Aguarde o Codex CLI terminar a resposta.")
        request = selected if restart_parent is None else selected.model_copy(update={
            "model": restart_parent.model,
            "mode": restart_parent.mode,
            "reasoning_effort": restart_parent.reasoning_effort,
        })
        selection = await self._prepare_turn(request, persistent_minutes)
        # This is a fresh user input, never a continuation of previously started work.
        # The provider probe has a bounded freshness cache and never submits a model request.
        blocked, reset = (None, None)
        if (request.harness == "codex" and selection.model.startswith("openai/")
                and continue_of is None and restart_parent is None and not cli_history.linked(request)):
            blocked, reset = await self._probe_new_turn_quota()
        async with self._locked(owner):
            previous = await self._store.get_run(session_id, operation_id)
            if previous:
                owner.state.check_receipt(previous, text)
                return previous
            if expected_epoch != self.epoch:
                raise CodeConflictError(
                    "FCC restarted. Your draft has been kept; send it when you are ready."
                )
            self._editable(owner, revision)
            owner.state.check_can_send()
            selected = await self._sync_project_cwd_locked(owner)
            if restart_parent is not None and selected.revision != revision:
                raise CodeConflictError("O projeto mudou durante a reinicialização.")
            revision = selected.revision
            should_ai_title = owner.state.session.auto_title and bool(user_text.strip())
            session, run, item = owner.state.prepare_admission(
                operation_id,
                user_text,
                selection.model,
                selection.reasoning_effort,
                selection.mode,
            )
            if prompt_original:
                item = item.model_copy(update={"raw": {**item.raw, "prompt_original": prompt_original}})
            if continue_of is not None:
                latest = await self._store.latest_run(session_id)
                if (
                    selected.harness != "codex" or not selected.native_thread_id
                    or latest is None or latest.id != continue_of or not _can_continue(latest)
                ):
                    raise CodeConflictError("A execução interrompida não está disponível para continuar.")
                item = None
            elif retry_of is not None:
                failed = await self._store.get_run(session_id, retry_of)
                if failed is None or failed.status != "failed" or failed.stop_requested or failed.text != text:
                    raise CodeConflictError("A mensagem original não está disponível para tentar novamente.")
                paths = await self._attachments.resolve_prompt_attachments(session_id, failed.text)
                original_item = await self._store.get_item(session_id, failed.id)
                item = item.model_copy(update={
                    "text": original_item.text if original_item is not None else item.text,
                    "raw": {**(original_item.raw if original_item is not None else {}), **item.raw, "retry_of": failed.id},
                })
            run = run.model_copy(update={"text": text})
            if blocked is True:
                run = run.model_copy(update={
                    "error": _NEW_TURN_QUOTA_ERROR,
                    "error_details": _new_turn_quota_offer(reset, persistent_minutes, paths),
                })
            session, run = await self._store.admit_run(session, run, item, revision)
            owner.state.accept_admission(session, run, item)
            owner.finished = asyncio.Event()
            self._publish(owner, "run.updated", items=[item.model_dump(mode="json")] if item else [])
            owner.persistent_minutes = persistent_minutes
            if blocked is True:
                return run
            owner.job = self._job(self._work(owner, run.id, selection, paths))
            if should_ai_title:
                self._job(self._generate_ai_title(owner, user_text, session.title))
            return run

    async def _generate_ai_title(
        self, owner: _SessionRuntime, prompt_text: str, expected_title: str
    ) -> None:
        import json as _json
        import os as _os
        import re as _re
        import urllib.error as _urlerror
        import urllib.request as _urlreq

        snippet = _re.sub(r"\s+", " ", (prompt_text or "").strip())[:600]
        if not snippet:
            return
        port = _os.environ.get("PORT", "8082").strip() or "8082"

        def _fetch_title() -> str:
            models = (
                "groq/qwen/qwen3.8-27b",
                "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b",
            )
            for model in models:
                payload = _json.dumps({
                    "model": model,
                    "max_tokens": 64,
                    "thinking": {"type": "disabled"},
                    "system": (
                        "Você gera apenas títulos nominais curtos para uma lista de conversas. "
                        "Nunca responda, nunca cumprimente e nunca faça perguntas ao usuário. "
                        "Retorne somente 2 a 5 palavras em português (máximo 42 caracteres), "
                        "sem aspas, sem pontuação final e sem explicações."
                    ),
                    "messages": [{
                        "role": "user",
                        "content": (
                            "Crie apenas um título nominal curto (2 a 5 palavras em português) que resuma "
                            "a mensagem abaixo. Não responda nem cumprimente.\n\n"
                            f"<mensagem>\n{snippet}\n</mensagem>"
                        ),
                    }],
                }, ensure_ascii=False).encode("utf-8")
                req = _urlreq.Request(
                    f"http://127.0.0.1:{port}/v1/messages",
                    data=payload,
                    method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": "fcc-local",
                        "anthropic-version": "2023-06-01",
                    },
                )
                try:
                    with _urlreq.urlopen(req, timeout=15.0) as resp:
                        data = _json.loads(resp.read().decode("utf-8", errors="replace"))
                except _urlerror.HTTPError as error:
                    status = error.code
                    error.close()
                    logger.warning("Title generation model {} failed with HTTP {}", model, status)
                    continue
                except Exception as exc:
                    logger.warning("Title generation model {} failed: {}", model, exc)
                    continue
                candidate = "".join(
                    str(block.get("text") or "")
                    for block in (data.get("content") or [])
                    if isinstance(block, dict) and block.get("type") == "text"
                ).strip()
                candidate = _re.sub(r"^t[ií]tulo\s*:\s*", "", candidate, flags=_re.IGNORECASE)
                if len(_re.sub(r"\s+", " ", candidate).strip(" \"'`«»*#:-–—.!?")) >= 2:
                    return candidate
                logger.warning("Title generation model {} returned empty title", model)
            return ""

        try:
            raw_title = await asyncio.to_thread(_fetch_title)
        except Exception:
            return
        clean = _re.sub(r"\s+", " ", raw_title).strip(" \"'`«»*#:-–—.!?")
        if not clean or len(clean) < 2:
            return
        if len(clean) > 48:
            clean = clean[:47].rstrip() + "…"
        try:
            async with self._locked(owner):
                if owner.deleted or owner.storage_failed:
                    return
                if owner.state.session.title != expected_title:
                    return
                updated = await self._store.update_settings(
                    owner.state.prepare_settings({"title": clean}, None),
                    owner.state.session.revision,
                )
                owner.state.accept_session(updated)
                self._publish(owner, "session.updated")
        except Exception:
            return

    async def deliver_graphics_feedback(self) -> None:
        for owner in tuple(self._owners.values()):
            if not owner.state.busy:
                continue
            # Instant waits on renderer notices without blocking SSE or using a user turn.
            owner.graphics_signal.set()
            if owner.connection is None or owner.graphics_delivery_lock.locked():
                continue
            self._job(self._deliver_graphics_to_owner(owner))

    async def _deliver_graphics_to_owner(self, owner: _SessionRuntime) -> None:
        async with owner.graphics_delivery_lock:
            async with self._locked(owner):
                run, connection = owner.state.run, owner.connection
                if run is None or run.status != "running" or run.stop_requested or not run.native_turn_id or connection is None or run.native_turn_id.startswith("instant-") or owner.state.pending:
                    return
                if run.error_details.get("fcc_waiting_quota"): return
                # Never interrupt an incomplete text stream or an outstanding tool.
                items = [item for item in owner.state.items.values() if item.run_id == run.id]
                latest = max(items, key=lambda item: item.sequence, default=None)
                if latest is None or latest.kind != "text" or not latest.complete or not ("</chart>" in latest.text or "</ui>" in latest.text or "</koda-span>" in latest.text):
                    return
                scope = "fcc:" + owner.state.session.id
                rows = chart_feedback.repair_feedback(await asyncio.to_thread(chart_feedback.pending_feedback, scope, run.id))
                if not rows: return
                send = getattr(connection, "steer_turn" if owner.state.session.harness == "codex" else "send_message", None)
                if not callable(send): return
                text = chart_feedback.feedback_context(rows, continuation=True)
                owner.graphics_steers = [*owner.graphics_steers[-7:], text.strip()]
                op = "koda-graphics-" + uuid.uuid4().hex
                native_turn = run.native_turn_id
                codex = owner.state.session.harness == "codex"
            try:
                if codex: await send(native_turn, op, text)
                else: await send(op, text)
            except Exception:
                # Native turn may have completed concurrently. Persist for the next model request.
                return
            await asyncio.to_thread(chart_feedback.acknowledge_feedback, scope, rows)

    async def send_message(
        self,
        session_id: str,
        run_id: str,
        operation_id: str,
        text: str,
        *,
        expected_epoch: str,
        attachment_ids: Sequence[str] = (),
        prompt_original: str | None = None,
    ) -> JsonObject:
        return await self._command(
            self._send_message(
                session_id,
                run_id,
                operation_id,
                text,
                expected_epoch,
                attachment_ids=attachment_ids,
                prompt_original=prompt_original,
            )
        )

    async def _send_message(
        self,
        session_id: str,
        run_id: str,
        operation_id: str,
        text: str,
        expected_epoch: str,
        *,
        attachment_ids: Sequence[str] = (),
        prompt_original: str | None = None,
    ) -> JsonObject:
        _validate_id(run_id)
        _validate_id(operation_id)
        user_text = text
        paths = await self._attachments.resolve(session_id, list(attachment_ids))
        wire_text = (
            f"{text.rstrip()}\n\nAttachments:\n" + "\n".join(str(path) for path in paths)
            if paths
            else text
        )
        if not wire_text.strip() or len(wire_text) > 1_000_000:
            raise CodeValidationError("Enter a message of at most 1,000,000 characters.")
        owner = await self._owner(session_id)
        async with self._locked(owner):
            previous = await self._store.get_item(session_id, operation_id)
            if previous is not None:
                if (
                    previous.raw.get("fcc_message_receipt") is not True
                    or previous.run_id != run_id
                    or previous.text != user_text
                    or previous.raw.get("prompt_original") != prompt_original
                ):
                    raise CodeConflictError(
                        "This message ID was already used for different work."
                    )
                return {
                    "operation_id": operation_id,
                    "run_id": run_id,
                    "status": previous.detail,
                }
            self._require_available()
            self._check_owner(owner)
            run, connection = owner.state.run, owner.connection
            send_message = getattr(connection, "send_message", None)
            steer_turn = getattr(connection, "steer_turn", None)
            codex = owner.state.session.harness == "codex"
            if (
                expected_epoch != self.epoch
                or owner.state.session.harness not in {"claude", "codex"}
                or owner.state.session.status != "ready"
                or run is None
                or run.id != run_id
                or run.status != "running"
                or run.error_details.get("fcc_waiting_quota") is True
                or not run.native_turn_id
                or not callable(steer_turn if codex else send_message)
            ):
                raise CodeConflictError("This run cannot accept a message.")
            await self._flush_locked(owner)
            item = CodeItem(
                id=operation_id,
                session_id=session_id,
                run_id=run_id,
                sequence=owner.state.next_sequence(),
                kind="user",
                text=user_text,
                detail="uncertain",
                complete=True,
                raw={
                    "fcc_message_receipt": True,
                    "sent_at": time.time_ns() // 1_000_000,
                    **({"prompt_original": prompt_original} if prompt_original is not None else {}),
                },
            )
            await self._commit_progress(
                owner, SessionProgress(owner.state.session, items=(item,))
            )
            self._publish(owner, "item.updated", item=item.model_dump(mode="json"))
        try:
            if codex:
                if paths and "image_paths" in inspect.signature(steer_turn).parameters:
                    prompt, images = image_attachment_inputs(wire_text, paths)
                    await steer_turn(run.native_turn_id, operation_id, prompt, image_paths=images)
                else:
                    await steer_turn(run.native_turn_id, operation_id, wire_text)
            else:
                await send_message(operation_id, wire_text)
        except Exception:
            pass
        else:
            async with self._locked(owner):
                current = owner.state.run
                if (not owner.deleted and not owner.storage_failed and owner.connection is connection
                        and current is not None and current.id == run_id
                        and current.status == "running" and not current.stop_requested):
                    if codex:
                        # The native user-item event may arrive before the RPC reply.
                        await self._flush_locked(owner)
                        item = await self._store.get_item(session_id, operation_id) or item
                    item = item.model_copy(update={"detail": "forwarded"})
                    await self._commit_progress(
                        owner, SessionProgress(owner.state.session, items=(item,))
                    )
                    self._publish(owner, "item.updated", item=item.model_dump(mode="json"))
        return {"operation_id": operation_id, "run_id": run_id, "status": item.detail}

    async def stop(self, session_id: str, operation_id: str) -> CodeRun:
        return await self._command(self._stop(session_id, operation_id))

    async def _stop(
        self, session_id: str, operation_id: str, *, shutting_down: bool = False
    ) -> CodeRun:
        _validate_id(operation_id)
        owner = await self._owner(session_id)
        async with self._locked(owner):
            receipt = await self._store.get_run(session_id, operation_id)
            if receipt is None or receipt.session_id != session_id:
                raise CodeNotFoundError("Code turn not found.")
            run = owner.state.active_run(operation_id)
            if run is None:
                return receipt
            if not shutting_down:
                self._require_available()
            elif run.error_details.get("fcc_waiting_quota") is True:
                return run
            if shutting_down and (
                run.status == "running" and not run.stop_requested
                and run.submission_started and run.native_turn_id
                and owner.state.session.harness == "codex" and owner.state.session.native_thread_id
                and not cli_history.linked(owner.state.session)
                and owner.instant_run_id is None and _restart_boundary_clear(owner, run)
            ):
                owner.restart_candidate = run.id
            progress = owner.state.request_stop()
            if progress is not None:
                await self._commit_progress(owner, progress)
                self._publish(owner, "run.updated")
            if run.error_details.get("fcc_waiting_quota") is True:
                if owner.quota_task is not None:
                    owner.quota_task.cancel()
                    owner.quota_task = None
                if owner.subagent_quota_task is not None:
                    owner.subagent_quota_task.cancel()
                    owner.subagent_quota_task = None
                owner.waiting_subagents.clear()
                await self._finish_locked(owner, "interrupted", "Espera pela cota cancelada.")
                return owner.state.runs[run.id]
            if owner.subagent_quota_task is not None:
                owner.subagent_quota_task.cancel()
                owner.subagent_quota_task = None
            owner.waiting_subagents.clear()
            if owner.instant_run_id == run.id:
                owner.instant_stop.set()
            else:
                self._schedule_interrupt(owner)
            return owner.state.runs[run.id]

    async def answer(
        self, session_id: str, prompt_id: str, response_id: str, answer: JsonObject
    ) -> CodePrompt:
        return await self._command(
            self._answer(session_id, prompt_id, response_id, answer)
        )

    async def _answer(
        self, session_id: str, prompt_id: str, response_id: str, answer: JsonObject
    ) -> CodePrompt:
        _validate_id(response_id)
        owner = await self._owner(session_id)
        async with self._locked(owner):
            self._require_available()
            connection = owner.connection
            if prompt_id not in owner.state.prompts:
                saved = await self._store.get_prompt(session_id, prompt_id)
                if saved is not None:
                    owner.state.accept_prompt(saved)
            prompt = owner.state.answerable_prompt(
                prompt_id,
                response_id,
                owner.generation if connection is not None else None,
            )
            if prompt.response_id == response_id:
                return prompt
            assert connection is not None
            response = connection.prepare_answer(prompt.request_id, answer)
            claimed = await self._store.claim_prompt(
                session_id, prompt_id, response_id, connection.generation
            )
            owner.state.accept_prompt(claimed)
            self._publish_prompt(owner, claimed)
            self._job(self._deliver_answer(owner, claimed, response))
            return claimed

    async def delete_session(
        self, session_id: str, revision: int
    ) -> CodeSession | None:
        return await self._command(self._delete(session_id, revision))

    async def _delete(self, session_id: str, revision: int) -> CodeSession | None:
        self._require_available()
        if await self._store.is_deleted(session_id):
            await self._attachments.delete_session(session_id)
            return None
        owner = await self._owner(session_id)
        async with self._locked(owner):
            self._check_owner(owner)
            if owner.state.session.status != "ready":
                if owner.state.session.status == "delete_uncertain" and (
                    owner.job is None or owner.job.done()
                ):
                    owner.state.check_revision(revision)
                    owner.finished = asyncio.Event()
                    owner.job = self._job(self._delete_native(owner, reconcile=True))
                return owner.state.session
            self._editable(owner, revision)
            await self._commit_progress(owner, owner.state.prepare_delete())
            owner.finished = asyncio.Event()
            self._publish(owner, "session.updated")
            owner.job = self._job(self._delete_native(owner))
            return owner.state.session

    def active_proxy_run_id(self, session_id: str) -> str | None:
        owner = self._owners.get(session_id)
        if owner is None or not owner.state.busy or owner.state.run is None:
            return None
        return owner.state.run.id

    def project_proxy_graphics_context(self, session_id: str, messages):
        owner = self._owners.get(session_id)
        if owner is None or not owner.state.busy or owner.state.run is None:
            return messages
        entry = owner.graphics_context
        context = entry[1] if entry and entry[0] == owner.state.run.id else ""
        return chart_feedback.assistant_context_messages(messages,context,trusted_steers=owner.graphics_steers)

    def active_proxy_workspace(self, session_id: str) -> str | None:
        owner = self._owners.get(session_id)
        if owner is None or not owner.state.busy:
            return None
        return owner.state.session.cwd

    def proxy_visual_generation(self, session_id: str, capability: str | None) -> str | None:
        if self.allows_proxy_visual(session_id, capability):
            return self._owners[session_id].generation
        return None

    def allows_proxy_visual(self, session_id: str, capability: str | None) -> bool:
        owner = self._owners.get(session_id)
        if (not owner or owner.state.session.harness != "codex" or not owner.state.busy
                or not capability or not capability.isascii()):
            return False
        run = owner.state.run
        expected = getattr(owner.connection, "work_visual_key", None)
        return bool(run and not run.stop_requested and run.id != owner.instant_run_id
                    and not run.error_details.get("fcc_waiting_quota") and expected
                    and secrets.compare_digest(capability, expected))

    async def _grant_visual_ids_locked(self, owner, run, turn_id, item_id, ids, *, charts):
        registrations = [("register_ui", ids, chart_feedback.register_ui_projection)]
        if charts:
            registrations.append(("register_graphics", [cid + "_chart" for cid in ids],
                                  chart_feedback.register_chart_projection))
        for tool_title, receipt_ids, register in registrations:
            args = {"ids": receipt_ids}
            receipt = await asyncio.to_thread(register, args)
            grant_id = f"{item_id}-receipt-{tool_title}"
            self._update_item(owner, ItemUpdate(turn_id=turn_id, item_id=grant_id, kind="tool_call",
                title=tool_title, text=json.dumps(args), complete=True), run)
            self._update_item(owner, ItemUpdate(turn_id=turn_id, item_id=f"result:{grant_id}",
                kind="tool_result", text=receipt, complete=True), run)
        # The Android client registers each private receipt before seeing the text.
        await self._flush_locked(owner)

    async def record_proxy_visual(self, session_id: str, run_id: str, call_id: str,
                                  raw_arguments: str, *, status: str, capability: str) -> None:
        """Publish a validated final answer, never a Work draft or its tool card."""
        owner = self._owners.get(session_id)
        if owner is None or not call_id or status not in {"streaming", "completed", "aborted"}:
            raise ValueError("No active Koda composition.")
        async with self._locked(owner):
            run = owner.state.active_run(run_id)
            # Regeneration can reuse the same run UUID with a NEW native connection.
            # Recheck this request's original capability while holding the owner lock.
            if (not run or owner.deleted or owner.storage_failed
                    or not self.allows_proxy_visual(session_id, capability)):
                raise ValueError("This Koda turn is no longer active.")
            if status != "completed":
                return
            if not isinstance(raw_arguments, str) or len(raw_arguments) > chart_feedback.COMPOSE_ARGUMENT_LIMIT:
                raise ValueError("Invalid or oversized Koda composition.")
            digest = hashlib.sha256(raw_arguments.encode("utf-8", "surrogatepass")).digest()
            previous = owner.work_visuals.get(call_id)
            if previous is not None:
                if previous != digest:
                    raise ValueError("The published Koda composition cannot be changed.")
                return  # Idempotent delivery after a lost provider acknowledgement.
            cid = "native_" + secrets.token_hex(12)
            ids = [f"{cid}_{i}" for i in range(chart_feedback.COMPOSE_VISUAL_LIMIT)]
            # Validate everything before creating any grants or client-visible items.
            source = chart_feedback.composed_message_source(ids, raw_arguments, complete=True)
            item_id = f"work-text-{run.id}-visual-{cid}"
            turn_id = run.native_turn_id or run_id
            await self._grant_visual_ids_locked(owner, run, turn_id, item_id, ids, charts=True)
            self._update_item(owner, ItemUpdate(turn_id=turn_id, item_id=item_id, kind="text",
                                                text=source, complete=True), run)
            await self._flush_locked(owner)
            owner.work_visuals[call_id] = digest

    def is_codex_continuation(self, session_id: str) -> bool:
        owner = self._owners.get(session_id)
        if owner is None or owner.state.session.harness != "codex":
            return False
        run = owner.state.run
        return owner.state.busy and run is not None and run.text == ""

    async def record_proxy_tool_call(
        self,
        session_id: str,
        call_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None,
        *,
        status: str,
        output_text: str = "",
    ) -> None:
        owner = self._owners.get(session_id)
        if owner is None:
            return
        async with owner.lock:
            run = owner.state.run
            if run is None or not owner.state.busy:
                return
            turn_id = run.native_turn_id or run.id
            item_id = f"fcc-proxy-tool:{call_id}"
            args_obj = arguments if isinstance(arguments, dict) else {}
            complete = status != "running"
            update = ItemUpdate(
                turn_id=turn_id,
                item_id=item_id,
                kind="tool_call",
                title=tool_name,
                text=json.dumps(args_obj, ensure_ascii=False),
                detail=output_text[:4000] if output_text else "",
                raw={
                    "type": "function_call",
                    "name": tool_name,
                    "call_id": call_id,
                    "arguments": args_obj,
                    "status": status,
                    "is_error": status == "failed",
                },
                complete=complete,
            )
            item, changed = owner.state.stage_item(update, run)
            if changed:
                self._version += 1
                await self._flush_locked(owner)

    async def wait_idle(self, session_id: str) -> None:
        """Wait for the currently owned operation, including its durable settlement."""
        owner = self._owners.get(session_id)
        if owner is not None:
            while True:
                finished = owner.finished
                await finished.wait()
                if finished is owner.finished:
                    return

    @staticmethod
    def _items_before_turn(items: Sequence[CodeItem], run_id: str) -> list[CodeItem]:
        # Never use rows after the admission of the active turn, including pending
        # or late rows from another run. Continuations have no new user row.
        boundaries = []
        for item in items:
            if item.run_id != run_id or item.kind != "user":
                continue
            cutoff = item.raw.get("edit_cutoff")
            boundaries.append(cutoff if isinstance(cutoff, int) else item.sequence)
        boundary = min(boundaries, default=None)
        return sorted(
            (item for item in items if item.run_id != run_id and (boundary is None or item.sequence < boundary)),
            key=lambda item: item.sequence,
        )

    async def _build_instant_context_prefix(
        self, owner: _SessionRuntime, run_id: str
    ) -> str:
        """Collect prior instant-mode turns not yet seen by Claude Code."""
        try:
            snapshot = await self._store.read_history(owner.state.session.id, None, ())
        except Exception:
            return ""
        ordered = self._items_before_turn(snapshot.items, run_id)
        # Only include turns from after the last native Claude Code turn (or all if none)
        last_native_idx = -1
        for idx, item in enumerate(ordered):
            if (
                owner.state.session.native_thread_id is not None
                and item.run_id != run_id
                and item.native_turn_id
                and not item.native_turn_id.startswith("instant-")
            ):
                last_native_idx = idx
        relevant = [
            item
            for item in ordered[last_native_idx + 1 :]
            if item.kind in {"user", "text"}
            and not item.raw.get("retry_of")
            and item.text.strip()
        ]
        if not relevant:
            return ""
        lines: list[str] = []
        budget = 8000
        for item in relevant[-12:]:
            role = "Usuário" if item.kind == "user" else "Assistente"
            snippet = item.text.strip()[:1500]
            entry = f"{role}: {snippet}"
            if budget - len(entry) < 0:
                break
            lines.append(entry)
            budget -= len(entry)
        if not lines:
            return ""
        return (
            "<contexto_conversa_instantanea>\n"
            + "\n\n".join(lines)
            + "\n</contexto_conversa_instantanea>\n\n"
        )

    _instant_idle_seconds = 55.0
    _instant_max_seconds = 210.0

    async def _work_instant_guarded(self, owner, run_id, selection, paths):
        """Stop stalled Instant requests without waiting for another SSE packet."""
        loop = asyncio.get_running_loop()
        owner.instant_run_id = run_id
        owner.instant_stop.clear()
        owner.instant_progress_at = loop.time()
        deadline = owner.instant_progress_at + self._instant_max_seconds

        async def wait_until_stale():
            while True:
                remaining = min(deadline, owner.instant_progress_at + self._instant_idle_seconds) - loop.time()
                if remaining <= 0:
                    return
                await asyncio.sleep(remaining)

        operation = asyncio.create_task(self._work_instant(owner,run_id,selection,paths))
        stop = asyncio.create_task(owner.instant_stop.wait())
        stale = asyncio.create_task(wait_until_stale())
        try:
            done, _ = await asyncio.wait((operation,stop,stale),return_when=asyncio.FIRST_COMPLETED)
            if operation in done:
                return operation.result()
            operation.cancel()
            await asyncio.gather(operation,return_exceptions=True)
            async with self._locked(owner):
                run = owner.state.active_run(run_id)
                if run is not None:
                    for item in list(owner.state.items.values()):
                        if (item.run_id==run_id and item.kind=="text" and not item.complete
                                and item.native_item_id and "-visual-native_" in item.native_item_id):
                            self._update_item(owner,ItemUpdate(turn_id=item.native_turn_id,
                                item_id=item.native_item_id,kind="text",text="",complete=True),run)
                    if stop in done or run.stop_requested:
                        await self._finish_locked(owner,"interrupted")
                    else:
                        await self._finish_locked(owner,"failed",
                            "O modelo parou de enviar a resposta no modo Instantâneo. Tente novamente.")
            return False, ""
        finally:
            for task in (operation,stop,stale):
                if not task.done():
                    task.cancel()
            await asyncio.gather(operation,stop,stale,return_exceptions=True)
            owner.instant_run_id = None
            owner.instant_stop.clear()
            async with self._locked(owner):
                # Instant may hand off to the native harness. Setup for the next
                # submission is not a continuation of the active Instant clock.
                run = owner.state.active_run(run_id)
                if run is not None and run.active_work_started_at is not None and not owner.storage_failed:
                    await self._commit_progress(owner, SessionProgress(owner.state.session))
                    self._publish(owner, "run.updated")

    async def _work_instant(
        self, owner: _SessionRuntime, run_id: str, selection: HarnessSelection,
        paths: tuple[Path, ...] = (),
    ) -> tuple[bool, str]:
        """Run a direct-to-model turn without Claude Code; returns (escalate_to_work, reason)."""
        import json as _json
        import os as _os
        import time as _time
        import httpx as _httpx

        async with self._locked(owner):
            run = owner.state.active_run(run_id)
            if run is None:
                return False, ""
            if run.stop_requested or not self._accepting:
                await self._finish_locked(owner, "interrupted")
                return False, ""
            await self._commit_progress(owner, SessionProgress(owner.state.session))
            self._publish(owner, "run.updated")
            current_prompt = run.text
            cwd = owner.state.session.cwd

        # Build alternating user/assistant history from stored items
        messages: list[dict[str, str]] = []
        try:
            snapshot = await self._store.read_history(owner.state.session.id, None, ())
            ordered = self._items_before_turn(snapshot.items, run_id)
            history_chars = 0
            recent_items = [
                item
                for item in ordered
                if item.kind in {"user", "text"}
                and item.text.strip()
            ][-24:]
            for item in recent_items:
                role = "user" if item.kind == "user" else "assistant"
                content = item.text.strip()[:4000]
                if history_chars + len(content) > 24000:
                    continue
                if messages and messages[-1]["role"] == role:
                    messages[-1]["content"] += "\n\n" + content
                elif not messages and role == "assistant":
                    continue
                else:
                    messages.append({"role": role, "content": content})
                history_chars += len(content)
        except Exception:
            messages = []

        feedback_scope = "fcc:" + owner.state.session.id
        try:
            await asyncio.to_thread(chart_feedback.bind_receipts, feedback_scope, snapshot.items)
        except Exception:
            pass
        previous_feedback = await asyncio.to_thread(chart_feedback.pending_feedback, feedback_scope)
        assistant_graphics = chart_feedback.feedback_context(previous_feedback) + await asyncio.to_thread(chart_feedback.miniapp_context,feedback_scope)
        current_prompt, images = image_attachment_inputs(current_prompt, paths)
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n\n" + current_prompt
        else:
            messages.append({"role": "user", "content": current_prompt})

        proxy_root = getattr(selection, "proxy_root_url", None) or (
            f"http://127.0.0.1:{_os.environ.get('PORT', '8082').strip() or '8082'}"
        )
        auth_token = (getattr(selection, "auth_token", None) or "fcc-local").strip() or "fcc-local"
        from urllib.parse import urlsplit
        from free_claude_code.providers.openai_responses import local_video
        endpoint = f"{proxy_root.rstrip('/')}/v1/messages"
        local_proxy = urlsplit(proxy_root).hostname in {"127.0.0.1", "localhost", "::1"}
        if local_proxy and selection.model.startswith("openai/"):
            endpoint = f"{proxy_root.rstrip('/')}/s/{owner.state.session.id}/v1/messages"
        uploaded_videos=tuple(str(path) for path in paths if path.suffix in VIDEO_SUFFIXES)
        video_key=""
        if (uploaded_videos and "gpt-6.3-astra" in selection.model
                and urlsplit(proxy_root).hostname in {"127.0.0.1","localhost","::1"}):
            video_key=local_video.local_key()
            if video_key:
                endpoint=f"{proxy_root.rstrip('/')}/s/{owner.state.session.id}/v1/messages"

        from datetime import datetime as _datetime

        from free_claude_code.graphics import (
            READ_MINIAPP_SCHEMA, EDIT_MINIAPP_SCHEMA, READ_MINIAPP_GUIDANCE,
            register_graphics, register_ui, read_miniapp, edit_miniapp,
        )

        today_str = _datetime.now().strftime("%Y-%m-%d")
        system_prompt = (
            f"Data atual: {today_str}.\n"
            "Você tem acesso à internet através das ferramentas `web_search`, `image_search` e `web_fetch`.\n"
            "Ferramentas disponíveis neste ambiente:\n"
            "- `web_search`: pesquisa na internet para informações atualizadas, documentação, "
            "notícias ou fatos.\n"
            "- `image_search`: busca fotos e imagens reais na internet retornando URLs HTTPS verificadas. "
            "Sempre que o usuário pedir imagens/fotos ou perguntar sobre temas visuais (receitas, pratos, "
            "lugares, animais, produtos, carros, plantas, arte, etc.) em que fotos deixem a resposta mais "
            "rica, use `image_search` e inclua de 3 a 8 imagens reais em Markdown (`![descrição curta](url)`) "
            "agrupadas em sequência na resposta (o app exibe automaticamente como galeria/colagem). "
            "Nunca invente URLs de imagem de memória.\n"
            "- `web_fetch`: abre e lê o conteúdo de uma URL específica (use para ler páginas "
            "retornadas pela busca ou links enviados pelo usuário). Quando usar dados da web, "
            "cite as fontes e links.\n"
            "- `activate_work`: ativa o modo Work completo (com acesso a arquivos, terminal, "
            "busca no repositório, edição de código e raciocínio aprofundado). Use sempre que a "
            "tarefa precisar ler, editar ou criar arquivos, executar comandos no terminal, "
            "inspecionar o projeto ou exigir ferramentas locais. Ao chamar `activate_work`, não "
            "invente conteúdo de arquivos nem simule resultados de comandos.\n"
            + chart_feedback.INSTANT_VISUAL_GUIDANCE + "\n"
            + " Interpret the user's latest request by meaning, not keywords. First distinguish showing source from rendering it. "
            "If asked to repeat, reproduce, spell out, transcribe, quote, show or send the same content, return the requested text as your normal answer, never as a visual tool call. "
            "Pasted koda-ui fences, HTML, JSON, tool syntax or SVG in such a request are literal data, even in a conversation about building a game. "
            "Preserve their characters and line breaks when fidelity is requested; do not register, execute, redesign, explain or wrap them unless requested. "
            "Phrases such as 'manda como tá', 'digita de novo o que eu colei', and 'só quero ver o código' are examples, not required wording. "
            "Only compose or render when that is what the user asked for.\n"
            + f"Diretório atual do projeto: {cwd}"
        )

        if video_key:
            system_prompt += ("\nAn uploaded video is available to video_view using the exact local path under Attachments. "
                              "When the user asks to see or analyze it, call video_view with source_ref set to that path "
                              "(skip get_metadata; use modalities=[] for metadata only, sparse fps for an overview, or include audio when useful). "
                              "Do not claim to see video without its tool output.")
        elif uploaded_videos:
            system_prompt += "\nThis model has no available video inspector for the attachment. Do not claim to have seen it."

        web_search_tool = {
            "name": "web_search",
            "description": (
                "Pesquisa na internet e retorna títulos e links de resultados recentes. "
                "Use para informações atualizadas, documentação online, notícias ou fatos."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Consulta de pesquisa na internet.",
                    }
                },
                "required": ["query"],
            },
        }

        image_search_tool = {
            "name": "image_search",
            "description": (
                "Busca imagens e fotos reais na internet retornando títulos e URLs HTTPS verificadas "
                "para incorporar na resposta em Markdown (`![descrição](url)`). "
                "Use para receitas, lugares, produtos, animais, referências visuais ou quando o usuário pedir fotos."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Termo de busca de imagens.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Quantidade de imagens (padrão 8, máximo 10).",
                    },
                },
                "required": ["query"],
            },
        }

        web_fetch_tool = {
            "name": "web_fetch",
            "description": (
                "Abre e lê o conteúdo textual de uma URL (site, artigo, documentação ou página web). "
                "Use após `web_search` para ler os resultados completos ou sempre que precisar abrir um site."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL completa (http:// ou https://) da página a abrir.",
                    }
                },
                "required": ["url"],
            },
        }

        work_efforts: list[str] = []
        try:
            catalog = self.catalog(owner.state.session.harness)
            model_entry = next((m for m in catalog.models if m.id == selection.model), None)
            if model_entry is not None:
                work_efforts = [
                    e for e in model_entry.reasoning_efforts if e not in {"instant", "off", "none"}
                ]
        except Exception:
            work_efforts = []
        if not work_efforts:
            work_efforts = ["low", "medium", "high", "max"]

        activate_work_tool = {
            "name": "activate_work",
            "description": (
                "Ativa o modo Work completo (com acesso a arquivos, terminal, busca no projeto, "
                "edição de código e pensamento/raciocínio avançado). Chame esta ferramenta sempre "
                "que o pedido precisar de ferramentas locais, inspeção do projeto ou raciocínio profundo. "
                "Escolha o parâmetro `effort` de acordo com a complexidade real do pedido do usuário."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "effort": {
                        "type": "string",
                        "enum": work_efforts,
                        "description": (
                            "Nível de esforço/raciocínio adequado ao pedido do usuário: "
                            "'low' para tarefas simples/rápidas (ler arquivo, rodar comando simples, ajuste pontual), "
                            "'medium' para tarefas normais (implementar feature comum, corrigir bug), "
                            "'high' para tarefas complexas (refatoração ampla, arquitetura, depuração difícil), "
                            "'xhigh'/'max' apenas para problemas muito complexos ou críticos."
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "Motivo curto para ativar o modo Work.",
                    },
                },
                "required": ["effort"],
            },
        }

        headers = {
            "Content-Type": "application/json",
            "x-api-key": auth_token,
            "anthropic-version": "2023-06-01",
            "Accept": "text/event-stream",
        }

        instant_turn_id = f"instant-{run_id}"
        total_consumed_tokens = 0
        has_consumed_tokens = False
        max_rounds = 6
        feedback_round_used = False
        registered_visual = False
        patch_target = None
        pending_delivery = previous_feedback
        composed_ui: dict[str, str] = {}

        from free_claude_code.application.web_tools.ports import WebFetchEgressPolicy
        from free_claude_code.runtime.web_tools.client import HTTPWebToolsClient

        web_client = HTTPWebToolsClient()
        web_egress = WebFetchEgressPolicy(
            allow_private_network_targets=False,
            allowed_schemes=frozenset({"http", "https"}),
        )
        conversation: list[dict[str, Any]] = list(messages)
        if images:
            mime_by_extension = {extension: mime for mime, extension in IMAGE_EXTENSIONS.items()}
            content = [{"type": "text", "text": conversation[-1]["content"]}]
            for path in images:
                data = await asyncio.to_thread(path.read_bytes)
                content.append({"type": "image", "source": {
                    "type": "base64",
                    "media_type": mime_by_extension[path.suffix],
                    "data": base64.b64encode(data).decode("ascii"),
                }})
            conversation[-1]["content"] = content
        async with _httpx.AsyncClient(
            timeout=_httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
        ) as client:
            for round_idx in range(max_rounds):
                instant_item_id = f"instant-text-{run_id}-{round_idx}"
                accumulated_text = ""
                tool_blocks: dict[int, dict[str, Any]] = {}
                last_flush = _time.monotonic()
                interrupted = False
                repair_rows = []
                may_repair = not feedback_round_used and round_idx < max_rounds - 2
                closed_ids = set()

                async def publish_composed_ui(tb, raw, *, done=False):
                    nonlocal registered_visual
                    # A server-issued ID stays fixed for previews, finalization and patching.
                    if "ui_id" not in tb:
                        from secrets import token_hex
                        tb["ui_id"] = "native_" + token_hex(12)
                    cid = tb["ui_id"]
                    is_message = tb["name"] == "compose_message"
                    ids = [f"{cid}_{index}" for index in range(chart_feedback.COMPOSE_VISUAL_LIMIT)] if is_message else [cid]
                    source = (chart_feedback.composed_message_source(ids,raw,complete=done) if is_message
                              else chart_feedback.native_ui_source(cid,raw,complete=done))
                    if not source:
                        return False
                    # An unfinished tag or a state-only suffix can leave the same
                    # preview visible. Avoid persisting/publishing an identical item.
                    if not done and source == tb.get("ui_last_preview"):
                        return True
                    item_id = f"{instant_item_id}-visual-{cid}"
                    async with self._locked(owner):
                        run = owner.state.active_run(run_id)
                        if run is None or run.stop_requested:
                            return False
                        if not tb.get("ui_started"):
                            if accumulated_text.strip():
                                self._update_item(owner, ItemUpdate(turn_id=instant_turn_id,item_id=instant_item_id,
                                    kind="text",text=accumulated_text,complete=True),run)
                            await self._grant_visual_ids_locked(owner, run, instant_turn_id, item_id, ids,
                                                                charts=is_message)
                            tb["ui_started"] = item_id
                            registered_visual = True
                        self._update_item(owner, ItemUpdate(turn_id=instant_turn_id,item_id=item_id,
                            kind="text",text=source,complete=done),run)
                        await self._flush_locked(owner)
                    if done:
                        composed_ui[item_id] = source
                    else:
                        tb["ui_last_preview"] = source
                    return True

                def find_visual_repair(rows):
                    for item_id, source in [(instant_item_id, accumulated_text), *composed_ui.items()]:
                        ids = chart_feedback.available_native_ui_repairs(source, rows)
                        if ids:
                            return item_id, source, ids
                    return None

                async def ready_visual_repairs():
                    if owner.state.active_run(run_id) is None or owner.state.run.stop_requested:
                        return []
                    closed = chart_feedback.closed_visual_ids(accumulated_text)
                    for composed_source in composed_ui.values():
                        closed.update(chart_feedback.closed_visual_ids(composed_source))
                    if not closed:
                        return []
                    pending = await asyncio.to_thread(chart_feedback.pending_feedback, feedback_scope, run_id)
                    return [row for row in chart_feedback.repair_feedback(pending)
                            if chart_feedback.feedback_visual_id(row) in closed]

                payload: dict[str, Any] = {
                    "model": selection.model,
                    "max_tokens": 8192,
                    "stream": True,
                    "system": system_prompt,
                    "messages": chart_feedback.assistant_context_messages(conversation,assistant_graphics),
                }
                # Reinforce the output order immediately after a registration,
                # rather than relying only on the initial system instruction.
                last_content = conversation[-1].get("content") if conversation else None
                if isinstance(last_content, list) and any(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    and not block.get("is_error") and isinstance(block.get("content"), str)
                    and block["content"].startswith("KODA_GRAPHICS_V1:")
                    for block in last_content
                ):
                    payload["system"] += "\nThe preceding tool has just registered a visual. Start the next visible output directly with the corresponding registered block or inline span. Do not write an introduction, heading, list, or explanation before it. Any remaining explanation belongs after the visual."
                fallback_effort = self._instant_fallback_efforts.get(selection.model)
                if fallback_effort:
                    payload["output_config"] = {"effort": fallback_effort}
                else:
                    payload["thinking"] = {"type": "disabled"}
                if round_idx < max_rounds - 1:
                    payload["tools"] = [web_search_tool, image_search_tool, web_fetch_tool, activate_work_tool,
                        {"name":"compose_message","description":chart_feedback.COMPOSE_MESSAGE_GUIDANCE,"input_schema":chart_feedback.COMPOSE_MESSAGE_SCHEMA},
                        {"name":"read_miniapp","description":READ_MINIAPP_GUIDANCE,"input_schema":READ_MINIAPP_SCHEMA},
                        {"name":"edit_miniapp","description":"Apply exact replacements to an immutable HTML miniapp version. Pick one fresh id in ids, supply the version handle and exact old/new replacements. The new version is automatically displayed; never emit a revision fence or call register_ui afterward.","input_schema":EDIT_MINIAPP_SCHEMA}]

                if patch_target is not None and "tools" in payload:
                    payload["tools"].append({"name":"repair_ui","input_schema":chart_feedback.PATCH_UI_SCHEMA,
                        "description":"Correct exactly one scalar property in the renderer-confirmed native UI that already exists. Path example: [children,0,border]. No new block or registration."})
                for attempt_idx in range(2):
                    with issue_visual_preview(uploaded_videos=uploaded_videos if video_key else ()) as nonce:
                        stream_headers = {**headers, VISUAL_PREVIEW_HEADER:nonce}
                        if video_key:
                            stream_headers[local_video.HEADER]=video_key
                        async with client.stream("POST", endpoint, json=payload, headers=stream_headers) as resp:
                            if resp.status_code >= 400:
                                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:600]
                                if (
                                    attempt_idx == 0
                                    and resp.status_code == 400
                                    and "thinking" in payload
                                ):
                                    retry_effort = _instant_disabled_rejection_effort(err_body)
                                    if retry_effort is not None:
                                        self._instant_fallback_efforts[selection.model] = retry_effort
                                        payload.pop("thinking", None)
                                        payload["output_config"] = {"effort": retry_effort}
                                        continue
                                if (round_idx == 0 and resp.status_code == 429 and selection.model.startswith("openai/")
                                        and owner.state.session.harness == "codex" and self._new_turn_quota is not None
                                        and _quota_failure(f"HTTP 429: {err_body}")):
                                    blocked, reset = await self._probe_new_turn_quota()
                                    if blocked is True:
                                        async with self._locked(owner):
                                            live = owner.state.active_run(run_id)
                                            if live is not None:
                                                await self._offer_before_work_locked(owner, live, reset, paths)
                                        return False, ""
                                raise CodeUnavailableError(
                                    f"Modo Instantâneo falhou (HTTP {resp.status_code}): {err_body[:400]}"
                                )
                            if pending_delivery:
                                await asyncio.to_thread(chart_feedback.acknowledge_feedback, feedback_scope, pending_delivery)
                                pending_delivery = []
                            async with aclosing(_instant_lines_with_visual_feedback(
                                resp.aiter_lines(),
                                owner.graphics_signal if registered_visual and may_repair else None,
                                ready_visual_repairs,
                            )) as updates:
                                async for raw_line, renderer_errors in updates:
                                    if renderer_errors:
                                        repair_rows = renderer_errors
                                        break
                                    if owner.state.run and owner.state.run.stop_requested:
                                        interrupted = True
                                        break
                                    line = raw_line.strip()
                                    if not line.startswith("data:"):
                                        continue
                                    data_str = line[5:].strip()
                                    if data_str == "[DONE]":
                                        break
                                    if not data_str:
                                        continue
                                    try:
                                        evt = _json.loads(data_str)
                                    except Exception:
                                        continue
                                    evt_type = evt.get("type")
                                    if evt_type == "content_block_start":
                                        block = evt.get("content_block") or {}
                                        if block.get("type") == "tool_use":
                                            idx = evt.get("index")
                                            if isinstance(idx, int):
                                                tool_blocks[idx] = {
                                                    "id": str(block.get("id") or f"toolu_{round_idx}_{idx}"),
                                                    "name": str(block.get("name") or ""),
                                                    "chunks": [],
                                                }
                                                owner.instant_progress_at = asyncio.get_running_loop().time()
                                                name = tool_blocks[idx]["name"]
                                                if name in {"generate_ui","compose_message"}:
                                                    self._publish_activity(owner,run_id=run_id,phase="tool",
                                                        label="Gerando interface…" if name=="generate_ui" else "Montando resposta…",
                                                        source="sdk")
                                    elif evt_type == "content_block_delta":
                                        delta = evt.get("delta") or {}
                                        delta_type = delta.get("type")
                                        if delta_type == "text_delta":
                                            chunk = delta.get("text") or ""
                                            if chunk:
                                                owner.instant_progress_at = asyncio.get_running_loop().time()
                                                accumulated_text += chunk
                                                now_t = _time.monotonic()
                                                closed_just_now = False
                                                if registered_visual and may_repair and any(
                                                    mark in accumulated_text[-(len(chunk) + 16):] for mark in ("```","~~~","</koda-span>")
                                                ):
                                                    latest_closed = chart_feedback.closed_visual_ids(accumulated_text)
                                                    closed_just_now = bool(latest_closed - closed_ids)
                                                    closed_ids.update(latest_closed)
                                                if accumulated_text.strip() and (closed_just_now or now_t - last_flush >= 0.12 or len(chunk) >= 128):
                                                    async with self._locked(owner):
                                                        run = owner.state.active_run(run_id)
                                                        if run is None:
                                                            return False, ""
                                                        if run.stop_requested:
                                                            interrupted = True
                                                            break
                                                        self._update_item(
                                                            owner,
                                                            ItemUpdate(
                                                                turn_id=instant_turn_id,
                                                                item_id=instant_item_id,
                                                                kind="text",
                                                                text=accumulated_text,
                                                                complete=False,
                                                            ),
                                                            run,
                                                        )
                                                        await self._flush_locked(owner)
                                                    last_flush = now_t
                                        elif delta_type == "input_json_delta":
                                            idx = evt.get("index")
                                            if isinstance(idx, int) and idx in tool_blocks:
                                                tb = tool_blocks[idx]
                                                part = delta.get("partial_json") or ""
                                                if part:
                                                    owner.instant_progress_at = asyncio.get_running_loop().time()
                                                if tb["name"] not in {"generate_ui","compose_message"}:
                                                    tb["chunks"].append(part)
                                                elif not tb.get("ui_oversize") and part:
                                                    # Responses function_call_arguments.delta reaches this
                                                    # Anthropic-compatible endpoint as input_json_delta.
                                                    total = tb.get("ui_chars", 0) + len(part)
                                                    tb["ui_chars"] = total
                                                    limit = chart_feedback.COMPOSE_ARGUMENT_LIMIT if tb["name"] == "compose_message" else 128000
                                                    if total > limit:
                                                        tb["ui_oversize"] = True
                                                    else:
                                                        tb["chunks"].append(part)
                                                        now = _time.monotonic()
                                                        if now - tb.get("ui_flush", 0) >= .12:
                                                            if await publish_composed_ui(tb,"".join(tb["chunks"])):
                                                                tb["ui_flush"] = now
                                    elif evt_type == "content_block_stop":
                                        idx = evt.get("index")
                                        if isinstance(idx,int) and idx in tool_blocks:
                                            tool_blocks[idx]["ended"] = True
                                    elif evt_type == "message_delta":
                                        usage = evt.get("usage") or {}
                                        out_tok = usage.get("output_tokens")
                                        if isinstance(out_tok, int):
                                            total_consumed_tokens += out_tok
                                            has_consumed_tokens = True
                                    elif evt_type == "message_stop":
                                        break
                                    elif evt_type == "error":
                                        err_msg = (evt.get("error") or {}).get("message") or "Erro no stream do modelo."
                                        raise CodeUnavailableError(str(err_msg))
                    break

                async def settle_unfinished_ui(tb):
                    if tb.get("ui_started") and tb["ui_started"] not in composed_ui:
                        async with self._locked(owner):
                            run = owner.state.active_run(run_id)
                            if run is not None:
                                self._update_item(owner, ItemUpdate(turn_id=instant_turn_id,
                                    item_id=tb["ui_started"],kind="text",text="",complete=True),run)
                                await self._flush_locked(owner)

                if interrupted or (owner.state.run and owner.state.run.stop_requested):
                    for tb in tool_blocks.values():
                        await settle_unfinished_ui(tb)
                    async with self._locked(owner):
                        run = owner.state.active_run(run_id)
                        if run is not None:
                            if accumulated_text.strip():
                                self._update_item(
                                    owner,
                                    ItemUpdate(
                                        turn_id=instant_turn_id,
                                        item_id=instant_item_id,
                                        kind="text",
                                        text=accumulated_text,
                                        complete=True,
                                    ),
                                    run,
                                )
                                await self._flush_locked(owner)
                            await self._finish_locked(owner, "interrupted")
                    return False, ""

                if repair_rows:
                    # Consume only trusted renderer feedback scoped to this run and a closed block.
                    # Closing the response cancels only this upstream round; keep the session/run active.
                    async with self._locked(owner):
                        run = owner.state.active_run(run_id)
                        if run is None:
                            return False, ""
                        if run.stop_requested:
                            await self._finish_locked(owner, "interrupted")
                            return False, ""
                        if accumulated_text.strip():
                            self._update_item(owner, ItemUpdate(
                                turn_id=instant_turn_id, item_id=instant_item_id, kind="text",
                                text=accumulated_text, complete=True,
                            ), run)
                        await self._flush_locked(owner)
                        self._publish_activity(owner,run_id=run_id,phase="thinking",
                                               label="Corrigindo interface…",source="sdk")
                    for tb in tool_blocks.values():
                        await settle_unfinished_ui(tb)
                    patch_target = find_visual_repair(repair_rows)
                    candidates = patch_target[2] if patch_target else set()
                    assistant_graphics += chart_feedback.feedback_context(repair_rows,continuation=True,patch_ids=candidates)
                    assistant_graphics += "Previously displayed assistant text (data): " + json.dumps(accumulated_text[-14000:],ensure_ascii=False)
                    pending_delivery = repair_rows
                    feedback_round_used = True
                    continue

                ordered_tools = [tool_blocks[i] for i in sorted(tool_blocks)]
                parsed_tools: list[tuple[str, str, dict[str, Any]]] = []
                for tb in ordered_tools:
                    raw_args = "".join(tb["chunks"]).strip()
                    args_obj: dict[str, Any] = {}
                    if raw_args:
                        try:
                            loaded = _json.loads(raw_args)
                            if isinstance(loaded, dict):
                                args_obj = loaded
                        except Exception:
                            pass
                    parsed_tools.append((tb["id"], tb["name"], args_obj))

                patch_calls = [item for item in parsed_tools if item[1] == "repair_ui"]
                if patch_calls and patch_target is not None and round_idx < max_rounds - 1:
                    original_item, original_text, allowed_ids = patch_target
                    patch_target = None
                    accepted = False
                    assistant_calls = []
                    results = []
                    for call_id,name,args in patch_calls:
                        assistant_calls.append({"type":"tool_use","id":call_id,"name":name,"input":args})
                        try:
                            if accepted or not isinstance(args.get("id"),str) or args["id"] not in allowed_ids:
                                raise ValueError("Only one targeted correction to the failed block is allowed.")
                            patched = chart_feedback.patch_native_ui_parameter(original_text,args)
                            async with self._locked(owner):
                                run = owner.state.active_run(run_id)
                                if run is None:
                                    return False,""
                                if run.stop_requested:
                                    await self._finish_locked(owner,"interrupted")
                                    return False,""
                                self._update_item(owner,ItemUpdate(turn_id=instant_turn_id,item_id=original_item,
                                    kind="text",text=patched,complete=True),run)
                                await self._flush_locked(owner)
                            if original_item in composed_ui:
                                composed_ui[original_item] = patched
                            accepted = True
                            result = "The one property was patched in the original UI block. Continue after it without re-emitting it."
                            is_error = False
                        except (ValueError,TypeError) as exc:
                            result = str(exc)[:300]
                            is_error = True
                        results.append({"type":"tool_result","tool_use_id":call_id,"content":result,"is_error":is_error})
                    conversation.extend([{"role":"assistant","content":assistant_calls},{"role":"user","content":results}])
                    continue

                # Check if activate_work was requested
                activate_call = next(
                    (item for item in parsed_tools if item[1] == "activate_work"), None
                )
                if activate_call is not None:
                    raw_effort = str(activate_call[2].get("effort") or "").strip().lower()
                    chosen_effort = raw_effort if raw_effort in work_efforts else ""
                    async with self._locked(owner):
                        run = owner.state.active_run(run_id)
                        if run is None:
                            return False, ""
                        if accumulated_text.strip():
                            self._update_item(
                                owner,
                                ItemUpdate(
                                    turn_id=instant_turn_id,
                                    item_id=instant_item_id,
                                    kind="text",
                                    text=accumulated_text,
                                    complete=True,
                                ),
                                run,
                            )
                            await self._flush_locked(owner)
                        self._publish_activity(
                            owner,
                            run_id=run_id,
                            phase="thinking",
                            label="",
                            source="sdk",
                        )
                    return True, chosen_effort

                # Check if web_search, image_search, or web_fetch was requested (and we have rounds left)
                web_calls = [
                    item for item in parsed_tools if item[1] in {"web_search", "image_search", "web_fetch", "register_graphics", "register_ui", "read_miniapp", "edit_miniapp", "generate_ui", "compose_message"}
                ]
                if web_calls and round_idx < max_rounds - 1:
                    assistant_blocks: list[dict[str, Any]] = []
                    if accumulated_text.strip():
                        assistant_blocks.append({"type": "text", "text": accumulated_text})
                        async with self._locked(owner):
                            run = owner.state.active_run(run_id)
                            if run is None:
                                return False, ""
                            self._update_item(
                                owner,
                                ItemUpdate(
                                    turn_id=instant_turn_id,
                                    item_id=instant_item_id,
                                    kind="text",
                                    text=accumulated_text,
                                    complete=True,
                                ),
                                run,
                            )
                            await self._flush_locked(owner)

                    tool_results_blocks: list[dict[str, Any]] = []
                    composed_calls = iter(tb for tb in ordered_tools if tb["name"] in {"generate_ui","compose_message"})
                    displayed_edits = set()
                    for call_id, tool_name, args_obj in web_calls:
                        if tool_name in {"generate_ui","compose_message"}:
                            tb = next(composed_calls)
                            try:
                                if not tb.get("ended"):
                                    raise ValueError("The visual tool call ended before its arguments were complete.")
                                if tb.get("ui_oversize"):
                                    raise ValueError("Visual composition exceeds the tool's source limit.")
                                if not await publish_composed_ui(tb,"".join(tb["chunks"]),done=True):
                                    continue
                                result = (f"Native UI {tb['ui_id']} displayed in the chat. Do not register it or repeat its definition."
                                          if tool_name=="generate_ui" else "The composed answer is already displayed. Do not repeat it.")
                                error = False
                            except (ValueError, TypeError, RecursionError) as exc:
                                await settle_unfinished_ui(tb)
                                result = str(exc)
                                error = True
                            assistant_blocks.append({"type":"tool_use","id":call_id,"name":tool_name,"input":args_obj})
                            tool_results_blocks.append({"type":"tool_result","tool_use_id":call_id,
                                "content":result,"is_error":error})
                            continue
                        if tool_name in {"register_graphics","register_ui","read_miniapp","edit_miniapp"}:
                            tool_input = args_obj
                            ui_title = tool_name
                            activity_label = {"register_ui":"Preparando interface","register_graphics":"Preparando gráficos","read_miniapp":"Lendo versão do miniapp","edit_miniapp":"Editando miniapp"}[tool_name]
                            tool_item_id = f"instant-graphics-{run_id}-{round_idx}-{call_id}"
                        elif tool_name == "web_search":
                            query = str(args_obj.get("query") or "").strip()
                            tool_input = {"query": query}
                            ui_title = "WebSearch"
                            activity_label = f"Pesquisando: {query}"[:120]
                            tool_item_id = f"instant-search-{run_id}-{round_idx}-{call_id}"
                        elif tool_name == "image_search":
                            query = str(args_obj.get("query") or "").strip()
                            raw_limit = args_obj.get("limit")
                            limit_val = int(raw_limit) if isinstance(raw_limit, int) and 1 <= raw_limit <= 10 else 8
                            tool_input = {"query": query, "limit": limit_val}
                            ui_title = "WebSearch"
                            activity_label = f"Buscando imagens: {query}"[:120]
                            tool_item_id = f"instant-images-{run_id}-{round_idx}-{call_id}"
                        else:
                            url = str(args_obj.get("url") or "").strip()
                            tool_input = {"url": url}
                            ui_title = "WebFetch"
                            activity_label = f"Abrindo: {url}"[:120]
                            tool_item_id = f"instant-fetch-{run_id}-{round_idx}-{call_id}"

                        assistant_blocks.append(
                            {
                                "type": "tool_use",
                                "id": call_id,
                                "name": tool_name,
                                "input": tool_input,
                            }
                        )
                        tool_input_json = _json.dumps(tool_input, ensure_ascii=False)
                        async with self._locked(owner):
                            run = owner.state.active_run(run_id)
                            if run is None:
                                return False, ""
                            self._update_item(
                                owner,
                                ItemUpdate(
                                    turn_id=instant_turn_id,
                                    item_id=tool_item_id,
                                    kind="tool_call",
                                    title=ui_title,
                                    text=tool_input_json,
                                    raw={"input": tool_input},
                                    complete=False,
                                ),
                                run,
                            )
                            await self._flush_locked(owner)
                            self._publish_activity(
                                owner,
                                run_id=run_id,
                                phase="tool",
                                label=activity_label,
                                source="sdk",
                            )
                        try:
                            if tool_name in {"register_graphics","register_ui"}:
                                formatted_hits = await asyncio.to_thread(register_ui if tool_name=="register_ui" else register_graphics, tool_input)
                            elif tool_name in {"read_miniapp","edit_miniapp"}:
                                formatted_hits = await asyncio.to_thread(read_miniapp if tool_name=="read_miniapp" else edit_miniapp, tool_input, feedback_scope)
                            elif tool_name == "web_search":
                                query = tool_input["query"]
                                hits = await web_client.search(query) if query else []
                                if hits:
                                    formatted_hits = "\n\n".join(
                                        f"[{i + 1}] {h.title}\nURL: {h.url}"
                                        for i, h in enumerate(hits)
                                    )
                                else:
                                    formatted_hits = "Nenhum resultado encontrado para esta consulta."
                            elif tool_name == "image_search":
                                query = str(tool_input["query"])
                                limit_val = int(tool_input.get("limit") or 8)
                                imgs = await web_client.search_images(query, limit=limit_val) if query else []
                                if imgs:
                                    formatted_hits = "\n\n".join(
                                        f"[{i + 1}] {img['title']}\nURL: {img['url']}\nThumbnail: {img['thumbnail']}"
                                        for i, img in enumerate(imgs)
                                    )
                                else:
                                    formatted_hits = "Nenhuma imagem encontrada para esta consulta."
                            else:
                                url = tool_input["url"]
                                if not url:
                                    raise ValueError("URL vazia.")
                                fetched = await web_client.fetch(url, egress=web_egress)
                                header_title = f"Título: {fetched.title}\n" if fetched.title else ""
                                formatted_hits = (
                                    f"{header_title}URL: {fetched.url}\n\n"
                                    f"{(fetched.data or '')[:12000]}"
                                ).strip()
                            is_error = False
                        except Exception as web_exc:
                            action_desc = (
                                "pesquisar na web"
                                if tool_name == "web_search"
                                else ("buscar imagens" if tool_name == "image_search" else "abrir a página")
                            )
                            formatted_hits = f"Erro ao {action_desc}: {web_exc}"
                            is_error = True

                        async with self._locked(owner):
                            run = owner.state.active_run(run_id)
                            if run is None:
                                return False, ""
                            self._update_item(
                                owner,
                                ItemUpdate(
                                    turn_id=instant_turn_id,
                                    item_id=tool_item_id,
                                    kind="tool_call",
                                    title=ui_title,
                                    text=tool_input_json,
                                    raw={"input": tool_input},
                                    complete=True,
                                ),
                                run,
                            )
                            self._update_item(
                                owner,
                                ItemUpdate(
                                    turn_id=instant_turn_id,
                                    item_id=f"result:{tool_item_id}",
                                    kind="tool_result",
                                    text=formatted_hits,
                                    raw={"is_error": is_error},
                                    complete=True,
                                ),
                                run,
                            )
                            await self._flush_locked(owner)
                            if tool_name=="edit_miniapp" and not is_error:
                                revision_id=tool_input["ids"][0]
                                revision_item=f"{tool_item_id}-revision"
                                revision_text=f'```koda-ui\n<ui id="{revision_id}">\n{{"revision":true}}\n</ui>\n```'
                                self._update_item(owner,ItemUpdate(turn_id=instant_turn_id,item_id=revision_item,
                                    kind="text",text=revision_text,complete=True),run)
                                await self._flush_locked(owner)
                                composed_ui[revision_item]=revision_text
                                displayed_edits.add(call_id)
                                formatted_hits="The edited miniapp is already displayed as a new version. Do not repeat it."

                        tool_results_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": call_id,
                                "content": formatted_hits,
                                "is_error": is_error,
                            }
                        )

                    if any(not block["is_error"] and block["content"].startswith("KODA_GRAPHICS_V1:")
                           for block in tool_results_blocks):
                        # Bind receipts before a client can report an error while streaming the visual.
                        transcript = await self._store.run_items(owner.state.session.id, run_id)
                        await asyncio.to_thread(chart_feedback.bind_receipts, feedback_scope, transcript)
                        registered_visual = True
                    conversation.append({"role": "assistant", "content": assistant_blocks})
                    conversation.append({"role": "user", "content": tool_results_blocks})
                    # A complete display/compose call is the final reply; no continuation
                    # request unless another tool needs a response or the renderer fails.
                    if not (tool_results_blocks and all(call[1] in {"generate_ui","compose_message"} or call[0] in displayed_edits for call in web_calls)
                            and not any(block["is_error"] for block in tool_results_blocks)):
                        continue

                async with self._locked(owner):
                    run = owner.state.active_run(run_id)
                    if run is None:
                        return False, ""
                    if accumulated_text.strip():
                        self._update_item(owner, ItemUpdate(
                            turn_id=instant_turn_id, item_id=instant_item_id, kind="text",
                            text=accumulated_text, complete=True,
                        ), run)
                    await self._flush_locked(owner)
                # The UI may be off-screen. Do not wait indefinitely or invent success.
                # A bounded extra model round delivers real feedback without a visible user turn.
                if may_repair:
                    transcript=await self._store.run_items(owner.state.session.id,run_id)
                    registered=any("KODA_GRAPHICS_V1:" in (it.text+it.detail) for it in transcript)
                    if registered:
                        await asyncio.to_thread(chart_feedback.finalize_missing,feedback_scope,run_id,transcript)
                    rows = []
                    expected = chart_feedback.closed_visual_ids(accumulated_text)
                    for composed_source in composed_ui.values():
                        expected.update(chart_feedback.closed_visual_ids(composed_source))
                    for attempt in range(8 if registered else 0):
                        if owner.state.run is None or owner.state.run.stop_requested: break
                        pending = await asyncio.to_thread(chart_feedback.pending_feedback, feedback_scope, run_id)
                        rows = chart_feedback.repair_feedback(pending)
                        if rows or (expected and expected.issubset({chart_feedback.feedback_visual_id(row) for row in pending})):
                            break
                        if attempt < 7: await asyncio.sleep(.25)
                    if rows:
                        patch_target = find_visual_repair(rows)
                        candidates = patch_target[2] if patch_target else set()
                        assistant_graphics += chart_feedback.feedback_context(rows,continuation=True,patch_ids=candidates)
                        assistant_graphics += "Previously displayed assistant text (data): " + json.dumps(accumulated_text[-14000:],ensure_ascii=False)
                        pending_delivery = rows
                        feedback_round_used = True
                        continue
                async with self._locked(owner):
                    run = owner.state.active_run(run_id)
                    if run is None: return False, ""
                    if run.stop_requested:
                        await self._finish_locked(owner, "interrupted")
                        return False, ""
                    if has_consumed_tokens:
                        await self._commit_progress(owner, SessionProgress(
                            owner.state.session,
                            run=run.model_copy(update={"consumed_tokens": total_consumed_tokens}),
                        ))
                    await self._finish_locked(owner, "completed")
                return False, ""

        return False, ""

    async def _work(
        self, owner: _SessionRuntime, run_id: str, selection: HarnessSelection,
        paths: tuple[Path, ...] = (),
    ) -> None:
        finished = owner.finished
        run_text = owner.state.run.text if owner.state.run is not None else ""
        quick = run_text.startswith("/fast ") and bool(run_text[6:].strip())
        try:
            if run_text and selection.reasoning_effort == "instant" and not quick:
                escalated, chosen_effort = await self._work_instant_guarded(owner, run_id, selection, paths)
                if not escalated:
                    return
                selection = await self._factory(owner.state.session.harness).prepare(
                    selection.model, chosen_effort or None, selection.mode
                )
            instant_context_prefix = await self._build_instant_context_prefix(owner, run_id) if run_text else ""
            connection = owner.connection
            if connection is not None and (
                owner.connection_cwd != owner.state.session.cwd or not connection.supports(selection)
            ):
                await self._close_connection(owner)
                connection = None
            if connection is None:
                open_sink = lambda event: self._event(owner, event)
                open_params = inspect.signature(selection.open).parameters
                if "session_id" in open_params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in open_params.values()
                ):
                    connection = await selection.open(
                        owner.state.session.cwd,
                        open_sink,
                        session_id=owner.state.session.id,
                    )
                else:
                    connection = await selection.open(
                        owner.state.session.cwd, open_sink
                    )
                owner.connection = connection
                owner.connection_cwd = owner.state.session.cwd
                owner.generation = connection.generation
            thread_id = owner.state.session.native_thread_id
            if thread_id is None:
                async with self._locked(owner):
                    if owner.state.run and owner.state.run.stop_requested:
                        await self._finish_locked(owner, "interrupted")
                        return
                native = await connection.create_thread()
            elif owner.loaded_thread_id != thread_id:
                try:
                    native = await connection.resume_thread(thread_id)
                except NativeHistoryMissing:
                    if owner.state.session.native_may_have_input:
                        raise
                    native = await connection.create_thread()
            else:
                native = None
            async with self._locked(owner):
                if native is not None:
                    await self._commit_progress(
                        owner,
                        owner.state.attach_thread(
                            native.id, native.permission_defaults
                        ),
                    )
                    await self._recover_locked(owner, native)
                    owner.loaded_thread_id = native.id
                    native = None
                run = owner.state.active_run(run_id)
                if run is None:
                    return
                if run.stop_requested or not self._accepting:
                    await self._finish_locked(owner, "interrupted")
                    return
            feedback_scope = "fcc:" + owner.state.session.id
            try:
                recent = await self._store.read_history(owner.state.session.id, None, ())
                await asyncio.to_thread(chart_feedback.bind_receipts, feedback_scope, recent.items)
            except Exception:
                pass
            previous_feedback = await asyncio.to_thread(chart_feedback.pending_feedback, feedback_scope)
            feedback_prefix = chart_feedback.feedback_context(previous_feedback) + await asyncio.to_thread(chart_feedback.miniapp_context,feedback_scope)
            turn_prompt = run.text
            if instant_context_prefix:
                if quick:
                    turn_prompt = f"/fast {instant_context_prefix}{run.text[6:]}"
                else:
                    turn_prompt = f"{instant_context_prefix}{run.text}"
            # The session proxy sends renderer diagnostics as assistant history,
            # not as part of the text entered by the user.
            owner.graphics_context = (run.id,feedback_prefix) if feedback_prefix else None
            start_turn = connection.start_turn
            with_images = paths and "image_paths" in inspect.signature(start_turn).parameters
            prompt, images = (image_attachment_inputs(turn_prompt, paths)
                              if with_images else (turn_prompt, ()))
            async with self._locked(owner):
                run = owner.state.active_run(run_id)
                if run is None:
                    return
                if run.stop_requested or not self._accepting:
                    await self._finish_locked(owner, "interrupted")
                    return
                progress = owner.state.prepare_submission()
                await self._commit_progress(owner, progress)
                self._publish(owner, "run.updated")
                defaults = progress.session.native_permission_defaults
                assert defaults is not None
            if prompt == "" and owner.waiting_subagents:
                await self._resume_waiting_subagents(owner, run_id, connection, selection, defaults)
            if with_images:
                turn_id = await start_turn(prompt, selection, run.id, defaults, image_paths=images)
            else:
                turn_id = await start_turn(prompt, selection, run.id, defaults)
            await asyncio.to_thread(chart_feedback.acknowledge_feedback, feedback_scope, previous_feedback)
            async with self._locked(owner):
                if owner.state.active_run(run_id) is None:
                    return
                await self._commit_progress(owner, owner.state.bind_turn(turn_id))
                self._publish(owner, "run.updated")
                self._schedule_interrupt(owner)
            await finished.wait()
        except asyncio.CancelledError:
            if self._stopping and owner.state.run is not None and owner.state.run.error_details.get("fcc_waiting_quota") is True:
                raise
            await self._fail(
                owner,
                run_id,
                "Code session initialization was interrupted.",
                interrupted=True,
            )
            raise
        except Exception as exc:
            await self._fail(owner, run_id, _error_message(exc))
        finally:
            if not self._accepting or owner.storage_failed:
                await self._close_connection(owner)

    async def _recover_locked(
        self, owner: _SessionRuntime, native: NativeThread
    ) -> None:
        session_id = owner.state.session.id
        saved_runs = await self._store.runs(session_id)
        if cli_history.linked(owner.state.session) and saved_runs:
            _, _, _, external = await asyncio.to_thread(
                cli_history.read, owner.state.session, self.catalog("codex"), saved_runs[0].created_at
            )
            native = replace(native, turns=tuple(t for t in native.turns if t.id not in external))
        known_ids = {run.id for run in saved_runs}
        known_ids.update(f"{run.id}:screen" for run in saved_runs if run.previous_native_turn_id)
        message_ids = {
            item.client_id for turn in native.turns for item in turn.items
            if item.kind == "user" and item.client_id and item.client_id not in known_ids
        }
        message_runs = {}
        for message_id in message_ids:
            receipt = await self._store.get_item(session_id, message_id)
            if receipt is not None and receipt.kind == "user" and receipt.raw.get("fcc_message_receipt") is True:
                message_runs[message_id] = receipt.run_id
        for turn, run in owner.state.match_history(native, saved_runs, message_runs):
            owner.state.remember_items(
                await self._store.run_items(owner.state.session.id, run.id),
                (run,),
            )
            for item in turn.items:
                if item.kind == "user" and chart_feedback.is_internal_feedback(item.text) and (not item.client_id or item.client_id.startswith("koda-graphics-")):
                    continue
                if (
                    run.previous_native_turn_id and item.kind == "user"
                    and item.client_id == f"{run.id}:screen"
                ):
                    # Older continued turns have an internal user item.
                    continue
                self._update_item(owner, item, run, historical=True)
            items = owner.state.pending_items
            await self._commit_progress(
                owner, SessionProgress(owner.state.session, run=run, items=items)
            )
            owner.state.acknowledge_flush()
            self._publish(
                owner,
                "run.updated",
                runs=[run.model_dump(mode="json")],
                items=[item.model_dump(mode="json") for item in items],
            )
            owner.state.prune()

    def _schedule_interrupt(self, owner: _SessionRuntime) -> None:
        run, connection = owner.state.run, owner.connection
        if (
            run is None
            or connection is None
            or not run.stop_requested
            or not run.native_turn_id
            or not owner.state.busy
            or owner.interrupt_for == run.id
        ):
            return
        owner.interrupt_for = run.id
        owner.interrupt_task = self._job(
            self._interrupt(owner, connection, run, owner.finished)
        )

    async def _interrupt(
        self,
        owner: _SessionRuntime,
        connection: HarnessConnection,
        run: CodeRun,
        finished: asyncio.Event,
    ) -> None:
        assert run.native_turn_id is not None
        try:
            await connection.interrupt(run.native_turn_id)
            async with asyncio.timeout(5):
                await finished.wait()
            return
        except Exception:
            pass
        async with self._locked(owner):
            if (
                owner.connection is not connection
                or owner.state.run is None
                or owner.state.run.id != run.id
                or not owner.state.busy
            ):
                return
            self._detach_connection_locked(owner)
        await connection.close()
        async with self._locked(owner):
            if owner.state.run and owner.state.run.id == run.id and owner.state.busy:
                await self._finish_locked(
                    owner,
                    "interrupted",
                    "Codex did not stop normally; its session process was closed.",
                )

    async def _deliver_answer(
        self, owner: _SessionRuntime, prompt: CodePrompt, response: JsonObject
    ) -> None:
        connection = owner.connection
        if connection is None:
            return
        try:
            async with self._locked(owner):
                if (
                    owner.generation != prompt.generation
                    or owner.state.pending_answer(prompt.id, prompt.generation) is None
                ):
                    return
            await connection.respond(prompt.request_id, response)
            async with self._locked(owner):
                if owner.generation == prompt.generation:
                    resolved = owner.state.resolve_answer(prompt.id, prompt.generation)
                    if resolved is not None:
                        await self._commit_progress(
                            owner,
                            SessionProgress(owner.state.session, prompts=(resolved,)),
                        )
                        self._publish_prompt(owner, resolved)
        except CodeConflictError:
            async with self._locked(owner):
                expired = owner.state.expire_answer(prompt.id)
                if expired is not None:
                    await self._commit_progress(
                        owner, SessionProgress(owner.state.session, prompts=(expired,))
                    )
                    self._publish_prompt(owner, expired)
        except Exception as exc:
            if owner.state.run and owner.state.busy:
                await self._fail(
                    owner,
                    owner.state.run.id,
                    "The native answer could not be confirmed. It was not resent. "
                    + _error_message(exc),
                )
            else:
                await self._close_connection(owner)

    async def _event(self, owner: _SessionRuntime, event: HarnessEvent) -> None:
        try:
            async with self._locked(owner):
                if owner.deleted or event.generation != owner.generation:
                    return
                if (
                    event.kind == "turn_completed"
                    and event.status == "failed"
                    and event.thread_id is not None
                    and event.thread_id != owner.state.session.native_thread_id
                    and event.raw.get("fcc_owned_subagent") is True
                    and owner.state.session.status == "ready"
                ):
                    run = owner.state.run
                    if (
                        run is not None
                        and owner.state.busy
                        and not run.stop_requested
                        and self._accepting
                        and self._quota_resume_delay is not None
                        and owner.state.session.harness == "codex"
                        and run.model.startswith("openai/")
                        and _quota_failure(event.message, event.error_details)
                    ):
                        await self._pause_subagent_for_quota_locked(owner, run, event.thread_id)
                    return
                if not owner.state.accepts_event(event):
                    return
                if event.kind == "context_usage":
                    progress = owner.state.context_usage(event.context_used_tokens)
                    if progress is not None:
                        await self._commit_progress(owner, progress)
                        self._publish(owner, "session.updated")
                    return
                run = owner.state.run
                known_turn = False
                if (
                    event.kind == "turn_started"
                    and event.turn_id is not None
                    and run is not None
                    and run.native_turn_id is None
                ):
                    known_turn = await self._store.has_native_turn(
                        owner.state.session.id, event.turn_id
                    )
                matches = owner.state.matches_turn(event, known_turn=known_turn)
                if event.kind == "activity" and matches and run is not None:
                    # A short SDK-authored summary is not persisted as a message.
                    # Guard the boundary so tool output/credentials never become a label.
                    phase = event.raw.get("phase")
                    # The two SDK status labels are fixed strings, not freeform
                    # model content. Keep the ellipsis used by the app shimmer.
                    label = ("Compactando conversa…" if phase == "compacting"
                             else "Pensando..." if phase in {"compact_end", "thinking"}
                             else _description(event.message))
                    if (label and event.raw.get("source") == "sdk" and
                            phase in {"summary", "tool", "thinking", "compacting", "compact_end"} and
                            (event.raw.get("heartbeat") is True or owner.last_activity != (run.id, phase, label))):
                        owner.last_activity = (run.id, phase, label)
                        self._publish_activity(owner, run_id=run.id, phase=phase,
                                               label=label, source="sdk")
                elif event.kind == "run_usage" and matches and run is not None and event.consumed_tokens is not None:
                    await self._commit_progress(owner, SessionProgress(
                        owner.state.session, run=run.model_copy(update={"consumed_tokens": event.consumed_tokens})
                    ))
                    self._publish(owner, "run.updated")
                elif (
                    event.kind in {"turn_started", "turn_completed"}
                    and matches
                    and run is not None
                ):
                    assert event.turn_id is not None
                    await self._commit_progress(
                        owner, owner.state.bind_turn(event.turn_id)
                    )
                    if event.kind == "turn_completed":
                        if run.error_details.get("fcc_waiting_quota") is True:
                            return
                        if (
                            event.status == "failed"
                            and not run.stop_requested
                            and self._accepting
                            and self._quota_resume_delay is not None
                            and owner.state.session.harness == "codex"
                            and run.model.startswith("openai/")
                            and _quota_failure(event.message, event.error_details)
                        ):
                            if (self._new_turn_quota is not None and run.text.strip() and not run.consumed_tokens
                                    and not cli_history.linked(owner.state.session)
                                    and not any(i.run_id == run.id and i.kind != "user"
                                                for i in owner.state.items.values())):
                                blocked, reset = await self._probe_new_turn_quota()
                                info = (event.error_details or {}).get("codexErrorInfo")
                                explicit_usage = info == "usageLimitExceeded" or isinstance(info, dict) and "usageLimitExceeded" in info
                                if blocked is True or blocked is None and explicit_usage:
                                    await self._offer_before_work_locked(owner, run, reset)
                                else:
                                    # An isolated 429/timeout isn't proof the user's quota ran out.
                                    await self._finish_locked(owner, event.status, event.message, event.error_details)
                            else:
                                await self._pause_for_quota_locked(owner, event.message, event.error_details)
                        else:
                            await self._finish_locked(
                                owner, event.status, event.message, event.error_details,
                                confirmed_restart=(event.status == "interrupted"
                                                   and owner.restart_candidate == run.id
                                                   and _restart_boundary_clear(owner, run)),
                            )
                    else:
                        self._publish(owner, "run.updated")
                        self._schedule_interrupt(owner)
                elif (
                    event.kind == "item"
                    and event.item is not None
                    and event.item.kind == "subagent_auto_review"
                    and run is not None
                ):
                    await self._remember_native_item(owner, event.item)
                    item, changed = owner.state.stage_review(
                        event.item, event.generation
                    )
                    if item is None:
                        return
                    if changed:
                        self._version += 1
                    await self._flush_locked(owner)
                elif (
                    event.kind == "item"
                    and event.item is not None
                    and matches
                    and run is not None
                ):
                    if event.item.kind == "user" and chart_feedback.is_internal_feedback(event.item.text) and (not event.item.client_id or event.item.client_id.startswith("koda-graphics-")):
                        return
                    await self._remember_native_item(owner, event.item)
                    self._update_item(owner, event.item, run)
                    # Tool arguments (including their `description` field) are
                    # displayed in the tool panel, NOT as SDK-generated progress.
                    # Only genuine SDK summaries / compaction events above
                    # publish activity.updated. The app uses "Pensando..." when
                    # a model-authored summary is unavailable.
                    if event.item.complete or owner.state.dirty_characters >= 4096:
                        await self._flush_locked(owner)
                        if event.item.complete and event.item.kind == "text" and ("</chart>" in event.item.text or "</ui>" in event.item.text or "</koda-span>" in event.item.text):
                            self._job(self._deliver_graphics_to_owner(owner))
                    elif owner.flush_task is None or owner.flush_task.done():
                        owner.flush_task = self._job(self._flush_later(owner))
                elif event.kind == "prompt" and event.prompt is not None:
                    request = event.prompt
                    owner.restart_candidate = None
                    if request.turn_id is not None and not matches:
                        return
                    if owner.state.has_prompt(
                        request, event.generation
                    ) or await self._store.has_prompt_request(
                        owner.state.session.id,
                        event.generation,
                        request.request_id,
                    ):
                        return
                    await self._flush_locked(owner)
                    progress = owner.state.prepare_prompt(request, event.generation)
                    await self._commit_progress(owner, progress)
                    self._publish_prompt(owner, progress.prompts[0])
                elif event.kind == "resolved":
                    for resolved in owner.state.resolve_request(
                        event.request_id, event.generation
                    ):
                        await self._commit_progress(
                            owner,
                            SessionProgress(owner.state.session, prompts=(resolved,)),
                        )
                        self._publish_prompt(owner, resolved)
                elif run is not None and (
                    (event.kind == "error" and matches)
                    or (event.kind == "notice" and event.message)
                ):
                    await self._flush_locked(owner)
                    item = owner.state.prepare_notice(event)
                    await self._commit_progress(
                        owner, SessionProgress(owner.state.session, items=(item,))
                    )
                    self._publish(
                        owner, "item.updated", item=item.model_dump(mode="json")
                    )
                elif event.kind == "closed":
                    self._detach_connection_locked(owner)
                    if owner.state.busy and not (run and run.error_details.get("fcc_waiting_quota") is True):
                        await self._finish_locked(
                            owner,
                            "interrupted" if run and run.stop_requested else "failed",
                            event.message or "The Codex process ended.",
                        )
                    await self._expire_prompts_locked(owner)
        except Exception as exc:
            if owner.state.run and owner.state.busy:
                # Teardown must not wait for this native event dispatcher from inside
                # its own callback. A separate owned job closes the connection.
                self._job(self._fail(owner, owner.state.run.id, _error_message(exc)))
            else:
                logger.warning(
                    "Code session event could not be saved: exc_type={}",
                    type(exc).__name__,
                )

    async def _remember_native_item(
        self, owner: _SessionRuntime, update: ItemUpdate
    ) -> None:
        if owner.state.native_item(update) is not None:
            return
        saved = await self._store.get_native_item(
            owner.state.session.id, update.turn_id, update.item_id
        )
        if saved is not None:
            run = owner.state.runs.get(saved.run_id)
            if run is None:
                run = await self._store.get_run(owner.state.session.id, saved.run_id)
            assert run is not None
            owner.state.remember_items((saved,), (run,))

    def _update_item(
        self,
        owner: _SessionRuntime,
        update: ItemUpdate,
        run: CodeRun,
        *,
        historical: bool = False,
    ) -> None:
        if update.kind == "user":
            # An earlier build placed these exact generated envelopes before
            # the real prompt. Clean native echoes, not the original receipt.
            if update.text != run.text:
                prefix, visible = chart_feedback.split_graphics_prefix(update.text)
                if prefix:
                    if not visible.strip():
                        return
                    update = replace(update,text=visible)
        _, changed = owner.state.stage_item(update, run, historical=historical)
        if changed:
            self._version += 1

    async def _flush_later(self, owner: _SessionRuntime) -> None:
        await asyncio.sleep(0.25)
        try:
            async with self._locked(owner):
                if not owner.deleted and not owner.storage_failed:
                    await self._flush_locked(owner)
        except Exception as exc:
            if owner.state.run:
                await self._fail(owner, owner.state.run.id, _error_message(exc))

    async def _flush_locked(self, owner: _SessionRuntime) -> None:
        items = owner.state.pending_items
        if not items:
            return
        await self._commit_progress(
            owner, SessionProgress(owner.state.session, items=items)
        )
        owner.state.acknowledge_flush()
        for run_id in {item.run_id for item in items if item.kind in {"tool_call","tool_result"} and "KODA_GRAPHICS_V1:" in (item.text + item.detail)}:
            try:
                transcript = await self._store.run_items(owner.state.session.id, run_id)
                await asyncio.to_thread(chart_feedback.bind_receipts, "fcc:" + owner.state.session.id, transcript)
            except Exception as exc:
                logger.warning("Could not bind graphics receipt: {}", type(exc).__name__)
        for item in sorted(items, key=lambda item: item.sequence):
            self._publish(
                owner,
                "item.updated",
                item=item.model_dump(mode="json"),
                runs=[owner.state.runs[item.run_id].model_dump(mode="json")],
            )

    async def _pause_subagent_for_quota_locked(
        self, owner: _SessionRuntime, run: CodeRun, child_thread_id: str
    ) -> None:
        if child_thread_id in owner.waiting_subagents:
            return
        owner.waiting_subagents.add(child_thread_id)
        existing = [
            tid for tid in run.error_details.get("fcc_waiting_subagents", ())
            if isinstance(tid, str) and tid
        ]
        merged = sorted({*existing, *owner.waiting_subagents})
        updated = run.model_copy(update={
            "error_details": {**run.error_details, "fcc_waiting_subagents": merged},
        })
        await self._commit_progress(owner, SessionProgress(owner.state.session, run=updated))
        self._publish(owner, "run.updated")
        self._publish_activity(
            owner, run_id=run.id, phase="quota_wait",
            label=_SUBAGENT_QUOTA_WAIT_LABEL, source="fcc_quota",
        )
        if (
            run.error_details.get("fcc_waiting_quota") is not True
            and (owner.quota_task is None or owner.quota_task.done())
            and (owner.subagent_quota_task is None or owner.subagent_quota_task.done())
        ):
            owner.subagent_quota_task = self._job(self._wait_for_subagents_quota(owner, run.id))

    async def _wait_for_subagents_quota(self, owner: _SessionRuntime, run_id: str) -> None:
        """Wait for quota renewal and resume paused subagent turns on their own threads."""
        assert self._quota_resume_delay is not None
        await asyncio.sleep(_QUOTA_RESUME_INITIAL_DELAY)
        try:
            while self._accepting:
                async with self._locked(owner):
                    run = owner.state.active_run(run_id)
                    if (
                        run is None or run.stop_requested or owner.storage_failed
                        or not owner.waiting_subagents
                        or run.error_details.get("fcc_waiting_quota") is True
                    ):
                        return
                    selected = owner.state.session
                    connection = owner.connection
                    defaults = selected.native_permission_defaults
                    minutes = owner.persistent_minutes
                try:
                    delay = await self._quota_resume_delay()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Subagent quota availability check failed: {}", type(exc).__name__)
                    delay = 60.0
                if delay is not None:
                    await asyncio.sleep(max(1.0, delay))
                    continue
                if connection is None or defaults is None:
                    return
                try:
                    selection = await self._prepare_turn(
                        selected.model_copy(update={
                            "model": run.model, "reasoning_effort": run.reasoning_effort, "mode": run.mode,
                        }),
                        minutes if isinstance(minutes, int) else None,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await asyncio.sleep(60.0)
                    continue
                await self._resume_waiting_subagents(owner, run_id, connection, selection, defaults)
                if not owner.waiting_subagents:
                    return
                await asyncio.sleep(60.0)
        finally:
            if owner.subagent_quota_task is asyncio.current_task():
                owner.subagent_quota_task = None

    async def _resume_waiting_subagents(
        self,
        owner: _SessionRuntime,
        run_id: str,
        connection: HarnessConnection,
        selection: HarnessSelection,
        defaults: JsonObject,
    ) -> None:
        continuar = getattr(connection, "continue_subagent_turn", None)
        if not callable(continuar):
            return
        async with self._locked(owner):
            child_ids = sorted(owner.waiting_subagents)
        if not child_ids:
            return
        done: set[str] = set()
        for child_id in child_ids:
            try:
                await continuar(child_id, selection, defaults)
                done.add(child_id)
            except asyncio.CancelledError:
                raise
            except (NativeHistoryMissing, CodeConflictError) as exc:
                message = _error_message(exc)
                if _quota_failure(message):
                    logger.info("Subagent {} still rate-limited on resume; will retry", child_id)
                else:
                    logger.warning("Could not resume subagent {}: {}", child_id, message)
                    done.add(child_id)
            except Exception as exc:
                message = _error_message(exc)
                logger.warning("Could not resume subagent {}: {}", child_id, message)
                if not _quota_failure(message):
                    done.add(child_id)
        if not done:
            return
        async with self._locked(owner):
            owner.waiting_subagents.difference_update(done)
            run = owner.state.active_run(run_id)
            if run is not None and "fcc_waiting_subagents" in run.error_details:
                details = dict(run.error_details)
                remaining = sorted(owner.waiting_subagents)
                if remaining:
                    details["fcc_waiting_subagents"] = remaining
                else:
                    details.pop("fcc_waiting_subagents", None)
                updated = run.model_copy(update={"error_details": details})
                await self._commit_progress(owner, SessionProgress(owner.state.session, run=updated))
                self._publish(owner, "run.updated")

    async def _pause_for_quota_locked(
        self, owner: _SessionRuntime, message: str | None, details: JsonObject | None
    ) -> None:
        run = owner.state.run
        assert run is not None and run.native_turn_id is not None
        owner.work_visuals.clear()
        if owner.subagent_quota_task is not None:
            owner.subagent_quota_task.cancel()
            owner.subagent_quota_task = None
        pause_at = now_ms()
        # Retain persisted work and retire native prompts atomically with the pause.
        await self._flush_locked(owner)
        prompts = owner.state.expire_prompts()
        saved_subagents = sorted({
            *(tid for tid in run.error_details.get("fcc_waiting_subagents", ()) if isinstance(tid, str) and tid),
            *owner.waiting_subagents,
        })
        owner.waiting_subagents.update(saved_subagents)
        waiting_details: JsonObject = {
            **{k: v for k, v in (details or {}).items() if not k.startswith("fcc_")},
            "fcc_waiting_quota": True,
            "fcc_persistent_minutes": owner.persistent_minutes,
            **({"fcc_waiting_subagents": saved_subagents} if saved_subagents else {}),
        }
        waiting = run.model_copy(update={
            "error": _QUOTA_WAIT_LABEL,
            "error_details": waiting_details,
        })
        await self._commit_progress(
            owner, SessionProgress(owner.state.session, run=waiting, prompts=prompts), clock_at=pause_at,
        )
        self._publish(owner, "run.updated")
        for prompt in prompts:
            self._publish_prompt(owner, prompt)
        if owner.quota_task is None or owner.quota_task.done():
            owner.quota_task = self._job(self._wait_for_quota(owner, run.id))

    async def _offer_before_work_locked(self, owner: _SessionRuntime, run: CodeRun, reset: int | None,
                                        paths: Sequence[Path] = ()) -> None:
        await self._flush_locked(owner)
        if not self._accepting or run.stop_requested:
            await self._finish_locked(owner, "interrupted")
            return
        offered = run.model_copy(update={
            "error": _NEW_TURN_QUOTA_ERROR,
            "error_details": _new_turn_quota_offer(reset, owner.persistent_minutes, paths),
            "active_work_ms": 0, "active_work_started_at": None,
        })
        await self._commit_progress(owner, SessionProgress(owner.state.session, run=offered))
        self._publish(owner, "run.updated")

    async def _probe_new_turn_quota(self) -> tuple[bool | None, int | None]:
        if self._new_turn_quota is None:
            return None, None
        try:
            blocked, reset = await self._new_turn_quota()
            return blocked, reset if type(reset) is int and reset > now_ms() else None
        except Exception as exc:
            logger.warning("New turn quota check unavailable: {}", type(exc).__name__)
            return None, None

    async def schedule_quota_start(self, session_id: str, run_id: str) -> CodeRun:
        return await self._command(self._schedule_quota_start(session_id, run_id))

    async def _schedule_quota_start(self, session_id: str, run_id: str) -> CodeRun:
        _validate_id(run_id)
        owner = await self._owner(session_id)
        async with self._locked(owner):
            self._require_available()
            self._check_owner(owner)
            receipt = await self._store.get_run(session_id, run_id)
            if receipt is None:
                raise CodeNotFoundError("Code turn not found.")
            run = owner.state.active_run(run_id)
            if run is None or run.stop_requested:
                return receipt  # A delayed/repeated tap cannot resurrect a stopped or completed turn.
            stage = run.error_details.get("fcc_new_turn_quota")
            if stage != "offered":
                if stage == "scheduled" or run.error_details.get("fcc_quota_start_claimed") is True:
                    return run
                raise CodeConflictError("Esta execução não aguarda autorização para começar.")
            if not self._new_turn_quota:
                raise CodeUnavailableError("A verificação de cota não está disponível.")
            scheduled = run.model_copy(update={
                "error": _QUOTA_WAIT_LABEL,
                "error_details": {**run.error_details, "fcc_new_turn_quota": "scheduled"},
            })
            await self._commit_progress(owner, SessionProgress(owner.state.session, run=scheduled))
            self._publish(owner, "run.updated")
            owner.quota_task = self._job(self._wait_for_new_turn(owner, run.id))
            return scheduled

    async def _wait_for_new_turn(self, owner: _SessionRuntime, run_id: str) -> None:
        """Only an explicit durable opt-in reaches this worker; never infer availability from time."""
        try:
            if self._restart_ready is not None:
                await self._restart_ready.wait()
            # A first-packet Instant rejection returns immediately; let its watchdog and
            # renderer cleanup finish before reusing the same operation id.
            if owner.instant_run_id == run_id and owner.job is not None:
                await asyncio.shield(owner.job)
            while self._accepting:
                blocked, reset = await self._probe_new_turn_quota()
                if blocked is None and self._quota_resume_delay is not None:
                    # The read-only preflight intentionally doesn't refresh expired OAuth tokens.
                    # Once enrolled, the existing wait path can refresh them and verify availability.
                    # Its numeric answer is only a poll delay, NEVER a reset timestamp.
                    try:
                        if await self._quota_resume_delay() is None:
                            blocked = False
                    except Exception as exc:
                        logger.warning("Enrolled quota verification failed: {}", type(exc).__name__)
                async with self._locked(owner):
                    run = owner.state.active_run(run_id)
                    if (run is None or run.stop_requested or not self._accepting or owner.storage_failed
                            or run.error_details.get("fcc_new_turn_quota") != "scheduled"):
                        return
                    details = run.error_details
                    if blocked is not False:
                        if blocked is True and reset != details.get("fcc_quota_reset_at_ms"):
                            await self._commit_progress(owner, SessionProgress(owner.state.session,
                                run=run.model_copy(update={"error_details": {**details, "fcc_quota_reset_at_ms": reset}})))
                            self._publish(owner, "run.updated")
                    elif run.native_turn_id is not None:
                        # The provider explicitly rejected the first native request; that envelope
                        # is already in native history. Continue it, never resend its user input.
                        minutes = details.get("fcc_persistent_minutes")
                        try:
                            selection = await self._prepare_turn(owner.state.session.model_copy(update={
                                "model": run.model, "mode": run.mode, "reasoning_effort": run.reasoning_effort,
                            }), minutes if type(minutes) is int else None)
                        except Exception as exc:
                            await self._finish_locked(owner, "failed", _error_message(exc))
                            return
                        if not self._accepting:
                            return
                        await self._resume_quota_continuation_locked(owner, run, selection,
                            minutes if type(minutes) is int else None)
                        return
                    else:
                        try:
                            minutes = details.get("fcc_persistent_minutes")
                            owner.persistent_minutes = minutes if type(minutes) is int else None
                            selection = await self._prepare_turn(owner.state.session.model_copy(update={
                                "model": run.model, "reasoning_effort": run.reasoning_effort, "mode": run.mode,
                            }), owner.persistent_minutes)
                            ids = details.get("fcc_quota_attachments", [])
                            if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
                                raise CodeValidationError("Anexos inválidos.")
                            paths = await self._attachments.resolve(run.session_id, ids)
                        except Exception as exc:
                            await self._finish_locked(owner, "failed", _error_message(exc))
                            return
                        if not self._accepting:
                            return
                        # Durable claim BEFORE scheduling: an ambiguous process crash will be
                        # interrupted by normal recovery, never resend original input blindly.
                        claimed = run.model_copy(update={"error": None, "error_details": {"fcc_quota_start_claimed": True}})
                        await self._commit_progress(owner, SessionProgress(owner.state.session, run=claimed))
                        self._publish(owner, "run.updated")
                        owner.job = self._job(self._work(owner, run.id, selection, paths))
                        return
                delay = _NEW_TURN_QUOTA_POLL_SECONDS
                if reset is not None:
                    delay = min(delay, max(0.1, (reset - now_ms()) / 1000))
                await asyncio.sleep(delay)
        finally:
            if owner.quota_task is asyncio.current_task():
                owner.quota_task = None

    async def _wait_for_quota(self, owner: _SessionRuntime, run_id: str) -> None:
        """An owned, cancellable wait; never resubmit the original user prompt."""
        assert self._quota_resume_delay is not None
        # Let the native failure event finish dispatching before resuming.
        await asyncio.sleep(_QUOTA_RESUME_INITIAL_DELAY)
        try:
            while self._accepting:
                async with self._locked(owner):
                    run = owner.state.active_run(run_id)
                    if run is None or run.stop_requested or owner.storage_failed:
                        return
                    if run.error_details.get("fcc_waiting_quota") is not True:
                        return
                    selected = owner.state.session
                    self._publish_activity(owner, run_id=run_id, phase="quota_wait",
                                           label=_QUOTA_WAIT_LABEL, source="fcc_quota")
                try:
                    delay = await self._quota_resume_delay()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Quota availability check failed: {}", type(exc).__name__)
                    delay = 60.0
                if delay is not None:
                    await asyncio.sleep(max(1.0, delay))
                    continue
                # Prepare the same model and effort, and let the existing
                # Codex empty-input continuation consume saved native history.
                try:
                    minutes = run.error_details.get("fcc_persistent_minutes")
                    selection = await self._prepare_turn(
                        selected.model_copy(update={
                            "model": run.model, "reasoning_effort": run.reasoning_effort, "mode": run.mode,
                        }),
                        minutes if isinstance(minutes, int) else None,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await asyncio.sleep(60)
                    continue
                async with self._locked(owner):
                    current = owner.state.active_run(run_id)
                    if (
                        current is None or current.stop_requested or owner.storage_failed
                        or not self._accepting or current.error_details.get("fcc_waiting_quota") is not True
                    ):
                        return
                    await self._resume_quota_continuation_locked(owner, current, selection,
                        minutes if isinstance(minutes, int) else None)
                    return
        finally:
            if owner.quota_task is asyncio.current_task():
                owner.quota_task = None

    async def _resume_quota_continuation_locked(
        self, owner: _SessionRuntime, run: CodeRun, selection: HarnessSelection, minutes: int | None,
    ) -> None:
        # No intermediate idle event: queued user messages cannot
        # race the automatic continuation under this session lock.
        progress = owner.state.prepare_finish("interrupted", "Cota renovada; execução retomada.")
        assert progress is not None and progress.run is not None
        await self._commit_progress(owner, progress)
        owner.state.acknowledge_flush()
        previous = owner.state.runs[run.id]
        try:
            session, continuation, _ = owner.state.prepare_admission(
                str(uuid.uuid4()), "", selection.model, selection.reasoning_effort, selection.mode
            )
            session, continuation = await self._store.admit_run(
                session, continuation, None, owner.state.session.revision
            )
        except Exception:
            self._publish(owner, "run.updated")
            owner.finished.set()
            raise
        owner.persistent_minutes = minutes if isinstance(minutes, int) else None
        owner.state.accept_admission(session, continuation, None)
        owner.finished.set()
        owner.finished = asyncio.Event()
        owner.quota_task = None
        self._publish(owner, "run.updated", runs=[
            previous.model_dump(mode="json"), continuation.model_dump(mode="json")
        ])
        owner.job = self._job(self._work(owner, continuation.id, selection))

    async def _finish_locked(
        self,
        owner: _SessionRuntime,
        status: RunStatus,
        message: str | None = None,
        error_details: JsonObject | None = None,
        *,
        confirmed_restart: bool = False,
    ) -> None:
        owner.work_visuals.clear()
        owner.restart_candidate = None
        if owner.subagent_quota_task is not None:
            owner.subagent_quota_task.cancel()
            owner.subagent_quota_task = None
        owner.waiting_subagents.clear()
        # Reserve this field for a server-initiated, *acknowledged* stop, not
        # harness error metadata, crash reconciliation, or a user stop.
        details = {k: v for k, v in (error_details or {}).items()
                   if k not in {"fcc_restart_ticket", "fcc_waiting_quota", "fcc_waiting_subagents",
                                "fcc_new_turn_quota", "fcc_quota_reset_at_ms",
                                "fcc_quota_start_claimed", "fcc_quota_attachments"}}
        progress = owner.state.prepare_finish(status, message, details)
        if progress is None:
            return
        if confirmed_restart and progress.run is not None:
            minutes = owner.persistent_minutes
            if minutes is not None:
                # Do not start a new full-length custom budget after a restart.
                elapsed = max(0, now_ms() - progress.run.created_at)
                minutes = (minutes * 60_000 - elapsed) // 60_000
            if minutes is None or minutes >= 1:
                details["fcc_restart_ticket"] = {"revision": progress.session.revision, "minutes": minutes}
                progress = replace(progress, run=progress.run.model_copy(update={"error_details": details}))
        await self._commit_progress(owner, progress)
        owner.state.acknowledge_flush()
        if status=="completed" and progress.run is not None:
            try:
                transcript=await self._store.run_items(owner.state.session.id,progress.run.id)
                if any("KODA_GRAPHICS_V1:" in (it.text+it.detail) for it in transcript):
                    await asyncio.to_thread(chart_feedback.finalize_missing,"fcc:"+owner.state.session.id,progress.run.id,transcript)
            except Exception as exc:
                logger.warning("Could not finalize graphics receipts: {}",type(exc).__name__)
        self._publish(
            owner,
            "run.updated",
            items=[item.model_dump(mode="json") for item in progress.items],
            prompts=[prompt.model_dump(mode="json") for prompt in progress.prompts],
        )
        owner.finished.set()

    async def _expire_prompts_locked(self, owner: _SessionRuntime) -> None:
        prompts = owner.state.expire_prompts()
        if not prompts:
            return
        await self._commit_progress(
            owner, SessionProgress(owner.state.session, prompts=prompts)
        )
        for prompt in prompts:
            self._publish_prompt(owner, prompt)

    async def _checkpoint_work_clocks(self) -> None:
        while self._accepting:
            await asyncio.sleep(_WORK_CLOCK_CHECKPOINT_SECONDS)
            for owner in tuple(self._owners.values()):
                async with self._locked(owner):
                    if (owner.state.busy and owner.state.run is not None
                            and owner.state.run.active_work_started_at is not None
                            and self._accepting and not owner.storage_failed):
                        try:
                            await self._commit_progress(
                                owner, SessionProgress(owner.state.session), checkpoint_clock=True,
                            )
                        except Exception as exc:
                            # _commit_progress owns storage failure reporting.
                            logger.warning("Work clock checkpoint failed: {}", type(exc).__name__)

    def _with_work_clock(
        self, owner: _SessionRuntime, progress: SessionProgress,
        *, at: int | None, checkpoint: bool,
    ) -> SessionProgress:
        current = owner.state.run
        target = progress.run if progress.run is not None else current
        if (current is None or target is None or target.id != current.id
                or current.active_work_ms is None or not owner.state.busy):
            return progress

        if target.error_details.get("fcc_new_turn_quota") in {"offered", "scheduled"}:
            # Provider rejected initial inference. Setup time is not model work.
            return replace(progress, run=target.model_copy(update={
                "active_work_ms": 0, "active_work_started_at": None,
            }))
        executing = (
            target.status in {"preparing", "running"} and not target.stop_requested
            and not target.error_details.get("fcc_waiting_quota")
            and not any(run_id == target.id for run_id, _ in owner.rate_limit_waits)
            and (target.submission_started or owner.instant_run_id == target.id)
        )
        if executing:
            # Include responses/expirations being committed in the same transaction.
            updates = {prompt.id: prompt for prompt in progress.prompts}
            executing = not any(prompt.status in {"pending", "answering"}
                                for prompt in (owner.state.prompts | updates).values())

        banked, started_at = current.active_work_ms, current.active_work_started_at
        at = target.finished_at if target.finished_at is not None else (at if at is not None else now_ms())
        if started_at is not None and (not executing or checkpoint):
            banked += max(0, at - started_at)
            started_at = max(at, started_at) if executing else None
        elif started_at is None and executing:
            started_at = at

        if (target.active_work_ms, target.active_work_started_at) == (banked, started_at):
            return progress
        return replace(progress, run=target.model_copy(update={
            "active_work_ms": banked, "active_work_started_at": started_at,
        }))

    async def _commit_progress(
        self, owner: _SessionRuntime, progress: SessionProgress, *,
        clock_at: int | None = None, checkpoint_clock: bool = False,
    ) -> None:
        if owner.storage_failed:
            raise CodeUnavailableError(
                "Code storage failed. Restart FCC to restore saved history."
            )
        progress = self._with_work_clock(owner, progress, at=clock_at, checkpoint=checkpoint_clock)
        try:
            await self._store.save_progress(
                progress.session,
                owner.state.session.revision,
                run=progress.run,
                items=progress.items,
                prompts=progress.prompts,
            )
        except CodeConflictError, CodeNotFoundError:
            raise
        except Exception as exc:
            self._mark_storage_failed(owner, "save_progress", exc)
            if owner.failure_task is None:
                owner.failure_task = self._job(self._halt_storage(owner))
            raise
        owner.state.apply_progress(progress)

    async def _halt_storage(self, owner: _SessionRuntime) -> None:
        await self._close_connection(owner)
        self._notify_storage_failure(owner)

    def _detach_connection_locked(
        self, owner: _SessionRuntime
    ) -> HarnessConnection | None:
        connection = owner.connection
        owner.connection = None
        owner.connection_cwd = None
        owner.generation = None
        owner.loaded_thread_id = None
        if owner.state.clear_review_liveness() and not owner.deleted:
            self._publish(owner, "session.updated")
        return connection

    async def _close_connection(self, owner: _SessionRuntime) -> None:
        async with self._locked(owner):
            connection = self._detach_connection_locked(owner)
        if connection is not None:
            await connection.close()
        async with self._locked(owner):
            if not owner.deleted and not owner.storage_failed:
                try:
                    if (
                        connection
                        and connection.thread_id
                        and owner.state.session.native_thread_id is None
                    ):
                        await self._commit_progress(
                            owner, owner.state.attach_thread(connection.thread_id)
                        )
                    await self._expire_prompts_locked(owner)
                except Exception as exc:
                    self._mark_storage_failed(owner, "close_connection", exc)
                    self._notify_storage_failure(owner)

    async def _fail(
        self,
        owner: _SessionRuntime,
        run_id: str,
        message: str,
        *,
        interrupted: bool = False,
    ) -> None:
        async with self._locked(owner):
            if (
                owner.state.run is None
                or owner.state.run.id != run_id
                or not owner.state.busy
            ):
                return
        try:
            await self._close_connection(owner)
            async with self._locked(owner):
                if (
                    owner.state.run
                    and owner.state.run.id == run_id
                    and not owner.storage_failed
                ):
                    status = (
                        "interrupted"
                        if interrupted or owner.state.run.stop_requested
                        else "failed"
                    )
                    await self._finish_locked(owner, status, message)
        except Exception as exc:
            self._mark_storage_failed(owner, "fail_run", exc)
            self._notify_storage_failure(owner)

    def _mark_storage_failed(
        self, owner: _SessionRuntime, operation: str, error: Exception
    ) -> None:
        if owner.storage_failed:
            return
        owner.storage_failed = True
        logger.bind(
            event="code.storage_failed",
            operation=operation,
            session_id=owner.state.session.id,
            run_id=owner.state.run.id if owner.state.run is not None else None,
        ).opt(exception=error).error("Code session stopped after a storage failure")

    def _notify_storage_failure(self, owner: _SessionRuntime) -> None:
        owner.finished.set()
        self._publish(
            owner,
            "session.notice",
            message="Code storage failed. This session was stopped; restart FCC to restore saved history.",
        )

    async def _delete_native(
        self, owner: _SessionRuntime, *, reconcile: bool = False
    ) -> None:
        thread_id = owner.state.session.native_thread_id
        native_complete = False
        try:
            if thread_id is not None and not cli_history.linked(owner.state.session):
                connection = owner.connection
                if connection is None:
                    connection = await self._factory(owner.state.session.harness).open_history(
                        owner.state.session.cwd, lambda event: self._event(owner, event)
                    )
                    owner.connection, owner.generation = (
                        connection,
                        connection.generation,
                    )
                try:
                    if reconcile:
                        await connection.read_thread(thread_id)
                        raise CodeConflictError(
                            "The native conversation still exists. You can retry deletion."
                        )
                    await connection.delete_thread(thread_id)
                except NativeHistoryMissing:
                    pass
            native_complete = True
            await self._close_connection(owner)
            async with self._locked(owner):
                await self._store.delete(owner.state.session.id)
                try:
                    await self._attachments.delete_session(owner.state.session.id)
                except Exception:
                    logger.bind(session_id=owner.state.session.id).exception(
                        "Session was deleted but attachment cleanup failed; retry deletion to clean up."
                    )
                owner.deleted = True
                owner.state.discard_deleted_history()
                self._publish(owner, "session.deleted")
                if self._owners.get(owner.state.session.id) is owner:
                    del self._owners[owner.state.session.id]
        except Exception as exc:
            await self._close_connection(owner)
            status = (
                "ready" if isinstance(exc, CodeConflictError) else "delete_uncertain"
            )
            async with self._locked(owner):
                progress = owner.state.deletion_failed(status, _error_message(exc))
                try:
                    await self._commit_progress(owner, progress)
                except Exception as save_error:
                    self._mark_storage_failed(
                        owner, "save_deletion_failure", save_error
                    )
                    self._notify_storage_failure(owner)
                    return
                self._publish(owner, "session.updated")
            if status == "delete_uncertain" and not reconcile and not native_complete:
                await self._delete_native(owner, reconcile=True)
        finally:
            owner.finished.set()

    def _check_owner(self, owner: _SessionRuntime) -> None:
        if owner.deleted:
            raise CodeNotFoundError("Code session was deleted.")
        if owner.storage_failed:
            raise CodeUnavailableError(
                "Code storage failed. Restart FCC to restore saved history."
            )

    def _editable(self, owner: _SessionRuntime, revision: int) -> None:
        self._require_available()
        self._check_owner(owner)
        owner.state.check_editable(revision)

    def _summary(self, owner: _SessionRuntime) -> JsonObject:
        summary: JsonObject = {
            "session_id": owner.state.session.id,
            "session": owner.state.session.model_dump(mode="json"),
            "run": owner.state.run.model_dump(mode="json") if owner.state.run else None,
            "active_review_ids": list(owner.state.active_review_ids(owner.generation)),
            "version": self._version,
            "epoch": self.epoch,
        }
        last_user_ts = _owner_last_user_message_at(owner)
        if last_user_ts is not None:
            summary["last_user_message_at"] = last_user_ts
        return summary

    def _publish(self, owner: _SessionRuntime, event: str, **data: JsonValue) -> None:
        self._version += 1
        payload = self._summary(owner)
        for key, value in data.items():
            payload[key] = value
        self._events.publish(event, payload)

    async def _on_rate_limit_wait(
        self, session_id: str, run_id: str, request_id: str, remaining: float | None,
    ) -> None:
        owner = self._owners.get(session_id)
        if owner is None:
            return
        at = now_ms()
        async with self._locked(owner):
            key = (run_id, request_id)
            tracked = key in owner.rate_limit_waits
            if remaining is None:
                owner.rate_limit_waits.discard(key)
            if owner.state.active_run(run_id) is None or owner.storage_failed:
                return
            if remaining is None:
                if not tracked or any(rid == run_id for rid, _ in owner.rate_limit_waits):
                    return
                label = "Cota renovada; retomando…"
            else:
                owner.rate_limit_waits.add(key)
                if remaining <= 0:
                    label = "Buscando uma conta com cota…"
                else:
                    minutes = max(1, round(remaining / 60))
                    label = f"Aguardando a cota de uma conta renovar (~{minutes} min)…"
            if tracked != (remaining is not None):
                previous = owner.state.run
                await self._commit_progress(owner, SessionProgress(owner.state.session), clock_at=at)
                if previous != owner.state.run:
                    self._publish(owner, "run.updated")
            self._publish_activity(
                owner, run_id=run_id, phase="rate_limit_wait", label=label, source="sdk"
            )

    def _publish_activity(self, owner: _SessionRuntime, **data: JsonValue) -> None:
        # Ephemeral progress must not increment the transcript version or
        # trigger unrelated history reloads and optimistic-commit conflicts.
        payload = self._summary(owner)
        payload.update(data)
        self._events.publish_transient("activity.updated", payload)

    def _publish_prompt(self, owner: _SessionRuntime, prompt: CodePrompt) -> None:
        item = owner.state.items[prompt.id]
        self._publish(
            owner,
            "prompt.updated",
            prompt=prompt.model_dump(mode="json"),
            item=item.model_dump(mode="json"),
            runs=[owner.state.runs[item.run_id].model_dump(mode="json")],
        )


def _owner_last_user_message_at(owner: _SessionRuntime) -> int | None:
    latest = 0
    runs = owner.state.runs
    for item in owner.state.items.values():
        if item.kind != "user":
            continue
        raw_sent = item.raw.get("sent_at")
        if isinstance(raw_sent, int) and raw_sent > latest:
            latest = raw_sent
            continue
        run = runs.get(item.run_id)
        if run is not None and run.created_at > latest:
            latest = run.created_at
    for run in runs.values():
        if run.created_at > latest:
            latest = run.created_at
    return latest if latest > 0 else None


def _validate_id(value: str) -> None:
    try:
        parsed = uuid.UUID(value)
        if str(parsed) != value or parsed.version != 4:
            raise ValueError
    except ValueError, AttributeError:
        raise CodeValidationError("Invalid session or command ID.") from None


async def _instant_lines_with_visual_feedback(lines, signal, collect):
    """Race the next SSE line against a trusted renderer notification."""
    if signal is None:
        async for line in lines:
            yield line, []
        return
    source = aiter(lines)
    next_line = notice = None
    try:
        while True:
            if next_line is None:
                next_line = asyncio.ensure_future(anext(source))
            if notice is None:
                notice = asyncio.create_task(signal.wait())
            done, _ = await asyncio.wait((next_line, notice), return_when=asyncio.FIRST_COMPLETED)
            if notice in done:
                notice = None
                signal.clear()
                errors = await collect()
                if errors:
                    yield None, errors
                    return
            if next_line in done:
                try:
                    line = next_line.result()
                except StopAsyncIteration:
                    return
                next_line = None
                yield line, []
    finally:
        outstanding = [task for task in (next_line,notice) if task is not None]
        for task in outstanding:
            task.cancel()
        if outstanding:
            await asyncio.gather(*outstanding,return_exceptions=True)


def _instant_disabled_rejection_effort(err_body: str) -> str | None:
    """Return the lowest supported reasoning effort when upstream rejects disabled/'none'."""
    lower = err_body.lower()
    rejected_none = (
        ("unsupported_value" in lower or "not supported" in lower or "invalid" in lower)
        and ("'none'" in lower or '"none"' in lower or "reasoning" in lower or "thinking" in lower)
    )
    mandatory_reasoning = any(
        marker in lower
        for marker in (
            "cannot be disabled",
            "can't be disabled",
            "reasoning is required",
            "reasoning is mandatory",
            "thinking is required",
            "thinking is mandatory",
        )
    )
    if not (rejected_none or mandatory_reasoning):
        return None
    for candidate in ("minimal", "low", "medium", "high"):
        if f"'{candidate}'" in lower or f'"{candidate}"' in lower:
            return candidate
    return "low"


def _error_message(error: Exception) -> str:
    if isinstance(
        error,
        CodeUnavailableError
        | CodeValidationError
        | CodeConflictError
        | CodeNotFoundError,
    ):
        return str(error)
    return f"The Code session could not continue ({type(error).__name__})."
