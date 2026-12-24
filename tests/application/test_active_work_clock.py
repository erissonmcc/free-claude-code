import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from free_claude_code.api.code_sessions_routes import _run_payload
from free_claude_code.application.code_sessions import CodeService
from free_claude_code.application.code_sessions import service as service_module, state as state_module
from free_claude_code.application.code_sessions.models import CodeRun, CodeSession
from free_claude_code.core import rate_limit_wait
from free_claude_code.providers.openai_codex.endpoint import CodexEndpointContext
from free_claude_code.runtime.code_sessions_sqlite import SQLiteCodeStore
from tests.application.test_quota_resume import exhaust, fake_harness, new_id, start_turn
from tests.code_sessions_support import close_code_database


@pytest.mark.asyncio
async def test_count_only_active_work_across_scoped_quota_approval_and_resume(
    database_factory, tmp_path, monkeypatch,
):
    at = 2_000_000_000_000
    fake_now = lambda: at
    monkeypatch.setattr(service_module, "now_ms", fake_now)
    monkeypatch.setattr(state_module, "now_ms", fake_now)
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(service_module, "_QUOTA_RESUME_INITIAL_DELAY", 0)
    checking, available = asyncio.Event(), asyncio.Event()

    async def check():
        checking.set()
        await available.wait()
        return None

    harness = fake_harness()
    service = CodeService(
        SQLiteCodeStore(database_factory(tmp_path / "clock.db", tmp_path / "clock.lock")),
        harness, quota_resume_delay=check,
    )
    await service.start()
    try:
        session, first, conn = await start_turn(service, harness, tmp_path)
        other_session, other, other_conn = await start_turn(service, harness, tmp_path)
        await asyncio.wait_for(harness.wait_inputs(2), 2)
        initial_timestamp = at

        async def assert_clock(run_id, banked, started_at, session_id=None):
            run = await service._store.get_run(session_id or session.id, run_id)
            assert run.active_work_ms == banked
            assert run.active_work_started_at == started_at
            payload = _run_payload(run)
            assert payload["active_work_ms"] == banked
            assert payload["active_work_started_at"] == started_at

        await assert_clock(first.id, 0, initial_timestamp)
        at += 20_000
        await conn.prompt("permission1")
        await assert_clock(first.id, 20_000, None)

        at += 2_000
        request_a = (session.id, first.id, "a")
        request_b = (session.id, first.id, "b")
        await rate_limit_wait.report(request_a, 0)
        await rate_limit_wait.report(request_b, 300)
        await conn.prompt("permission2")
        await conn.resolve("permission1")
        at += 300_000
        await rate_limit_wait.report(request_a, None)
        await conn.resolve("permission2")
        await assert_clock(first.id, 20_000, None)
        # Scope is the actual model request's FCC turn, not every active run.
        await assert_clock(other.id, 0, initial_timestamp, other_session.id)
        await other_conn.finish("turn-2")
        await rate_limit_wait.report(request_b, None)
        await assert_clock(first.id, 20_000, at)

        at += 10_000
        await exhaust(conn)
        await asyncio.wait_for(checking.wait(), 2)
        await assert_clock(first.id, 30_000, None)

        at += 6 * 60 * 60 * 1000
        available.set()
        await asyncio.wait_for(harness.wait_inputs(3), 2)
        second = await service._store.latest_run(session.id)
        assert second.id != first.id
        assert conn.inputs[-1][1] == ""
        await assert_clock(first.id, 30_000, None)
        await assert_clock(second.id, 0, at)

        at += 25_000
        await conn.finish("turn-3")
        await asyncio.wait_for(service.wait_idle(session.id), 2)
        await assert_clock(second.id, 25_000, None)
    finally:
        available.set()
        await service.close()
        await close_code_database(service)


@pytest.mark.asyncio
async def test_rotation_scope_freezes_through_initial_lookup_poll_and_final_rotation(monkeypatch):
    found = SimpleNamespace(key="other")
    calls = []

    async def observe(session_id, run_id, request_id, remaining):
        calls.append((session_id, run_id, request_id, remaining))

    async def rotate(*args, **kwargs):
        calls.append(("rotate", args[0]))
        return None if args[0] else found

    async def check():
        calls.append(("check",))
        return 0.0

    async def delay(_):
        calls.append(("sleep",))

    monkeypatch.setattr("free_claude_code.providers.openai_codex.endpoint.asyncio.sleep", delay)
    remove = rate_limit_wait.add_listener(observe)
    try:
        endpoint = CodexEndpointContext(
            SimpleNamespace(rotate_on_rate_limit=rotate, seconds_until_account_available=check),
            base_url="http://127.0.0.1", headers={}, wait_scope=("session", "run", "request"),
        )
        endpoint._access = SimpleNamespace(key="current")
        assert await endpoint.rotate_on_rate_limit()
    finally:
        remove()
    assert calls == [
        ("session", "run", "request", 0), ("rotate", "current"),
        ("check",), ("session", "run", "request", 1.0), ("sleep",),
        ("session", "run", "request", 0), ("rotate", ""),
        ("session", "run", "request", None),
    ]


@pytest.mark.asyncio
async def test_crash_recovery_does_not_bill_unconfirmed_time_and_legacy_is_unknown(
    database_factory, tmp_path,
):
    database, lock = tmp_path / "clock.db", tmp_path / "clock.lock"
    store = SQLiteCodeStore(database_factory(database, lock))
    await store.start()
    try:
        active = await store.create(CodeSession(id=new_id(), cwd=str(tmp_path), model="provider/model"))
        legacy = await store.create(CodeSession(id=new_id(), cwd=str(tmp_path), model="provider/model"))
        started = 1_700_000_000_000
        _, known = await store.admit_run(active, CodeRun(
            id=new_id(), session_id=active.id, text="", model=active.model,
            active_work_ms=42_000, active_work_started_at=started,
        ), None, active.revision)
        _, unknown = await store.admit_run(legacy, CodeRun(
            id=new_id(), session_id=legacy.id, text="", model=legacy.model,
        ), None, legacy.revision)
    finally:
        await store.close()
        await store.database.close()

    reopened = SQLiteCodeStore(database_factory(database, lock))
    await reopened.start()
    try:
        recovered = await reopened.get_run(active.id, known.id)
        assert recovered.status == "interrupted"
        assert recovered.active_work_ms == 42_000
        assert recovered.active_work_started_at is None
        previous = await reopened.get_run(legacy.id, unknown.id)
        assert previous.active_work_ms is None
        assert previous.active_work_started_at is None
    finally:
        await reopened.close()
        await reopened.database.close()



@pytest.mark.asyncio
async def test_manual_stop_freezes_before_ack_then_continue_waits_for_real_submission(
    database_factory, tmp_path, monkeypatch,
):
    from tests.code_sessions_support import FakeConnection

    at = 2_000_000_000_000
    monkeypatch.setattr(service_module, "now_ms", lambda: at)
    monkeypatch.setattr(state_module, "now_ms", lambda: at)
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    harness = fake_harness()
    service = CodeService(
        SQLiteCodeStore(database_factory(tmp_path / "stop.db", tmp_path / "stop.lock")), harness,
    )
    await service.start()
    setup_ready, setup_allowed = asyncio.Event(), asyncio.Event()
    real_bind = FakeConnection.resume_thread

    async def wait_for_setup(self, thread_id):
        setup_ready.set()
        await setup_allowed.wait()
        return await real_bind(self, thread_id)

    try:
        session, original, conn = await start_turn(service, harness, tmp_path)
        harness.interrupt_gate.clear()
        at += 30_000
        stopping = await service.stop(session.id, original.id)
        assert stopping.status == "stopping"
        assert stopping.active_work_ms == 30_000
        assert stopping.active_work_started_at is None

        at += 360_000
        harness.interrupt_gate.set()
        await asyncio.wait_for(service.wait_idle(session.id), 2)
        stopped = await service.get_detail(session.id)
        assert stopped.run.active_work_ms == 30_000
        assert stopped.run.active_work_started_at is None
        assert len(conn.inputs) == 1

        # Force the harmless native setup phase to take time before submission.
        owner = await service._owner(session.id)
        owner.loaded_thread_id = None
        monkeypatch.setattr(FakeConnection, "resume_thread", wait_for_setup)
        at += 3_600_000
        continued = await service.send(
            session.id, new_id(), stopped.session.revision, "",
            expected_epoch=service.epoch, continue_of=original.id,
        )
        await asyncio.wait_for(setup_ready.wait(), 2)
        pending = await service._store.get_run(session.id, continued.id)
        assert pending.active_work_ms == 0
        assert pending.active_work_started_at is None
        at += 5_000
        setup_allowed.set()
        await asyncio.wait_for(harness.wait_inputs(2), 2)
        current = await service._store.get_run(session.id, continued.id)
        assert current.active_work_started_at == at
        at += 50_000
        await conn.finish("turn-2")
        done = await service.get_detail(session.id)
        assert done.run.active_work_ms == 50_000
        assert done.run.active_work_started_at is None
    finally:
        harness.interrupt_gate.set()
        setup_allowed.set()
        await service.close()
        await close_code_database(service)

