import asyncio
import uuid
from unittest.mock import AsyncMock

import pytest

from free_claude_code.application.code_sessions import CodeService, CodeConflictError
from free_claude_code.application.code_sessions import service as service_module
from free_claude_code.application.code_sessions.models import HarnessEvent
from free_claude_code.runtime.code_sessions_sqlite import SQLiteCodeStore
from tests.code_sessions_support import FakeHarness, close_code_database


def new_id():
    return str(uuid.uuid4())


def fake_harness():
    harness = FakeHarness()
    harness.model = "openai/test"
    harness.configurations = {harness.model: "capabilities-1"}
    harness.context_windows = {harness.model: None}
    return harness


async def exhaust(connection, turn_id="turn-1"):
    await connection.sink(HarnessEvent(
        connection.generation, connection.thread_id, "turn_completed", turn_id=turn_id,
        status="failed",
        message="exceeded retry limit, last status: 429 Too Many Requests",
        error_details={"codexErrorInfo": {"responseTooManyFailedAttempts": {"httpStatusCode": 429}}},
    ))


async def start_turn(service, harness, folder):
    session = await service.create_session(new_id(), str(folder))
    run = await service.send(
        session.id, new_id(), session.revision, "Implement feature",
        expected_epoch=service.epoch,
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    return session, run, harness.connections[-1]


@pytest.mark.asyncio
async def test_quota_resume_preserves_history_and_blocks_steering(database_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(service_module, "_QUOTA_RESUME_INITIAL_DELAY", 0)
    ready = asyncio.Event()
    checking = asyncio.Event()

    async def check():
        checking.set()
        await ready.wait()
        return None

    harness = fake_harness()
    service = CodeService(SQLiteCodeStore(database_factory(tmp_path/"code.db", tmp_path/"code.lock")),
                          harness, quota_resume_delay=check)
    await service.start()
    try:
        session, original, conn = await start_turn(service, harness, tmp_path)
        await conn.text("turn-1", "progress", "Saved progress", complete=True)
        await exhaust(conn)
        await asyncio.wait_for(checking.wait(), 3)
        detail = await service.get_detail(session.id)
        assert detail.run.id == original.id
        assert detail.run.status == "running"
        assert detail.run.error_details["fcc_waiting_quota"] is True
        assert await service._store.waiting_quota_sessions() == (session.id,)
        assert len(conn.inputs) == 1
        with pytest.raises(CodeConflictError):
            await service.send_message(session.id, original.id, new_id(), "Do another thing",
                                       expected_epoch=service.epoch)
        with pytest.raises(CodeConflictError, match="cota"):
            await service.update_settings(session.id, detail.session.revision, {"reasoning_effort": "high"})
        ready.set()
        await asyncio.wait_for(harness.wait_inputs(2), 3)
        for _ in range(100):
            detail = await service.get_detail(session.id)
            if detail.run.native_turn_id == "turn-2":
                break
            await asyncio.sleep(0.01)
        assert detail.run.id != original.id
        assert detail.run.native_turn_id == "turn-2"
        assert conn.inputs[-1][1] == ""
        assert [i.text for i in detail.items if i.kind == "user"] == ["Implement feature"]
        assert any(i.text == "Saved progress" for i in detail.items)
        assert await service._store.waiting_quota_sessions() == ()
        await conn.finish("turn-2")
        await asyncio.wait_for(service.wait_idle(session.id), 3)
        assert (await service.get_detail(session.id)).run.status == "completed"
    finally:
        ready.set()
        await service.close()
        await close_code_database(service)


@pytest.mark.asyncio
async def test_stop_cancels_quota_wait(database_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(service_module, "_QUOTA_RESUME_INITIAL_DELAY", 0)
    checking = asyncio.Event()
    ready = asyncio.Event()
    async def check():
        checking.set()
        await ready.wait()
        return None

    harness = fake_harness()
    service = CodeService(SQLiteCodeStore(database_factory(tmp_path/"code.db", tmp_path/"code.lock")),
                          harness, quota_resume_delay=check)
    await service.start()
    try:
        session, original, conn = await start_turn(service, harness, tmp_path)
        await exhaust(conn)
        await asyncio.wait_for(checking.wait(), 3)
        stopped = await service.stop(session.id, original.id)
        assert stopped.stop_requested
        assert stopped.status == "interrupted"
        ready.set()
        await asyncio.sleep(0.05)
        assert len(conn.inputs) == 1
        assert not conn.interrupts
        assert await service._store.waiting_quota_sessions() == ()
    finally:
        ready.set()
        await service.close()
        await close_code_database(service)


@pytest.mark.asyncio
async def test_wait_recovers_on_fcc_restart(database_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(service_module, "_QUOTA_RESUME_INITIAL_DELAY", 0)
    async def not_ready():
        return 60.0

    harness = fake_harness()
    database, lock = tmp_path/"code.db", tmp_path/"code.lock"
    first = CodeService(SQLiteCodeStore(database_factory(database, lock)), harness,
                        quota_resume_delay=not_ready)
    await first.start()
    try:
        session, original, conn = await start_turn(first, harness, tmp_path)
        await exhaust(conn)
        assert (await first.get_detail(session.id)).run.error_details["fcc_waiting_quota"]
    finally:
        await first.close()
        await close_code_database(first)

    async def ready():
        return None
    second = CodeService(SQLiteCodeStore(database_factory(database, lock)), harness,
                         quota_resume_delay=ready)
    await second.start()
    try:
        await asyncio.wait_for(harness.wait_inputs(2), 3)
        for _ in range(100):
            detail = await second.get_detail(session.id)
            if detail.run.native_turn_id == "turn-2":
                break
            await asyncio.sleep(0.01)
        assert detail.run.native_turn_id == "turn-2"
        assert harness.connections[-1].inputs[-1][1] == ""
        assert [i.text for i in detail.items if i.kind == "user"] == ["Implement feature"]
        await harness.connections[-1].finish("turn-2")
        await asyncio.wait_for(second.wait_idle(session.id), 3)
    finally:
        await second.close()
        await close_code_database(second)


@pytest.mark.parametrize("message, expected", [
    ("exceeded retry limit, last status: 429 Too Many Requests", True),
    ("The usage limit has been reached", True),
    ("HTTP 429 insufficient_quota billing error", False),
    ("HTTP 403 permission denied", False),
    ("HTTP 500 internal server error", False),
    ("The native process ended", False),
])
def test_only_temporary_quota_failures_trigger_wait(message, expected):
    assert service_module._quota_failure(message) is expected


async def exhaust_subagent(connection, child_id="child-1", turn_id="child-turn-1"):
    await connection.sink(HarnessEvent(
        connection.generation, child_id, "turn_completed", turn_id=turn_id,
        status="failed",
        message="exceeded retry limit, last status: 429 Too Many Requests",
        error_details={"codexErrorInfo": {"responseTooManyFailedAttempts": {"httpStatusCode": 429}}},
        raw={"fcc_owned_subagent": True},
    ))


@pytest.mark.asyncio
async def test_subagent_waits_for_quota_and_resumes_same_thread(database_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(service_module, "_QUOTA_RESUME_INITIAL_DELAY", 0)
    ready = asyncio.Event()
    checking = asyncio.Event()
    resumed = []

    async def check():
        checking.set()
        await ready.wait()
        return None

    harness = fake_harness()
    service = CodeService(SQLiteCodeStore(database_factory(tmp_path/"code.db", tmp_path/"code.lock")),
                          harness, quota_resume_delay=check)
    await service.start()
    try:
        session, original, conn = await start_turn(service, harness, tmp_path)

        async def continue_subagent(thread_id, selection, defaults):
            resumed.append(thread_id)
            return "child-turn-2"

        conn.continue_subagent_turn = continue_subagent
        await exhaust_subagent(conn, "child-1")
        await asyncio.wait_for(checking.wait(), 3)

        detail = await service.get_detail(session.id)
        assert detail.run.id == original.id
        assert detail.run.status == "running"
        assert detail.run.error_details.get("fcc_waiting_quota") is not True
        assert detail.run.error_details["fcc_waiting_subagents"] == ["child-1"]
        assert resumed == []

        ready.set()
        for _ in range(100):
            detail = await service.get_detail(session.id)
            if resumed == ["child-1"] and "fcc_waiting_subagents" not in detail.run.error_details:
                break
            await asyncio.sleep(0.01)
        assert resumed == ["child-1"]
        assert "fcc_waiting_subagents" not in detail.run.error_details
        assert len(conn.inputs) == 1

        await conn.finish("turn-1")
        await asyncio.wait_for(service.wait_idle(session.id), 3)
        assert (await service.get_detail(session.id)).run.status == "completed"
    finally:
        ready.set()
        await service.close()
        await close_code_database(service)


@pytest.mark.asyncio
async def test_subagent_and_main_wait_and_recover_order_after_restart(database_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(service_module, "_QUOTA_RESUME_INITIAL_DELAY", 0)

    async def not_ready():
        return 60.0

    harness = fake_harness()
    database, lock = tmp_path/"code.db", tmp_path/"code.lock"
    first = CodeService(SQLiteCodeStore(database_factory(database, lock)), harness,
                        quota_resume_delay=not_ready)
    await first.start()
    try:
        session, original, conn = await start_turn(first, harness, tmp_path)
        await exhaust_subagent(conn, "child-1")
        await exhaust(conn)
        detail = await first.get_detail(session.id)
        assert detail.run.error_details["fcc_waiting_quota"] is True
        assert detail.run.error_details["fcc_waiting_subagents"] == ["child-1"]
    finally:
        await first.close()
        await close_code_database(first)

    order = []

    async def ready():
        return None

    orig_prepare = harness.prepare

    async def prepare_with_subagent(*args, **kwargs):
        selection = await orig_prepare(*args, **kwargs)
        orig_open = selection.open

        async def open_conn(cwd, sink, **kw):
            c = await orig_open(cwd, sink, **kw)
            orig_start = c.start_turn

            async def start_turn(text, sel, cid, defaults, **extra):
                order.append(("main", text))
                return await orig_start(text, sel, cid, defaults, **extra)

            async def continue_subagent(thread_id, sel, defaults):
                order.append(("subagent", thread_id))
                return "child-turn-2"

            c.start_turn = start_turn
            c.continue_subagent_turn = continue_subagent
            return c

        selection.open = open_conn
        return selection

    harness.prepare = prepare_with_subagent
    second = CodeService(SQLiteCodeStore(database_factory(database, lock)), harness,
                         quota_resume_delay=ready)
    await second.start()
    try:
        await asyncio.wait_for(harness.wait_inputs(2), 3)
        assert order == [("subagent", "child-1"), ("main", "")]
        for _ in range(100):
            detail = await second.get_detail(session.id)
            if detail.run.native_turn_id == "turn-2":
                break
            await asyncio.sleep(0.01)
        assert "fcc_waiting_subagents" not in detail.run.error_details
        await harness.connections[-1].finish("turn-2")
        await asyncio.wait_for(second.wait_idle(session.id), 3)
    finally:
        await second.close()
        await close_code_database(second)


@pytest.mark.asyncio
async def test_stop_cancels_subagent_quota_wait(database_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(service_module, "_QUOTA_RESUME_INITIAL_DELAY", 0)
    checking = asyncio.Event()
    ready = asyncio.Event()
    resumed = []

    async def check():
        checking.set()
        await ready.wait()
        return None

    harness = fake_harness()
    service = CodeService(SQLiteCodeStore(database_factory(tmp_path/"code.db", tmp_path/"code.lock")),
                          harness, quota_resume_delay=check)
    await service.start()
    try:
        session, original, conn = await start_turn(service, harness, tmp_path)

        async def continue_subagent(thread_id, selection, defaults):
            resumed.append(thread_id)
            return "child-turn-2"

        conn.continue_subagent_turn = continue_subagent
        await exhaust_subagent(conn, "child-1")
        await asyncio.wait_for(checking.wait(), 3)
        await service.stop(session.id, original.id)
        ready.set()
        await asyncio.sleep(0.05)
        assert resumed == []
    finally:
        ready.set()
        await service.close()
        await close_code_database(service)
