"""Isolated shutdown/boot tests; no CLI process or provider request."""
import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from free_claude_code.application.code_sessions import CodeService
from free_claude_code.application.code_sessions.models import NativeTurn
from free_claude_code.runtime.code_sessions_sqlite import SQLiteCodeStore
from tests.code_sessions_support import FakeConnection, close_code_database
from tests.application.test_quota_resume import fake_harness, start_turn


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", [
    "safe", "user_stop", "completed", "failed", "approval", "in_flight_tool",
    "review", "native_completed", "native_advanced", "native_unknown",
])
async def test_restart_continuation(database_factory, tmp_path, monkeypatch, boundary):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    harness = fake_harness()
    read = FakeConnection.read_thread

    async def history(self, thread_id):
        native = await read(self, thread_id)
        turns = tuple(replace(t, status="interrupted") for t in native.turns)
        if boundary == "native_completed":
            turns = tuple(replace(t, status="completed") for t in turns)
        elif boundary == "native_advanced":
            turns += (NativeTurn("external-turn"),)
        elif boundary == "native_unknown":
            turns = ()
        return replace(native, turns=turns)

    monkeypatch.setattr(FakeConnection, "read_thread", history)
    ready = asyncio.Event()

    def service():
        return CodeService(SQLiteCodeStore(database_factory(tmp_path/"fcc.db", tmp_path/"fcc.lock")),
                           harness, restart_ready=ready)

    first = service()
    await first.start()
    session, original, conn = await start_turn(first, harness, tmp_path)
    await conn.text("turn-1", "partial", "Progresso salvo", complete=True)
    if boundary == "approval":
        await conn.prompt("test-approval")
    elif boundary == "in_flight_tool":
        await conn.text("turn-1", "cmd", "doing work", kind="tool_call", complete=False)
    elif boundary == "review":
        await conn.text("turn-1", "review", "waiting", kind="subagent_auto_review", complete=False)
    elif boundary == "user_stop":
        await first.stop(session.id, original.id)
        await asyncio.wait_for(first.wait_idle(session.id), 3)
    elif boundary in {"failed", "completed"}:
        await conn.finish("turn-1", boundary)
    if boundary == "safe":
        # Uvicorn is draining, lifespan.close() has not happened yet.
        first.begin_shutdown()
        await asyncio.wait_for(first.wait_idle(session.id), 3)
        assert conn.interrupts == ["turn-1"]
    await first.close()
    await close_code_database(first)
    harness.started.clear()

    second = service()
    try:
        await second.start()
        assert not harness.started.is_set()
        ready.set()
        if boundary == "safe":
            await asyncio.wait_for(harness.started.wait(), 4)
            items = (await second.get_detail(session.id)).items
            next_conn = harness.connections[-1]
            assert next_conn.resumed == [conn.thread_id]
            assert next_conn.inputs[-1][1:] == ("", conn.inputs[0][2])
            assert next_conn.modes == conn.modes and next_conn.efforts == conn.efforts
            assert [i.text for i in items if i.kind == "user"] == ["Implement feature"]
            assert [i.text for i in items if i.kind == "text"] == ["Progresso salvo"]
            await next_conn.finish("turn-2")
            await asyncio.wait_for(second.wait_idle(session.id), 3)
        else:
            # Dispatch and all preflight workers settle without starting a turn.
            while second._jobs:
                await asyncio.wait_for(asyncio.gather(*tuple(second._jobs)), 4)
            detail = await second.get_detail(session.id)
            assert detail.run.id == original.id
            assert not harness.started.is_set()
        assert not await second._store.claim_restart_continuations()
    finally:
        await second.close()
        await close_code_database(second)

    third = service()
    try:
        await third.start()
        assert not third._jobs
        inputs = [text for c in harness.connections for _, text, _ in c.inputs]
        assert inputs == (["Implement feature", ""] if boundary == "safe" else ["Implement feature"])
    finally:
        await third.close()
        await close_code_database(third)
