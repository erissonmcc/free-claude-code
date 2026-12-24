import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from free_claude_code.application.code_sessions import CodeConflictError, CodeService
from free_claude_code.application.code_sessions import service as service_module
from free_claude_code.application.code_sessions.models import (
    CodeItem,
    CodeRun,
    CodeSession,
    CodeUnavailableError,
    CodeValidationError,
    HarnessEvent,
    ItemUpdate,
    PromptRequest,
)
from free_claude_code.runtime.code_sessions_sqlite import SQLiteCodeStore
from free_claude_code.runtime.codex_protocol import CodexProtocol
from tests.code_sessions_support import (
    CodexPackets,
    FakeConnection,
    FakeHarness,
    close_code_database,
)


def new_id():
    return str(uuid.uuid4())


@pytest_asyncio.fixture
async def code(database_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    harness = FakeHarness()
    store = SQLiteCodeStore(
        database_factory(tmp_path / "code.db", tmp_path / "code.lock")
    )
    service = CodeService(store, harness)
    await service.start()
    try:
        yield service, harness, tmp_path
    finally:
        await service.close()
        await close_code_database(service)


async def session_for(code):
    service, _, directory = code
    return await service.create_session(new_id(), str(directory))


@pytest.mark.asyncio
async def test_history_pages_do_not_create_execution_owners(code, monkeypatch):
    service, harness, directory = code
    session = await service._store.create(
        CodeSession(id=new_id(), cwd=str(directory), model=harness.model)
    )
    run = CodeRun(id=new_id(), session_id=session.id, text="old", model=harness.model)
    user = CodeItem(
        id=run.id, run_id=run.id, session_id=session.id, sequence=1, kind="user"
    )
    session, run = await service._store.admit_run(session, run, user, session.revision)
    await service._store.save_progress(
        session,
        session.revision,
        run=run.model_copy(update={"status": "completed"}),
        items=tuple(
            CodeItem(
                id=new_id(),
                run_id=run.id,
                session_id=session.id,
                sequence=n,
                kind="text",
                text="saved" * 100,
                complete=True,
            )
            for n in range(2, 202)
        ),
    )
    monkeypatch.setattr(
        service._store, "items", AsyncMock(side_effect=AssertionError("full history"))
    )
    monkeypatch.setattr(
        service._store, "runs", AsyncMock(side_effect=AssertionError("all runs"))
    )
    page = await service.get_detail(session.id)
    assert len(page.items) == 50
    assert page.next_before is not None
    older = await service.get_detail(session.id, before=page.next_before)
    assert len(older.items) == 50
    assert older.items[-1].sequence < page.items[0].sequence
    assert not service._owners
    assert not service._gates
    assert not harness.connections


@pytest.mark.asyncio
async def test_completed_turn_releases_bodies_but_keeps_connection(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "Work", expected_epoch=service.epoch
    )
    await harness.wait_inputs(1)
    connection = harness.connections[0]
    await harness.started.wait()
    await connection.text("turn-1", "answer", "saved output", complete=True)
    await connection.finish("turn-1")
    await service.wait_idle(session.id)
    owner = service._owners[session.id]
    assert not owner.state.items
    assert not owner.state.prompts
    assert len(owner.state.runs) == 1
    assert not connection.closed
    assert any(
        item.text == "saved output"
        for item in (await service.get_detail(session.id)).items
    )


@pytest.mark.asyncio
async def test_many_turns_release_history_and_preserve_prompt_receipts(code):
    service, harness, _ = code
    session = await session_for(code)
    previous_sequence = 0
    receipts = []
    for number in range(1, 13):
        harness.started.clear()
        await service.send(
            session.id,
            new_id(),
            session.revision,
            f"Work {number}",
            expected_epoch=service.epoch,
        )
        await harness.started.wait()
        connection = harness.connections[0]
        turn = f"turn-{number}"
        for kind in ("text", "tool", "reasoning"):
            await connection.text(
                turn, kind, f"{kind} output {number}", complete=True, kind=kind
            )
        await connection.prompt(number, turn)
        prompt = next(
            prompt
            for prompt in (await service.get_detail(session.id)).prompts
            if prompt.request_id == number
        )
        response_id = new_id()
        await service.answer(session.id, prompt.id, response_id, {"decision": "accept"})
        await connection.finish(turn)
        await service.wait_idle(session.id)
        receipts.append((prompt.id, response_id))
        detail = await service.get_detail(session.id)
        assert detail.items[-1].sequence > previous_sequence
        previous_sequence = detail.items[-1].sequence
        session = detail.session
        owner = service._owners[session.id]
        assert not owner.state.items and not owner.state.prompts
        assert tuple(owner.state.runs) == (detail.run.id,)
    assert len(harness.connections) == 1 and not connection.closed
    for prompt_id, response_id in receipts:
        receipt = await service.answer(
            session.id, prompt_id, response_id, {"decision": "accept"}
        )
        assert receipt.response_id == response_id
    assert not service._owners[session.id].state.prompts
    all_items = await service._store.items(session.id, None, None)
    assert [item.sequence for item in all_items] == list(range(1, 61))


@pytest.mark.asyncio
async def test_cold_history_gate_serializes_owner_creation_without_blocking_other_sessions(
    code, monkeypatch
):
    service, harness, directory = code
    sessions = [
        await service._store.create(
            CodeSession(id=new_id(), cwd=str(directory), model=harness.model)
        )
        for _ in range(2)
    ]
    entered, release = asyncio.Event(), asyncio.Event()
    read = service._store.read_history

    async def gated_read(session_id, *args):
        if session_id == sessions[0].id:
            entered.set()
            await release.wait()
        return await read(session_id, *args)

    monkeypatch.setattr(service._store, "read_history", gated_read)
    reading = asyncio.create_task(service.get_detail(sessions[0].id))
    await entered.wait()
    changing = asyncio.create_task(
        service.update_settings(
            sessions[0].id, sessions[0].revision, {"title": "Updated"}
        )
    )
    cancelled = asyncio.create_task(service.get_detail(sessions[0].id))
    try:
        other = await asyncio.wait_for(service.get_detail(sessions[1].id), 2)
        assert other.session.id == sessions[1].id
        assert not changing.done() and not service._owners
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        release.set()
        before = await reading
        await changing
        after = await service.get_detail(sessions[0].id)
        assert before.session.title != after.session.title == "Updated"
        assert after.version > before.version
        assert set(service._gates) == {sessions[0].id}
        assert service._gates[sessions[0].id].users == 0
    finally:
        release.set()
        await asyncio.gather(reading, changing, cancelled, return_exceptions=True)


@pytest.mark.asyncio
async def test_execution_seed_resumes_sequence_without_hydrating_old_transcript(
    code, monkeypatch
):
    service, harness, directory = code
    session = await service._store.create(
        CodeSession(id=new_id(), cwd=str(directory), model=harness.model)
    )
    run = CodeRun(id=new_id(), session_id=session.id, text="old", model=harness.model)
    item = CodeItem(
        id=run.id, run_id=run.id, session_id=session.id, sequence=900, kind="user"
    )
    session, run = await service._store.admit_run(session, run, item, session.revision)
    await service._store.save_progress(
        session, session.revision, run=run.model_copy(update={"status": "completed"})
    )
    monkeypatch.setattr(
        service._store, "items", AsyncMock(side_effect=AssertionError("full history"))
    )
    monkeypatch.setattr(
        service._store, "prompts", AsyncMock(side_effect=AssertionError("all prompts"))
    )
    await service.send(
        session.id, new_id(), session.revision, "Next", expected_epoch=service.epoch
    )
    await harness.started.wait()
    detail = await service.get_detail(session.id)
    assert detail.items[-1].sequence == 901
    assert run.id not in service._owners[session.id].state.runs
    await harness.connections[0].finish("turn-1")


@pytest.mark.asyncio
async def test_catalog_wait_releases_session_lock_and_revalidates_before_admission(
    code, monkeypatch
):
    service, harness, _ = code
    session = await session_for(code)
    entered, release = asyncio.Event(), asyncio.Event()
    prepare = harness.prepare

    async def held_prepare(*args):
        entered.set()
        await release.wait()
        return await prepare(*args)

    monkeypatch.setattr(harness, "prepare", held_prepare)
    sending = asyncio.create_task(
        service.send(
            session.id, new_id(), session.revision, "Work", expected_epoch=service.epoch
        )
    )
    try:
        await entered.wait()
        detail = await asyncio.wait_for(service.get_detail(session.id), 1)
        assert detail.run is None
        updated = await asyncio.wait_for(
            service.update_settings(
                session.id, session.revision, {"title": "Renamed during initialization"}
            ),
            1,
        )
        release.set()
        with pytest.raises(CodeConflictError):
            await sending
        assert updated.title == "Renamed during initialization"
        assert not harness.connections
        assert (await service.get_detail(session.id)).run is None
    finally:
        release.set()
        await asyncio.gather(sending, return_exceptions=True)


@pytest.fixture
def flush_timer(monkeypatch):
    sleeping, release = asyncio.Event(), asyncio.Event()

    async def sleep(delay):
        assert delay == 0.25
        sleeping.set()
        await release.wait()

    monkeypatch.setattr(
        service_module, "asyncio", SimpleNamespace(**(vars(asyncio) | {"sleep": sleep}))
    )
    yield sleeping, release
    release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "finished", "status"),
    [(BrokenPipeError, False, "failed"), (ConnectionResetError, True, "completed")],
)
async def test_child_lookup_pipe_failure_delivers_queued_close(
    code, monkeypatch, failure, finished, status
):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    packets = CodexPackets(connection)
    await packets.spawn()
    await packets.review()
    if finished:
        await connection.finish("turn-1")
    native = packets.native
    monkeypatch.delattr(native, "rpc")
    native._alive = True
    native._process = Mock(
        stdin=Mock(drain=AsyncMock(side_effect=failure("Pipe closed")))
    )
    await native._packet(
        {
            "method": "guardianWarning",
            "params": {"threadId": "unregistered-child", "message": "Child warning"},
        }
    )
    native._queue.put_nowait(
        HarnessEvent(
            connection.generation,
            connection.thread_id,
            "closed",
            message="Native process ended",
        )
    )
    native._queue.put_nowait(None)
    try:
        await native._dispatch()
        detail = await service.get_detail(session.id)
        assert detail.active_review_ids == ()
        assert detail.run.status == status
        assert [item.kind for item in detail.items] == ["user", "subagent_auto_review"]
        assert not detail.items[-1].complete
    finally:
        for _, future in native._pending.values():
            future.cancel()


@pytest.mark.asyncio
async def test_pending_child_review_outside_page_keeps_its_run_and_history_cursor(code):
    service, harness, _ = code
    session = await session_for(code)
    first = await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    packets = CodexPackets(connection)
    await packets.spawn()
    await packets.review()
    review = (await service.get_detail(session.id)).items[-1]
    await connection.finish("turn-1")
    session = (await service.get_detail(session.id)).session
    await service.send(
        session.id, new_id(), session.revision, "Continue", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.wait_inputs(2), 3)
    for index in range(55):
        await connection.text("turn-2", str(index), f"Output {index}", complete=True)
    await connection.finish("turn-2")
    newest = await service.get_detail(session.id)
    assert len(newest.items) == 51
    assert newest.items[0].id == review.id and newest.items[0].run_id == first.id
    assert first.id in {run.id for run in newest.runs}
    assert newest.active_review_ids == (review.id,)
    assert newest.next_before == (2, 9)
    await packets.review(status="approved")
    resolved = await service.get_detail(session.id)
    assert resolved.active_review_ids == ()
    assert review.id not in {item.id for item in resolved.items}
    assert resolved.next_before == newest.next_before
    refreshed = await service.get_detail(
        session.id, include_item_ids=(review.id, review.id, "missing")
    )
    assert len(refreshed.items) == 51
    assert refreshed.items[0].id == review.id and refreshed.items[0].complete
    assert first.id in {run.id for run in refreshed.runs}
    assert refreshed.next_before == newest.next_before
    older = await service.get_detail(session.id, before=newest.next_before)
    saved = next(item for item in older.items if item.id == review.id)
    assert saved.complete and saved.title == "Sub-agent Auto-review: Approved"
    assert saved.sequence == review.sequence and saved.run_id == first.id
    merged = {item.id: item for item in (*older.items, *resolved.items)}
    assert sorted(item.sequence for item in merged.values()) == list(range(1, 59))


@pytest.mark.asyncio
@pytest.mark.parametrize("ownership", ["notification", "metadata"])
async def test_owned_child_reviews_and_warnings_reach_saved_parent_transcript(
    code, ownership
):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    packets = CodexPackets(connection)
    if ownership == "notification":
        await packets.spawn()
        await packets.spawn("grandchild", "child")
        await packets.spawn("unrelated", "outside")
    else:
        packets.parents.update(
            {
                "child": connection.thread_id,
                "grandchild": "child",
                "unrelated": "outside",
            }
        )
    for child in (connection.thread_id, "child", "grandchild", "unrelated"):
        await packets.review(child, status="approved", turn="turn-1")
        await packets.warning(child)
    detail = await service.get_detail(session.id)
    assert [item.kind for item in detail.items] == [
        "user",
        "auto_review",
        "notice",
        "subagent_auto_review",
        "notice",
        "subagent_auto_review",
        "notice",
    ]
    reviews = [item for item in detail.items if item.kind == "subagent_auto_review"]
    assert len({item.native_item_id for item in reviews}) == 2
    assert [item.raw["threadId"] for item in reviews] == ["child", "grandchild"]
    assert all(item.title == "Sub-agent Auto-review: Approved" for item in reviews)
    assert detail.items[-1].text == "Sub-agent: Native warning"
    assert detail.items[-1].raw == {
        "threadId": "grandchild",
        "message": "Native warning",
    }
    assert await service._store.items(session.id, None, None) == detail.items
    assert detail.run.status == "running"


@pytest.mark.asyncio
async def test_child_review_stays_with_first_entry_after_next_turn_begins(code):
    service, harness, _ = code
    session = await session_for(code)
    first = await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    packets = CodexPackets(connection)
    await packets.spawn()
    await packets.review()
    before = await service.get_detail(session.id)
    assert len(before.items) == 2
    review = before.items[-1]
    assert before.active_review_ids == (review.id,)
    await connection.finish("turn-1")
    await packets.send(
        "turn/completed",
        {"threadId": "child", "turn": {"id": "child-turn", "status": "completed"}},
    )
    assert (await service.get_detail(session.id)).active_review_ids == (review.id,)
    subscription, ready = await service.subscribe()
    events = aiter(subscription)
    try:
        assert ready["sessions"][0]["active_review_ids"] == [review.id]
        session = (await service.get_detail(session.id)).session
        harness.start_gate.clear()
        harness.started.clear()
        second = await service.send(
            session.id,
            new_id(),
            session.revision,
            "Continue",
            expected_epoch=service.epoch,
        )
        await asyncio.wait_for(harness.wait_inputs(2), 3)
        await packets.review(status="denied")
        await packets.review(status="denied")
        await packets.review()
        await packets.warning()
        await packets.review(review_id="next", status="approved", turn="turn-2")
        await packets.send(
            "turn/started", {"threadId": "child", "turn": {"id": "turn-2"}}
        )
        await packets.send(
            "turn/completed",
            {"threadId": "child", "turn": {"id": "turn-2", "status": "completed"}},
        )
        detail = await service.get_detail(session.id)
        saved = next(item for item in detail.items if item.id == review.id)
        assert (saved.run_id, saved.sequence, saved.native_turn_id) == (
            first.id,
            review.sequence,
            "child-turn",
        )
        assert saved.title == "Sub-agent Auto-review: Denied" and saved.complete
        assert detail.active_review_ids == ()
        assert detail.run.id == second.id and detail.run.native_turn_id is None
        assert all(item.run_id == second.id for item in detail.items[-3:])
        while (event := await asyncio.wait_for(anext(events), 3)).data.get(
            "item", {}
        ).get("id") != review.id:
            pass
        assert event.data["runs"][0]["id"] == first.id
        assert event.data["run"]["id"] == second.id
        harness.start_gate.set()
        await asyncio.wait_for(harness.started.wait(), 3)
        assert (await service.get_detail(session.id)).run.native_turn_id == "turn-2"
        await connection.finish("turn-2")
    finally:
        harness.start_gate.set()
        await subscription.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("closure", ["native", "service"])
async def test_pending_child_review_becomes_unavailable_when_idle_connection_ends(
    database_factory, code, closure
):
    service, harness, directory = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    packets = CodexPackets(connection)
    await packets.spawn()
    await connection.finish("turn-1")
    await packets.review()
    before = await service.get_detail(session.id)
    assert len(before.items) == 2
    review = before.items[-1]
    assert before.active_review_ids == (review.id,)
    subscription, _ = await service.subscribe()
    events = aiter(subscription)
    try:
        if closure == "native":
            await connection.close()
        else:
            await service._close_connection(await service._owner(session.id))
        event = await asyncio.wait_for(anext(events), 3)
        assert event.data["active_review_ids"] == []
        await packets.review(status="approved")
        detail = await service.get_detail(session.id)
        assert detail.items == before.items
        assert detail.active_review_ids == ()
        assert detail.run.status == "completed"
        await service.close()
        await close_code_database(service)
        restarted = CodeService(
            SQLiteCodeStore(
                database_factory(directory / "code.db", directory / "code.lock")
            ),
            harness,
        )
        await restarted.start()
        try:
            restored = await restarted.get_detail(session.id)
            assert restored.items == before.items
            assert restored.active_review_ids == ()
        finally:
            await restarted.close()
    finally:
        await subscription.aclose()


@pytest.mark.asyncio
async def test_mode_is_captured_per_turn_and_does_not_recreate_native_process(code):
    service, harness, _ = code
    session = await session_for(code)
    modes = ["full_access", "config", "ask", "auto_review"]
    for ordinal, mode in enumerate(modes, 1):
        session = await service.update_settings(
            session.id, session.revision, {"mode": mode}
        )
        run = await service.send(
            session.id,
            new_id(),
            session.revision,
            "hello",
            expected_epoch=service.epoch,
        )
        assert run.mode == mode
        await asyncio.wait_for(harness.wait_inputs(ordinal), 3)
        current = (await service.get_detail(session.id)).session
        mid_turn = await service.update_settings(
            current.id, current.revision, {"mode": "ask"}
        )
        assert mid_turn.mode == "ask"
        assert mid_turn.revision == current.revision + 1
        assert (await service.get_detail(session.id)).run.mode == mode
        await harness.connections[0].finish(f"turn-{ordinal}")
        await service.wait_idle(session.id)
        session = (await service.get_detail(session.id)).session
        assert session.mode == "ask"
    assert len(harness.connections) == 1
    assert harness.connections[0].modes == modes
    assert session.native_permission_defaults == harness.permission_defaults


@pytest.mark.asyncio
@pytest.mark.parametrize("pending_output", [False, True])
async def test_reobserved_child_review_publishes_liveness_on_new_native_connection(
    code,
    pending_output,
):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    first = harness.connections[0]
    packets = CodexPackets(first)
    await packets.spawn()
    await packets.review()
    review = (await service.get_detail(session.id)).items[-1]
    await first.finish("turn-1")
    harness.configurations[harness.model] = "replacement"
    session = (await service.get_detail(session.id)).session
    await service.send(
        session.id, new_id(), session.revision, "Continue", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.wait_inputs(2), 3)
    second = harness.connections[1]
    if not pending_output:
        await second.finish("turn-2")
    assert (await service.get_detail(session.id)).active_review_ids == ()
    packets = CodexPackets(second)
    await packets.spawn()
    subscription, _ = await service.subscribe()
    try:
        if pending_output:
            await second.text("turn-2", "reply", "In progress")
        await packets.review()
        event = await asyncio.wait_for(anext(aiter(subscription)), 3)
        while event.data["active_review_ids"] != [review.id]:
            event = await asyncio.wait_for(anext(aiter(subscription)), 3)
        assert event.data["active_review_ids"] == [review.id]
        assert event.data.get("item", {}).get("id") == review.id
        assert event.data["runs"][0]["id"] == review.run_id
        detail = await service.get_detail(session.id)
        assert next(item for item in detail.items if item.id == review.id) == review
        assert detail.run.status == ("running" if pending_output else "completed")
    finally:
        await subscription.aclose()


@pytest.mark.asyncio
async def test_forced_interrupt_clears_pending_child_review_liveness(code, monkeypatch):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    packets = CodexPackets(connection)
    await packets.spawn()
    await packets.review()
    assert (await service.get_detail(session.id)).active_review_ids

    async def unavailable(_turn_id):
        raise CodeUnavailableError("Native interrupt transport failed")

    monkeypatch.setattr(connection, "interrupt", unavailable)
    await service.stop(session.id, (await service.get_detail(session.id)).run.id)
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    detail = await service.get_detail(session.id)
    assert detail.active_review_ids == ()
    assert detail.run.status == "interrupted"
    assert not detail.items[-1].complete


@pytest.mark.asyncio
async def test_mode_change_and_send_compete_for_one_revision(code):
    service, harness, _ = code
    session = await session_for(code)
    results = await asyncio.gather(
        service.update_settings(session.id, session.revision, {"mode": "full_access"}),
        service.send(
            session.id,
            new_id(),
            session.revision,
            "hello",
            expected_epoch=service.epoch,
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(result, CodeConflictError) for result in results) == 1
    detail = await service.get_detail(session.id)
    if detail.run:
        assert detail.run.mode == "config"
        await asyncio.wait_for(harness.started.wait(), 3)
        await harness.connections[0].finish("turn-1")
    else:
        assert detail.session.mode == "full_access"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "plan", "never", {}, 1])
async def test_invalid_mode_is_rejected_without_changing_session(code, mode):
    service, _, _ = code
    session = await session_for(code)
    with pytest.raises(CodeValidationError):
        await service.update_settings(session.id, session.revision, {"mode": mode})
    assert (await service.get_detail(session.id)).session == session


@pytest.mark.asyncio
async def test_native_defaults_are_saved_before_input_and_preserved_on_resume(code):
    service, harness, _ = code
    session = await session_for(code)
    original = {"policy": "configured-original"}
    harness.permission_defaults = original
    session = await service.update_settings(
        session.id, session.revision, {"mode": "full_access"}
    )
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    saved = await service._store.get_session(session.id)
    assert saved.native_permission_defaults == original
    assert harness.connections[0].defaults == [original]
    await harness.connections[0].finish("turn-1")
    await service.wait_idle(session.id)
    harness.permission_defaults = {"policy": "current-override"}
    harness.configurations[harness.model] = "recreate-process"
    session = (await service.get_detail(session.id)).session
    session = await service.update_settings(
        session.id, session.revision, {"mode": "config"}
    )
    await service.send(
        session.id, new_id(), session.revision, "second", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.wait_inputs(2), 3)
    assert len(harness.connections) == 2
    assert harness.connections[1].defaults == [original]
    await harness.connections[1].finish("turn-2")


@pytest.mark.asyncio
async def test_failure_saving_native_defaults_never_submits_input(code, monkeypatch):
    service, harness, _ = code
    session = await session_for(code)
    save = service._store.save_progress

    async def reject_defaults(session, *args, **kwargs):
        if session.native_permission_defaults is not None:
            raise CodeUnavailableError("Unable to save permission defaults")
        await save(session, *args, **kwargs)

    monkeypatch.setattr(service._store, "save_progress", reject_defaults)
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    assert not any(connection.inputs for connection in harness.connections)
    assert not (await service._store.latest_run(session.id)).submission_started


@pytest.mark.asyncio
async def test_native_reviews_and_notices_keep_identity_order_and_survive_restart(
    database_factory, code
):
    service, harness, directory = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "hello", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    protocol = CodexProtocol(connection.generation)
    payload = {
        "threadId": connection.thread_id,
        "turnId": "turn-1",
        "targetItemId": "same-command",
        "action": {"command": "echo test"},
        "review": {"status": "inProgress"},
    }
    for review_id in ("one", "two"):
        await connection.sink(
            protocol.notification(
                "item/autoApprovalReview/started", {**payload, "reviewId": review_id}
            )
        )
    await connection.text("turn-1", "reply", "After reviews", complete=True)
    before = await service.get_detail(session.id)
    for review_id in ("two", "one"):
        await connection.sink(
            protocol.notification(
                "item/autoApprovalReview/completed",
                {
                    **payload,
                    "reviewId": review_id,
                    "review": {"status": "denied", "rationale": "Native refusal"},
                },
            )
        )
    await connection.sink(
        protocol.notification(
            "guardianWarning",
            {"threadId": connection.thread_id, "message": "Native warning"},
        )
    )
    await connection.sink(
        HarnessEvent("old-generation", connection.thread_id, "notice", message="stale")
    )
    await connection.finish("turn-1")
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    assert [item.id for item in detail.items[:4]] == [item.id for item in before.items]
    assert [item.kind for item in detail.items] == [
        "user",
        "auto_review",
        "auto_review",
        "text",
        "notice",
    ]
    assert all(item.title == "Auto-review: Denied" for item in detail.items[1:3])
    assert detail.run.status == "completed"
    assert detail.items[-1].text == "Native warning"
    await service.close()
    await close_code_database(service)
    restarted = CodeService(
        SQLiteCodeStore(
            database_factory(directory / "code.db", directory / "code.lock")
        ),
        harness,
    )
    await restarted.start()
    try:
        assert (await restarted.get_detail(session.id)).items == detail.items
    finally:
        await restarted.close()


@pytest.mark.asyncio
async def test_selected_model_and_effort_are_session_settings_captured_on_send(code):
    service, harness, _ = code
    harness.configurations["provider/other"] = "other"
    session = await session_for(code)
    for effort in (None, "high", None):
        session = await service.update_settings(
            session.id,
            session.revision,
            {"model": "provider/other", "reasoning_effort": effort},
        )
        run = await service.send(
            session.id,
            new_id(),
            session.revision,
            "hello",
            expected_epoch=service.epoch,
        )
        await harness.wait_inputs(run.ordinal)
        connection = harness.connections[0]
        live = (await service.get_detail(session.id)).session
        updated = await service.update_settings(
            live.id, live.revision, {"reasoning_effort": "low"}
        )
        assert updated.reasoning_effort == "low"
        with pytest.raises(CodeConflictError):
            await service.update_settings(
                live.id, live.revision, {"reasoning_effort": "high"}
            )
        await connection.finish(f"turn-{run.ordinal}")
        session = (await service.get_detail(session.id)).session
        assert session.reasoning_effort == "low"
    assert connection.efforts == ["medium", "high", "medium"]
    assert {value[2] for value in connection.inputs} == {"provider/other"}
    assert len(harness.connections) == 1
    harness.configurations.pop("provider/other")
    with pytest.raises(CodeValidationError, match="unavailable"):
        await service.send(
            session.id,
            new_id(),
            session.revision,
            "kept draft",
            expected_epoch=service.epoch,
        )
    assert (await service.get_detail(session.id)).session.model == "provider/other"


@pytest.mark.asyncio
async def test_catalog_effort_removal_requires_choice_but_model_change_resolves_default(
    code,
):
    service, harness, _ = code
    session = await session_for(code)
    session = await service.update_settings(
        session.id, session.revision, {"reasoning_effort": "xhigh"}
    )
    harness.efforts = ("low", "medium")
    with pytest.raises(CodeValidationError, match="effort"):
        await service.send(
            session.id,
            new_id(),
            session.revision,
            "hello",
            expected_epoch=service.epoch,
        )
    harness.configurations["provider/other"] = "other"
    session = await service.update_settings(
        session.id, session.revision, {"model": "provider/other"}
    )
    assert session.reasoning_effort is None
    assert session.model == "provider/other"


@pytest.mark.asyncio
async def test_failed_outcome_is_durable_once_after_partial_output_and_older_pagination(
    code,
):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    for kind in ("text", "reasoning", "tool"):
        await connection.text("turn-1", kind, f"partial {kind}", kind=kind)
    await connection.finish("turn-1", "failed", "Provider rejected the request")
    await connection.finish("turn-1", "failed", "duplicate")
    detail = await service.get_detail(session.id)
    assert detail.session.error is None
    assert detail.runs == (detail.run,)
    assert detail.run.error == "Provider rejected the request"
    assert [item.text for item in detail.items] == [
        "first",
        "partial text",
        "partial reasoning",
        "partial tool",
    ]
    await service.send(
        session.id,
        new_id(),
        detail.session.revision,
        "second",
        expected_epoch=service.epoch,
    )
    await harness.wait_inputs(2)
    for index in range(55):
        await connection.text("turn-2", str(index), str(index), complete=True)
    active = await service.get_detail(session.id)
    assert active.items[0].text == "first"
    assert len(active.items) == 60
    await connection.finish("turn-2")
    latest = await service.get_detail(session.id)
    assert run.id not in {value.id for value in latest.runs}
    older = await service.get_detail(session.id, before=latest.next_before)
    assert (
        next(value for value in older.runs if value.id == run.id).error
        == detail.run.error
    )


@pytest.mark.asyncio
async def test_retry_notice_does_not_finish_run_and_stale_error_is_ignored(
    database_factory, code
):
    service, harness, directory = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "hello", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.text("turn-1", "before", "Before retry", complete=True)
    await connection.sink(
        HarnessEvent(
            connection.generation,
            connection.thread_id,
            "error",
            turn_id="turn-1",
            message="retry",
            will_retry=True,
        )
    )
    detail = await service.get_detail(session.id)
    assert detail.run.status == "running"
    assert [item.kind for item in detail.items] == ["user", "text", "notice"]
    assert detail.items[-1].text == "Retrying… retry"
    assert detail.items[-1].sequence > detail.items[-2].sequence
    await connection.sink(
        HarnessEvent(
            connection.generation, connection.thread_id, "error", turn_id="turn-1"
        )
    )
    detail = await service.get_detail(session.id)
    assert detail.run.status == "running"
    assert detail.items[-1].text == "Codex reported an error."
    await connection.text("turn-1", "text", "success", complete=True)
    await connection.finish("turn-1")
    subscription, _ = await service.subscribe()
    cursor = service.cursor
    await connection.sink(
        HarnessEvent(
            connection.generation,
            connection.thread_id,
            "error",
            turn_id="turn-1",
            message="stale",
        )
    )
    assert service.cursor == cursor
    await subscription.aclose()
    assert (await service.get_detail(session.id)).run.error is None
    detail = await service.get_detail(session.id)
    await service.close()
    await close_code_database(service)
    restarted = CodeService(
        SQLiteCodeStore(
            database_factory(directory / "code.db", directory / "code.lock")
        ),
        harness,
    )
    await restarted.start()
    try:
        assert (await restarted.get_detail(session.id)).items == detail.items
    finally:
        await restarted.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_id", [True, False])
async def test_acknowledgement_loss_recovers_old_turn_before_newer_send(
    code, client_id
):
    service, harness, _ = code
    session = await session_for(code)
    harness.start_gate.clear()
    first = await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.submitted.wait()
    connection = harness.connections[0]
    harness.histories[connection.thread_id] = [
        ItemUpdate(
            "turn-1",
            "native-user",
            "user",
            text="first",
            complete=True,
            client_id=first.id if client_id else None,
        ),
        ItemUpdate("turn-1", "tail", "text", text="recovered tail", complete=True),
    ]
    await connection.close()
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    assert detail.run.status == "failed"
    await service.send(
        session.id,
        new_id(),
        detail.session.revision,
        "second",
        expected_epoch=service.epoch,
    )
    await harness.wait_inputs(2)
    recovered = await service.get_detail(session.id)
    assert [item.text for item in recovered.items] == [
        "first",
        "recovered tail",
        "second",
    ]
    assert recovered.runs[0].status == "failed"
    assert recovered.items[0].id == first.id


@pytest.mark.asyncio
async def test_prompt_membership_and_deleted_subscription_are_authoritative(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.prompt(0, turn_id=None)
    detail = await service.get_detail(session.id)
    assert detail.active_prompt_ids == (detail.prompts[0].id,)
    await connection.resolve(0)
    assert (await service.get_detail(session.id)).active_prompt_ids == ()
    await connection.finish("turn-1")
    session = (await service.get_detail(session.id)).session
    await service.delete_session(session.id, session.revision)
    await service.wait_idle(session.id)
    subscription, ready = await service.subscribe()
    assert ready["sessions"] == []
    assert session.id not in service._owners
    await subscription.aclose()


@pytest.mark.asyncio
async def test_ambiguous_native_history_fails_recovery_without_resending_input(code):
    service, harness, _ = code
    session = await session_for(code)
    harness.start_gate.clear()
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.submitted.wait()
    connection = harness.connections[0]
    harness.histories[connection.thread_id] = [
        ItemUpdate(turn_id, "item", "text", text="unmatched", complete=True)
        for turn_id in ("unknown-1", "unknown-2")
    ]
    await connection.close()
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    await service.send(
        session.id,
        new_id(),
        detail.session.revision,
        "second",
        expected_epoch=service.epoch,
    )
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    assert detail.run.status == "failed"
    assert "could not be matched" in detail.run.error
    assert [item.text for item in detail.items] == ["first", "second"]
    assert sum(len(connection.inputs) for connection in harness.connections) == 1


@pytest.mark.asyncio
async def test_settings_and_send_compete_for_the_same_revision(code):
    service, harness, _ = code
    session = await session_for(code)
    outcomes = await asyncio.gather(
        service.update_settings(
            session.id, session.revision, {"reasoning_effort": "high"}
        ),
        service.send(
            session.id,
            new_id(),
            session.revision,
            "hello",
            expected_epoch=service.epoch,
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(result, CodeConflictError) for result in outcomes) == 1
    detail = await service.get_detail(session.id)
    assert detail.session.revision == session.revision + 1
    if detail.run:
        assert detail.run.reasoning_effort == "medium"
    else:
        assert detail.session.reasoning_effort == "high"
        assert harness.connections == []


@pytest.mark.asyncio
async def test_old_service_epoch_cannot_admit_a_new_send_but_can_read_receipt(code):
    service, harness, _ = code
    session = await session_for(code)
    with pytest.raises(CodeConflictError, match="restarted"):
        await service.send(
            session.id, new_id(), session.revision, "stale", expected_epoch="previous"
        )
    assert harness.connections == []
    run = await service.send(
        session.id, new_id(), session.revision, "accepted", expected_epoch=service.epoch
    )
    repeated = await service.send(
        session.id, run.id, session.revision, "accepted", expected_epoch="previous"
    )
    assert repeated.id == run.id


@pytest.mark.asyncio
async def test_poorer_native_history_keeps_captured_source_and_reasoning(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    original = ItemUpdate(
        "turn-1",
        "reasoning",
        "reasoning",
        text="Full captured reasoning",
        complete=True,
        raw={
            "item": {
                "id": "reasoning",
                "summary": ["original"],
                "opaque": {"signature": "retained"},
            },
            "stream": {"reasoning": {"0": "full"}},
        },
    )
    await connection.sink(
        HarnessEvent(
            connection.generation,
            connection.thread_id,
            "item",
            turn_id="turn-1",
            item=original,
        )
    )
    await connection.finish("turn-1")
    harness.histories[connection.thread_id] = [
        ItemUpdate(
            "turn-1",
            "reasoning",
            "reasoning",
            text="Shorter native history",
            complete=True,
            raw={"item": {"id": "reasoning", "summary": []}, "stream": {}},
        )
    ]
    harness.configurations[harness.model] = "changed"
    detail = await service.get_detail(session.id)
    await service.send(
        session.id,
        new_id(),
        detail.session.revision,
        "next",
        expected_epoch=service.epoch,
    )
    await harness.wait_inputs(2)
    retained = next(
        item
        for item in (await service.get_detail(session.id)).items
        if item.native_item_id == "reasoning"
    )
    assert retained.text == original.text
    assert retained.raw == original.raw


@pytest.mark.asyncio
async def test_storage_start_failure_is_isolated_to_code(database_factory, tmp_path):
    class BrokenStore(SQLiteCodeStore):
        async def start(self):
            raise CodeUnavailableError("Code disk unavailable")

    service = CodeService(
        BrokenStore(database_factory(tmp_path / "code.db", tmp_path / "code.lock")),
        FakeHarness(),
    )
    try:
        await service.start()
        assert service.availability() == (False, "Code disk unavailable")
    finally:
        await service.close()
        await close_code_database(service)


@pytest.mark.asyncio
async def test_shutdown_settles_run_when_native_interrupt_never_acknowledges(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id,
        new_id(),
        session.revision,
        "stop on shutdown",
        expected_epoch=service.epoch,
    )
    await harness.started.wait()
    harness.interrupt_gate.clear()
    await asyncio.wait_for(service.close(), 8)
    assert harness.connections[0].closed


@pytest.mark.asyncio
async def test_storage_failure_retires_native_work_even_with_pending_prompt(
    code, monkeypatch, caplog
):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(
        session.id, new_id(), session.revision, "prompt", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.prompt(1)

    error = CodeUnavailableError("Code disk unavailable")

    async def fail_save(*args, **kwargs):
        raise error

    monkeypatch.setattr(service._store, "save_progress", fail_save)
    await connection.text("turn-1", "text", "unsaved", complete=True)
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    assert connection.closed
    with pytest.raises(CodeUnavailableError):
        await service.get_detail(session.id)
    await service.close()
    failures = [record for record in caplog.records if record.levelname == "ERROR"]
    assert len(failures) == 1
    assert failures[0].extra == {
        "event": "code.storage_failed",
        "operation": "save_progress",
        "session_id": session.id,
        "run_id": run.id,
    }
    assert failures[0].exc_info[1] is error
    assert "fail_save" in caplog.text


@pytest.mark.asyncio
async def test_shutdown_storage_read_failure_logs_original_cause(
    code, monkeypatch, caplog
):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(
        session.id, new_id(), session.revision, "work", expected_epoch=service.epoch
    )
    await harness.started.wait()
    error = CodeUnavailableError("Cannot read run during shutdown")
    monkeypatch.setattr(service._store, "get_run", AsyncMock(side_effect=error))

    await service.close()

    assert harness.connections[0].closed
    failures = [record for record in caplog.records if record.levelname == "ERROR"]
    assert len(failures) == 1
    assert failures[0].extra["operation"] == "stop_run"
    assert failures[0].extra["session_id"] == session.id
    assert failures[0].extra["run_id"] == run.id
    assert failures[0].exc_info[1] is error


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", [False, True])
async def test_delete_before_first_run_logs_only_terminal_storage_failure(
    code, monkeypatch, caplog, conflict
):
    service, _, _ = code
    session = await session_for(code)
    error = (
        CodeConflictError("Revision changed")
        if conflict
        else CodeUnavailableError("Cannot save deletion")
    )
    save = service._store.save_progress
    monkeypatch.setattr(service._store, "save_progress", AsyncMock(side_effect=error))

    with pytest.raises(type(error)):
        await service.delete_session(session.id, session.revision)
    if conflict:
        monkeypatch.setattr(service._store, "save_progress", save)
        assert (await service.get_detail(session.id)).session == session
    else:
        await asyncio.wait_for(service.wait_idle(session.id), 3)
    await service.close()

    failures = [record for record in caplog.records if record.levelname == "ERROR"]
    assert len(failures) == (0 if conflict else 1)
    if not conflict:
        assert failures[0].extra["session_id"] == session.id
        assert failures[0].extra["run_id"] is None
        assert failures[0].extra["operation"] == "save_progress"
        assert failures[0].exc_info[1] is error


@pytest.mark.asyncio
async def test_same_send_id_in_two_sessions_has_independent_receipts(code, monkeypatch):
    service, harness, _ = code
    first, second = await session_for(code), await session_for(code)
    original = service._store.get_run
    looked_up = 0
    barrier = asyncio.Event()

    async def simultaneous_lookup(session_id, run_id):
        nonlocal looked_up
        result = await original(session_id, run_id)
        looked_up += 1
        if looked_up == 2:
            barrier.set()
        await barrier.wait()
        return result

    monkeypatch.setattr(service._store, "get_run", simultaneous_lookup)
    operation = new_id()
    outcomes = await asyncio.gather(
        *(
            service.send(
                session.id,
                operation,
                session.revision,
                "once",
                expected_epoch=service.epoch,
            )
            for session in (first, second)
        ),
        return_exceptions=True,
    )
    assert {
        value.session_id for value in outcomes if not isinstance(value, BaseException)
    } == {first.id, second.id}
    await harness.wait_inputs(2)
    assert sum(len(connection.inputs) for connection in harness.connections) == 2


async def idle_native(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "one", expected_epoch=service.epoch
    )
    await harness.started.wait()
    await harness.connections[0].finish("turn-1")
    return (await service.get_detail(session.id)).session


@pytest.mark.asyncio
async def test_deletion_fences_commands_and_repeated_delete_has_one_native_call(code):
    service, harness, folder = code
    session = await idle_native(code)
    project = folder / "project.txt"
    project.write_text("keep")
    harness.delete_gate.clear()
    await service.delete_session(session.id, session.revision)
    await harness.deleting.wait()
    await service.delete_session(session.id, session.revision)
    with pytest.raises(CodeConflictError):
        await service.send(
            session.id, new_id(), session.revision, "late", expected_epoch=service.epoch
        )
    with pytest.raises(CodeConflictError):
        await service.update_settings(session.id, session.revision, {"title": "late"})
    harness.delete_gate.set()
    await service.wait_idle(session.id)
    assert harness.connections[0].deleted == [session.native_thread_id]
    assert project.read_text() == "keep"
    assert not (await service.list_sessions()).sessions


@pytest.mark.asyncio
async def test_lost_native_delete_ack_reconciles_without_repeating_delete(code):
    service, harness, _ = code
    session = await idle_native(code)
    harness.delete_before_error = True
    harness.delete_error = CodeUnavailableError("Delete acknowledgement lost")
    await service.delete_session(session.id, session.revision)
    await service.wait_idle(session.id)
    assert not (await service.list_sessions()).sessions
    assert sum(len(connection.deleted) for connection in harness.connections) == 1


@pytest.mark.asyncio
async def test_local_delete_commit_failure_keeps_fence_and_can_reconcile(
    code, monkeypatch
):
    service, harness, _ = code
    session = await idle_native(code)
    original = service._store.delete

    async def failing_delete(session_id):
        raise CodeUnavailableError("Delete commit failed")

    monkeypatch.setattr(service._store, "delete", failing_delete)
    await service.delete_session(session.id, session.revision)
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    detail = await service.get_detail(session.id)
    assert detail.session.status == "delete_uncertain"
    assert detail.items
    with pytest.raises(CodeConflictError):
        await service.send(
            session.id,
            new_id(),
            detail.session.revision,
            "late",
            expected_epoch=service.epoch,
        )
    monkeypatch.setattr(service._store, "delete", original)
    await service.delete_session(session.id, detail.session.revision)
    await service.wait_idle(session.id)
    assert not (await service.list_sessions()).sessions
    assert sum(len(connection.deleted) for connection in harness.connections) == 1


@pytest.mark.asyncio
async def test_late_old_native_events_cannot_claim_a_new_turn_before_ack(code):
    service, harness, _ = code
    session = await idle_native(code)
    connection = harness.connections[0]
    harness.start_gate.clear()
    harness.started.clear()
    await service.send(
        session.id, new_id(), session.revision, "next", expected_epoch=service.epoch
    )
    await harness.wait_inputs(2)
    await connection.sink(
        HarnessEvent(
            connection.generation,
            connection.thread_id,
            "turn_started",
            turn_id="turn-1",
        )
    )
    await connection.text("turn-1", "late", "obsolete", complete=True)
    await connection.finish("turn-1")
    detail = await service.get_detail(session.id)
    assert detail.run.status == "preparing"
    assert not any(item.text == "obsolete" for item in detail.items)
    harness.start_gate.set()
    await harness.started.wait()
    detail = await service.get_detail(session.id)
    assert detail.run.native_turn_id == "turn-2"


@pytest.mark.asyncio
async def test_creation_identity_received_during_cleanup_is_saved(code, monkeypatch):
    service, harness, _ = code
    session = await session_for(code)
    original_close = FakeConnection.close

    async def failed_create(connection):
        raise CodeUnavailableError("Native creation acknowledgement timed out")

    async def close_with_late_reply(connection):
        connection.thread_id = "late-native-id"
        harness.histories[connection.thread_id] = []
        await original_close(connection)

    monkeypatch.setattr(FakeConnection, "create_thread", failed_create)
    monkeypatch.setattr(FakeConnection, "close", close_with_late_reply)
    await service.send(
        session.id,
        new_id(),
        session.revision,
        "uncertain create",
        expected_epoch=service.epoch,
    )
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    assert detail.session.native_thread_id == "late-native-id"
    assert detail.run.status == "failed"
    assert not harness.connections[0].inputs


@pytest.mark.asyncio
async def test_failed_stop_persistence_closes_work_without_waiting_for_more_output(
    code, monkeypatch
):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(
        session.id,
        new_id(),
        session.revision,
        "quiet work",
        expected_epoch=service.epoch,
    )
    await harness.started.wait()

    async def failed_save(*args, **kwargs):
        raise CodeUnavailableError("Disk failed")

    monkeypatch.setattr(service._store, "save_progress", failed_save)
    with pytest.raises(CodeUnavailableError):
        await service.stop(session.id, run.id)
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    assert harness.connections[0].closed


@pytest.mark.asyncio
async def test_create_is_lazy_and_retry_does_not_duplicate(code):
    service, harness, directory = code
    session = await session_for(code)
    repeated = await service.create_session(session.id, str(directory))
    assert repeated == session
    assert harness.connections == []
    assert len((await service.list_sessions()).sessions) == 1


@pytest.mark.asyncio
async def test_competing_sends_admit_only_one_and_repeat_returns_receipt(code):
    service, harness, _ = code
    session = await session_for(code)
    command = new_id()
    results = await asyncio.gather(
        service.send(
            session.id, command, session.revision, "first", expected_epoch=service.epoch
        ),
        service.send(
            session.id,
            new_id(),
            session.revision,
            "second",
            expected_epoch=service.epoch,
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(result, CodeConflictError) for result in results) == 1
    run = results[0]
    assert not isinstance(run, BaseException)
    await harness.started.wait()
    repeat = await service.send(
        session.id, command, session.revision, "first", expected_epoch=service.epoch
    )
    assert repeat.id == run.id
    assert harness.connections[0].inputs == [(command, "first", "provider/model")]
    with pytest.raises(CodeConflictError):
        await service.send(
            session.id,
            command,
            session.revision,
            "changed",
            expected_epoch=service.epoch,
        )


@pytest.mark.asyncio
async def test_http_cancellation_does_not_cancel_native_creation(code):
    service, harness, _ = code
    session = await session_for(code)
    harness.creation_gate.clear()
    command = new_id()
    await service.send(
        session.id, command, session.revision, "continue", expected_epoch=service.epoch
    )
    await harness.creating.wait()
    # There is no HTTP-owned native waiter left to cancel after admission.
    detail = await service.get_detail(session.id)
    assert detail.run.id == command
    harness.creation_gate.set()
    await harness.started.wait()
    detail = await service.get_detail(session.id)
    assert detail.session.native_thread_id == "native-1"
    assert harness.connections[0].inputs[0][0] == command


@pytest.mark.asyncio
async def test_stop_before_native_ack_targets_that_run_only(code):
    service, harness, _ = code
    session = await session_for(code)
    harness.start_gate.clear()
    run = await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.submitted.wait()
    await service.stop(session.id, run.id)
    harness.start_gate.set()
    await harness.interrupted.wait()
    connection = harness.connections[0]
    assert connection.interrupts == ["turn-1"]
    await connection.finish("turn-1", "interrupted")
    detail = await service.get_detail(session.id)
    assert detail.run.status == "interrupted"
    second = await service.send(
        session.id,
        new_id(),
        detail.session.revision,
        "second",
        expected_epoch=service.epoch,
    )
    await harness.wait_inputs(2)
    await service.stop(session.id, run.id)
    assert second.id != run.id
    assert connection.interrupts == ["turn-1"]


@pytest.mark.asyncio
async def test_stop_during_creation_prevents_native_submission(code):
    service, harness, _ = code
    session = await session_for(code)
    harness.creation_gate.clear()
    run = await service.send(
        session.id,
        new_id(),
        session.revision,
        "do not run",
        expected_epoch=service.epoch,
    )
    await harness.creating.wait()
    await service.stop(session.id, run.id)
    harness.creation_gate.set()
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    assert detail.run.status == "interrupted"
    assert detail.session.native_thread_id == "native-1"
    assert harness.connections[0].inputs == []


@pytest.mark.asyncio
async def test_browser_observers_are_independent_of_work(code):
    service, harness, _ = code
    session = await session_for(code)
    first, _ = await service.subscribe()
    second, _ = await service.subscribe()
    await service.send(
        session.id,
        new_id(),
        session.revision,
        "keep running",
        expected_epoch=service.epoch,
    )
    await harness.started.wait()
    await first.aclose()
    await second.aclose()
    connection = harness.connections[0]
    await connection.text("turn-1", "answer", "Still running", complete=True)
    await connection.finish("turn-1")
    detail = await service.get_detail(session.id)
    assert detail.items[-1].text == "Still running"
    assert detail.run.status == "completed"
    assert not connection.closed


@pytest.mark.asyncio
async def test_idle_delete_removes_both_histories_and_blocks_late_create(code):
    service, harness, directory = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "hello", expected_epoch=service.epoch
    )
    await harness.started.wait()
    with pytest.raises(CodeConflictError):
        await service.delete_session(session.id, session.revision)
    assert harness.connections[0].deleted == []
    await harness.connections[0].finish("turn-1")
    detail = await service.get_detail(session.id)
    await service.delete_session(session.id, detail.session.revision)
    await service.wait_idle(session.id)
    assert harness.connections[0].deleted == ["native-1"]
    assert (await service.list_sessions()).sessions == ()
    with pytest.raises(CodeConflictError):
        await service.create_session(session.id, str(directory))


@pytest.mark.asyncio
async def test_restart_preserves_receipt_and_does_not_replay_input(
    database_factory, tmp_path
):
    harness = FakeHarness()
    database, lock = tmp_path / "code.db", tmp_path / "code.lock"
    first = CodeService(SQLiteCodeStore(database_factory(database, lock)), harness)
    await first.start()
    session = await first.create_session(new_id(), str(tmp_path))
    run = await first.send(
        session.id, new_id(), session.revision, "once", expected_epoch=first.epoch
    )
    await harness.started.wait()
    await first.close()
    await close_code_database(first)
    second = CodeService(SQLiteCodeStore(database_factory(database, lock)), harness)
    await second.start()
    try:
        repeat = await second.send(
            session.id, run.id, session.revision, "once", expected_epoch=second.epoch
        )
        assert repeat.id == run.id
        assert repeat.status == "interrupted"
        # A read-only history connection is allowed, but without a matching
        # interrupted native checkpoint neither replay nor continuation is sent.
        while second._jobs:
            await asyncio.wait_for(asyncio.gather(*tuple(second._jobs)), 3)
        assert [i for conn in harness.connections for i in conn.inputs] == [
            (run.id, "once", "provider/model")
        ]
    finally:
        await second.close()
        await close_code_database(second)


@pytest.mark.asyncio
async def test_two_answers_claim_one_native_prompt(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "approval", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.prompt(0)
    prompt = (await service.get_detail(session.id)).prompts[0]
    harness.answer_gate.clear()
    results = await asyncio.gather(
        service.answer(session.id, prompt.id, new_id(), {"choice": "accept"}),
        service.answer(session.id, prompt.id, new_id(), {"choice": "decline"}),
        return_exceptions=True,
    )
    assert sum(isinstance(result, CodeConflictError) for result in results) == 1
    await harness.answering.wait()
    harness.answer_gate.set()
    await harness.answered.wait()
    assert len(connection.answers) == 1
    assert (await service.get_detail(session.id)).prompts[0].status == "resolved"


@pytest.mark.asyncio
async def test_prompt_arrival_has_one_durable_position_despite_repeated_native_item(
    database_factory,
    code,
):
    service, harness, directory = code
    session = await session_for(code)
    run = await service.send(
        session.id, new_id(), session.revision, "Work", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.text("turn-1", "shared-tool", "Before approval", kind="tool")
    subscription, _ = await service.subscribe()
    try:
        for request_id in (1, 1, "1"):
            prompt = PromptRequest(
                request_id, "approval", {}, {}, "turn-1", "shared-tool"
            )
            connection.requests[request_id] = prompt
            await connection.sink(
                HarnessEvent(
                    connection.generation,
                    connection.thread_id,
                    "prompt",
                    turn_id="turn-1",
                    prompt=prompt,
                )
            )
        detail = await service.get_detail(session.id)
        entries = [item for item in detail.items if item.kind == "prompt"]
        assert len(entries) == len(detail.prompts) == 2
        assert [item.sequence for item in entries] == [3, 4]
        assert {item.id for item in entries} == {prompt.id for prompt in detail.prompts}
        events = subscription.__aiter__()
        async with asyncio.timeout(2):
            for _ in range(2):
                event = await anext(events)
                if event.event == "item.updated":
                    event = await anext(events)
                assert event.event == "prompt.updated"
                assert event.data["item"]["id"] == event.data["prompt"]["id"]
                assert event.data["runs"][0]["id"] == run.id
        for request_id in (1, "1"):
            await connection.resolve(request_id)
        await connection.text(
            "turn-1", "shared-tool", "Complete output", kind="tool", complete=True
        )
        await connection.text("turn-1", "after", "After approvals", complete=True)
        await connection.finish("turn-1")
        await service.close()
        await close_code_database(service)
        restored = CodeService(
            SQLiteCodeStore(
                database_factory(directory / "code.db", directory / "code.lock")
            ),
            harness,
        )
        await restored.start()
        try:
            saved = await restored.get_detail(session.id)
            assert [item for item in saved.items if item.kind == "prompt"] == entries
            assert [item.sequence for item in saved.items] == [1, 2, 3, 4, 5]
            assert all(prompt.status == "resolved" for prompt in saved.prompts)
            await restored.send(
                session.id,
                new_id(),
                saved.session.revision,
                "Continue",
                expected_epoch=restored.epoch,
            )
            await harness.wait_inputs(2)
            await harness.connections[-1].finish("turn-2")
            recovered = await restored.get_detail(session.id)
            assert [
                item for item in recovered.items if item.kind == "prompt"
            ] == entries
            assert (
                len(
                    [
                        item
                        for item in recovered.items
                        if item.native_item_id == "shared-tool"
                    ]
                )
                == 1
            )
        finally:
            await restored.close()
    finally:
        await subscription.aclose()


@pytest.mark.asyncio
async def test_active_prompt_outside_page_keeps_its_entry_run_and_older_cursor(code):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(
        session.id, new_id(), session.revision, "Work", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.prompt(0, turn_id=None)
    prompt = (await service.get_detail(session.id)).prompts[0]
    for index in range(55):
        await connection.text("turn-1", str(index), f"Output {index}", complete=True)
    await connection.finish("turn-1")
    newest = await service.get_detail(session.id)
    assert newest.next_before is not None
    assert len(newest.items) == 51
    assert newest.items[0].id == prompt.id
    assert newest.items[0].run_id == run.id
    assert newest.active_prompt_ids == (prompt.id,)
    await connection.resolve(0)
    resolved = await service.get_detail(session.id)
    assert resolved.active_prompt_ids == () and resolved.prompts == ()
    assert resolved.next_before == newest.next_before
    older = await service.get_detail(session.id, before=newest.next_before)
    assert older.prompts[0].id == prompt.id and older.prompts[0].status == "resolved"
    by_id = {item.id: item for item in (*older.items, *newest.items)}
    assert sorted(item.sequence for item in by_id.values()) == list(range(1, 58))


@pytest.mark.asyncio
async def test_prompt_during_thread_creation_has_a_saved_run_without_native_ids(code):
    service, harness, _ = code
    session = await session_for(code)
    harness.creation_gate.clear()
    run = await service.send(
        session.id, new_id(), session.revision, "Start", expected_epoch=service.epoch
    )
    await harness.creating.wait()
    connection = harness.connections[0]
    try:
        await connection.prompt(0, turn_id=None)
        detail = await service.get_detail(session.id)
        assert detail.run.native_turn_id is None
        assert detail.items[-1].id == detail.prompts[0].id
        assert detail.items[-1].run_id == run.id
        assert detail.items[-1].sequence == 2
        assert detail.prompts[0].native_turn_id is None
        await connection.resolve(0)
    finally:
        harness.creation_gate.set()


@pytest.mark.asyncio
async def test_native_resolution_while_answer_is_waiting_never_resurrects_prompt(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "approval", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.prompt(0)
    prompt = (await service.get_detail(session.id)).prompts[0]
    harness.answer_gate.clear()
    await service.answer(session.id, prompt.id, new_id(), {"choice": "accept"})
    await harness.answering.wait()
    await connection.resolve(0)
    harness.answer_gate.set()
    await harness.answered.wait()
    assert connection.answers == []
    assert (await service.get_detail(session.id)).prompts[0].status == "resolved"


@pytest.mark.asyncio
async def test_streaming_does_not_invalidate_rename_revision(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "hello", expected_epoch=service.epoch
    )
    await harness.started.wait()
    before = await service.get_detail(session.id)
    await harness.connections[0].text("turn-1", "answer", "partial")
    after = await service.get_detail(session.id)
    assert after.version > before.version
    assert after.session.revision == before.session.revision
    await service.update_settings(
        session.id, before.session.revision, {"title": "My code"}
    )
    assert (await service.get_detail(session.id)).session.title == "My code"


@pytest.mark.asyncio
async def test_context_usage_is_an_absolute_deduplicated_session_snapshot(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "hello", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    before = await service.get_detail(session.id)
    subscription, _ = await service.subscribe()
    events = subscription.__aiter__()
    try:
        await connection.context_usage("turn-1", 90_000)
        async with asyncio.timeout(2):
            event = await anext(events)
        after = await service.get_detail(session.id)
        assert event.event == "session.updated"
        assert event.data["session"]["context_used_tokens"] == 90_000
        assert after.session.context_used_tokens == 90_000
        assert after.session.revision == before.session.revision
        assert after.session.updated_at == before.session.updated_at
        assert (
            await service._store.get_session(session.id)
        ).context_used_tokens == 90_000

        await connection.context_usage("turn-1", 90_000)
        duplicate = await service.get_detail(session.id)
        assert duplicate.version == after.version

        await connection.context_usage("turn-1", 25_000)
        compacted = await service.get_detail(session.id)
        assert compacted.session.context_used_tokens == 25_000
        assert compacted.session.revision == after.session.revision
        assert compacted.session.updated_at == after.session.updated_at
        await connection.finish("turn-1")
    finally:
        await subscription.aclose()


@pytest.mark.asyncio
async def test_context_usage_is_retained_across_model_changes(code):
    service, harness, _ = code
    harness.configurations["provider/other"] = "other"
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.context_usage("turn-1", 40_000)
    await connection.finish("turn-1")

    detail = await service.get_detail(session.id)
    changed = await service.update_settings(
        session.id, detail.session.revision, {"model": "provider/other"}
    )
    assert changed.context_used_tokens == 40_000
    restored = await service.update_settings(
        session.id, changed.revision, {"model": "provider/model"}
    )
    assert restored.context_used_tokens == 40_000
    assert (await service._store.get_session(session.id)).context_used_tokens == 40_000

    await service.send(
        session.id,
        new_id(),
        restored.revision,
        "second",
        expected_epoch=service.epoch,
    )
    await harness.wait_inputs(2)
    await connection.context_usage("turn-2", 7_500)
    current = await service.get_detail(session.id)
    assert current.session.context_used_tokens == 7_500
    await connection.finish("turn-2")


@pytest.mark.asyncio
async def test_resumed_context_usage_is_accepted_after_the_next_run_is_admitted(code):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.started.wait()
    original = harness.connections[0]
    await original.context_usage("turn-1", 10_000)
    await original.finish("turn-1")

    session = (await service.get_detail(session.id)).session
    harness.configurations[harness.model] = "replacement"
    harness.start_gate.clear()
    harness.started.clear()
    harness.submitted.clear()
    await service.send(
        session.id, new_id(), session.revision, "second", expected_epoch=service.epoch
    )
    await harness.submitted.wait()
    resumed = harness.connections[1]
    assert original.closed
    assert resumed.resumed == [session.native_thread_id]

    await resumed.context_usage("turn-1", 11_000)
    await resumed.context_usage("turn-1", 12_000, generation=original.generation)
    await resumed.context_usage("turn-1", 13_000, thread_id="another-thread")
    replayed = await service.get_detail(session.id)
    assert replayed.session.context_used_tokens == 11_000
    assert (await service._store.get_session(session.id)).context_used_tokens == 11_000

    harness.start_gate.set()
    await harness.started.wait()
    await resumed.context_usage("turn-2", 20_000)
    current = await service.get_detail(session.id)
    assert current.session.context_used_tokens == 20_000
    await resumed.finish("turn-2")


@pytest.mark.asyncio
async def test_catalog_replacement_is_limited_to_selected_entry_and_session(code):
    service, harness, _ = code
    harness.configurations["provider/other"] = "other-1"
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await harness.started.wait()
    original = harness.connections[0]
    await original.finish("turn-1")
    harness.model = "provider/other"
    detail = await service.get_detail(session.id)
    selected = await service.update_settings(
        session.id, detail.session.revision, {"model": harness.model}
    )
    await service.send(
        session.id,
        new_id(),
        selected.revision,
        "second",
        expected_epoch=service.epoch,
    )
    await harness.wait_inputs(2)
    await original.finish("turn-2")
    assert len(harness.connections) == 1
    harness.configurations["unrelated/model"] = "new"
    harness.configurations["provider/other"] = "changed"
    detail = await service.get_detail(session.id)
    await service.send(
        session.id,
        new_id(),
        detail.session.revision,
        "third",
        expected_epoch=service.epoch,
    )
    await harness.wait_inputs(3)
    assert len(harness.connections) == 2
    assert original.closed
    assert harness.connections[1].resumed == ["native-1"]


@pytest.mark.asyncio
async def test_cancelled_http_admission_still_commits_and_executes_once(
    database_factory, tmp_path
):
    committed = asyncio.Event()
    release = asyncio.Event()

    class GatedStore(SQLiteCodeStore):
        async def admit_run(self, session, run, item, expected_revision):
            result = await super().admit_run(session, run, item, expected_revision)
            committed.set()
            await release.wait()
            return result

    harness = FakeHarness()
    service = CodeService(
        GatedStore(database_factory(tmp_path / "code.db", tmp_path / "code.lock")),
        harness,
    )
    await service.start()
    try:
        session = await service.create_session(new_id(), str(tmp_path))
        operation_id = new_id()
        http = asyncio.create_task(
            service.send(
                session.id,
                operation_id,
                session.revision,
                "once",
                expected_epoch=service.epoch,
            )
        )
        await committed.wait()
        http.cancel()
        with pytest.raises(asyncio.CancelledError):
            await http
        release.set()
        await harness.started.wait()
        repeat = await service.send(
            session.id,
            operation_id,
            session.revision,
            "once",
            expected_epoch=service.epoch,
        )
        assert repeat.id == operation_id
        assert len(harness.connections[0].inputs) == 1
    finally:
        release.set()
        await service.close()
        await close_code_database(service)


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["timer", "size", "complete", "detail"])
async def test_buffer_staging_and_each_flush_preserve_commit_and_observer_order(
    code, monkeypatch, flush_timer, trigger
):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "hello", expected_epoch=service.epoch
    )
    await harness.started.wait()
    before = await service.get_detail(session.id)
    connection = harness.connections[0]
    subscription, _ = await service.subscribe()
    save = service._store.save_progress
    writes = []

    async def observe_save(session, revision, **values):
        if values.get("items"):
            assert service.cursor == before.cursor
        await save(session, revision, **values)
        if values.get("items"):
            assert service.cursor == before.cursor
            writes.append(tuple(values["items"]))

    monkeypatch.setattr(service._store, "save_progress", observe_save)
    try:
        text = "x" * 4095
        await connection.text("turn-1", "answer", text)
        await asyncio.wait_for(flush_timer[0].wait(), 3)
        await connection.text("turn-1", "answer", text)
        observer, snapshot = await service.subscribe()
        await observer.aclose()
        assert snapshot["sessions"][0]["version"] == before.version + 1
        assert snapshot["cursor"] == before.cursor
        assert await service._store.items(session.id, None, None) == before.items
        assert writes == []

        if trigger == "timer":
            flush_timer[1].set()
        elif trigger == "size":
            await connection.text("turn-1", "answer", text + "x")
        elif trigger == "complete":
            await connection.text("turn-1", "answer", text, complete=True)
        else:
            await service.get_detail(session.id)

        async with asyncio.timeout(3):
            feed = aiter(subscription)
            event = await anext(feed)
            # Transient spinner status is distinct from saved transcript events.
            while event.event == "activity.updated":
                event = await anext(feed)
        assert event.event == "item.updated"
        assert event.id == before.cursor + 1
        assert event.data["version"] == before.version + (
            3 if trigger in {"size", "complete"} else 2
        )
        assert len(writes) == 1 and len(writes[0]) == 1
        saved = (await service._store.items(session.id, None, None))[-1]
        assert saved == writes[0][0]
        assert event.data["item"] == saved.model_dump(mode="json")
        assert saved.text == text + ("x" if trigger == "size" else "")
        assert saved.complete == (trigger == "complete")
    finally:
        flush_timer[1].set()
        await subscription.aclose()


@pytest.mark.asyncio
async def test_failed_terminal_bundle_retains_committed_records_and_staged_output(
    code, monkeypatch, flush_timer
):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "hello", expected_epoch=service.epoch
    )
    await harness.started.wait()
    connection = harness.connections[0]
    await connection.prompt(1)
    before = await service.get_detail(session.id)
    await connection.text("turn-1", "answer", "unsaved")
    await asyncio.wait_for(flush_timer[0].wait(), 3)
    save, publish = service._store.save_progress, service._events.publish
    attempted, published = [], []

    async def reject_terminal(session, revision, **values):
        run = values.get("run")
        if run is not None and run.status == "completed":
            attempted.append((session, values))
            raise CodeUnavailableError("Terminal commit failed")
        await save(session, revision, **values)

    def observe(event, data):
        published.append((event, data))
        return publish(event, data)

    monkeypatch.setattr(service._store, "save_progress", reject_terminal)
    monkeypatch.setattr(service._events, "publish", observe)
    await connection.finish("turn-1")
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    assert len(attempted) == 1
    candidate_session, values = attempted[0]
    assert candidate_session.revision == before.session.revision + 1
    assert [item.text for item in values["items"]] == ["unsaved"]
    assert [prompt.status for prompt in values["prompts"]] == ["expired"]
    assert await service._store.get_session(session.id) == before.session
    assert await service._store.latest_run(session.id) == before.run
    assert await service._store.items(session.id, None, None) == before.items
    assert await service._store.prompts(session.id) == before.prompts
    owner = service._owners[session.id]
    assert owner.state.session == before.session and owner.state.run == before.run
    assert owner.state.runs[before.run.id] == before.run
    assert tuple(owner.state.prompts.values()) == before.prompts
    assert [item.text for item in owner.state.pending_items] == ["unsaved"]
    assert connection.closed
    assert published and all(event == "session.notice" for event, _ in published)
    assert all(
        data["run"] == before.run.model_dump(mode="json") for _, data in published
    )
    with pytest.raises(CodeUnavailableError):
        await service.get_detail(session.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_review_liveness_flush_includes_pending_output_and_keeps_staging_version(
    code, monkeypatch, flush_timer, fail
):
    service, harness, _ = code
    session = await session_for(code)
    await service.send(
        session.id, new_id(), session.revision, "Delegate", expected_epoch=service.epoch
    )
    await harness.started.wait()
    first = harness.connections[0]
    packets = CodexPackets(first)
    await packets.spawn()
    await packets.review()
    review = (await service.get_detail(session.id)).items[-1]
    await first.finish("turn-1")
    harness.configurations[harness.model] = "replacement"
    session = (await service.get_detail(session.id)).session
    harness.started.clear()
    await service.send(
        session.id, new_id(), session.revision, "Continue", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    second = harness.connections[1]
    before = await service.get_detail(session.id)
    packets = CodexPackets(second)
    await packets.spawn()
    await second.text("turn-2", "reply", "pending")
    await asyncio.wait_for(flush_timer[0].wait(), 3)
    save, publish = service._store.save_progress, service._events.publish
    writes, published = [], []

    async def observe_save(session, revision, **values):
        assert service._version == before.version + 1
        assert service.cursor == before.cursor
        writes.append(tuple(values["items"]))
        if fail:
            raise CodeUnavailableError("Review flush failed")
        await save(session, revision, **values)

    def observe(event, data):
        published.append((event, data))
        return publish(event, data)

    monkeypatch.setattr(service._store, "save_progress", observe_save)
    monkeypatch.setattr(service._events, "publish", observe)
    await packets.review()
    assert len(writes) == 1
    assert {item.id for item in writes[0]} == {
        review.id,
        next(item.id for item in writes[0] if item.text == "pending"),
    }
    if fail:
        await asyncio.wait_for(service.wait_idle(session.id), 3)
        assert second.closed
        assert all(event != "item.updated" for event, _ in published)
        assert published[-1][1]["active_review_ids"] == []
        assert {
            item.id for item in service._owners[session.id].state.pending_items
        } == {item.id for item in writes[0]}
    else:
        assert [event for event, _ in published] == ["item.updated", "item.updated"]
        assert [data["version"] for _, data in published] == [
            before.version + 2,
            before.version + 3,
        ]
        assert all(data["active_review_ids"] == [review.id] for _, data in published)
        assert next(item for item in writes[0] if item.id == review.id) == review
    monkeypatch.setattr(service._store, "save_progress", save)


@pytest.mark.asyncio
@pytest.mark.parametrize("native_exists", [False, True])
async def test_startup_reconciles_persisted_deletion_without_another_native_delete(
    database_factory, code, native_exists
):
    service, harness, directory = code
    session = await idle_native(code)
    await service._store.save_progress(
        session.model_copy(
            update={"status": "deleting", "revision": session.revision + 1}
        ),
        session.revision,
    )
    await service.close()
    await close_code_database(service)
    if not native_exists:
        harness.histories.pop(session.native_thread_id)
    restarted = CodeService(
        SQLiteCodeStore(
            database_factory(directory / "code.db", directory / "code.lock")
        ),
        harness,
    )
    try:
        await restarted.start()
        await asyncio.wait_for(restarted.wait_idle(session.id), 3)
        if native_exists:
            detail = await restarted.get_detail(session.id)
            assert detail.session.status == "ready" and detail.items
        else:
            assert not (await restarted.list_sessions()).sessions
            assert await restarted._store.is_deleted(session.id)
        assert all(connection.deleted == [] for connection in harness.connections)
    finally:
        await restarted.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("may_have_input", [False, True])
async def test_missing_native_history_is_recreated_only_before_possible_input(
    database_factory, code, may_have_input
):
    service, harness, directory = code
    session = await session_for(code)
    await service._store.save_progress(
        session.model_copy(
            update={
                "native_thread_id": "missing",
                "native_may_have_input": may_have_input,
            }
        ),
        session.revision,
    )
    await service.close()
    await close_code_database(service)
    restarted = CodeService(
        SQLiteCodeStore(
            database_factory(directory / "code.db", directory / "code.lock")
        ),
        harness,
    )
    try:
        await restarted.start()
        await restarted.send(
            session.id,
            new_id(),
            session.revision,
            "next",
            expected_epoch=restarted.epoch,
        )
        if not may_have_input:
            await asyncio.wait_for(harness.started.wait(), 3)
            await harness.connections[-1].finish("turn-1")
        await asyncio.wait_for(restarted.wait_idle(session.id), 3)
        detail = await restarted.get_detail(session.id)
        assert detail.run is not None
        assert detail.run.status == ("failed" if may_have_input else "completed")
        assert len(harness.connections[-1].inputs) == (0 if may_have_input else 1)
    finally:
        await restarted.close()


@pytest.mark.asyncio
async def test_cancelled_close_waiter_does_not_cancel_owned_shutdown(code, monkeypatch):
    service, harness, _ = code
    session = await idle_native(code)
    connection = harness.connections[0]
    entered, release = asyncio.Event(), asyncio.Event()
    close = connection.close

    async def gated_close():
        entered.set()
        await release.wait()
        await close()

    monkeypatch.setattr(connection, "close", gated_close)
    waiter = asyncio.create_task(service.close())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        with pytest.raises(CodeUnavailableError):
            await service.send(
                session.id,
                new_id(),
                session.revision,
                "late",
                expected_epoch=service.epoch,
            )
        release.set()
        await asyncio.wait_for(asyncio.gather(service.close(), service.close()), 3)
        assert connection.closed and service.availability()[0] is False
    finally:
        release.set()
        await service.close()
        await close_code_database(service)


@pytest.mark.asyncio
async def test_fork_uses_native_selected_message_and_keeps_original_session(code, monkeypatch):
    from free_claude_code.application.code_sessions.models import NativeThread
    service, harness, directory = code
    service._harnesses["claude"] = harness
    source = await service._store.create(CodeSession(id=new_id(), cwd=str(directory), model=harness.model, harness="claude", native_thread_id="source-thread", native_permission_defaults={}, native_may_have_input=True))
    run = CodeRun(id=new_id(), session_id=source.id, text="question", model=source.model)
    user = CodeItem(id=run.id, run_id=run.id, session_id=source.id, sequence=1, kind="user", text=run.text, complete=True)
    source, run = await service._store.admit_run(source, run, user, source.revision)
    answer = CodeItem(id=new_id(), run_id=run.id, session_id=source.id, sequence=2, kind="text", text="answer", complete=True, native_item_id="text:message:0")
    await service._store.save_progress(source, source.revision, run=run.model_copy(update={"status":"completed"}), items=(answer,))
    connection = SimpleNamespace(fork_thread=AsyncMock(return_value=NativeThread("fork-thread", permission_defaults={})), close=AsyncMock())
    monkeypatch.setattr(harness, "open_history", AsyncMock(return_value=connection))
    fork = await service.fork_session(source.id, new_id(), answer.id, source.revision)
    connection.fork_thread.assert_awaited_once_with("source-thread", answer.native_item_id, source.title)
    connection.close.assert_awaited_once()
    assert fork.native_thread_id == "fork-thread"
    assert (await service._store.get_session(source.id)).native_thread_id == "source-thread"
    assert [item.text for item in (await service.get_detail(fork.id)).items] == ["question", "answer"]
    with pytest.raises(CodeConflictError):
        await service.fork_session(source.id, new_id(), answer.id, 999)
    assert connection.fork_thread.await_count == 1


@pytest.mark.asyncio
async def test_regenerate_rebinds_user_message_to_new_native_turn(code):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(session.id, new_id(), session.revision, "question", expected_epoch=service.epoch)
    await asyncio.wait_for(harness.started.wait(), 3)
    first = harness.connections[-1]
    await first.text("turn-1", "old-user", "question", kind="user", complete=True)
    await first.text("turn-1", "old-answer", "answer", complete=True)
    await first.finish("turn-1")
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    user = next(item for item in detail.items if item.kind == "user")
    answer = next(item for item in detail.items if item.kind == "text")
    assert user.native_turn_id == "turn-1"
    harness.started.clear()
    replacement = await service.regenerate(session.id, answer.id, detail.session.revision)
    assert replacement.id == run.id
    await asyncio.wait_for(harness.started.wait(), 3)
    second = harness.connections[-1]
    await second.text("turn-2", "new-user", "question", kind="user", complete=True)
    await second.text("turn-2", "new-answer", "replacement", complete=True)
    await second.finish("turn-2")
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    detail = await service.get_detail(session.id)
    users = [item for item in detail.items if item.kind == "user"]
    assert len(users) == 1 and users[0].id == user.id
    assert users[0].native_turn_id == "turn-2" and users[0].native_item_id == "new-user"
    assert [item.text for item in detail.items if item.kind == "text"] == ["replacement"]
    assert (await service._store.get_run(session.id, run.id)).status == "completed"


@pytest.mark.asyncio
async def test_regenerate_replaces_answer_without_adding_another_user_message(code, monkeypatch):
    from free_claude_code.application.code_sessions.models import NativeThread
    service,harness,directory=code
    service._harnesses["claude"]=harness
    source=await service._store.create(CodeSession(id=new_id(),cwd=str(directory),model=harness.model,harness="claude",native_thread_id="source-thread",native_permission_defaults=harness.permission_defaults,native_may_have_input=True))
    run=CodeRun(id=new_id(),session_id=source.id,text="question",model=source.model)
    user=CodeItem(id=run.id,run_id=run.id,session_id=source.id,sequence=1,kind="user",text="question",complete=True)
    source,run=await service._store.admit_run(source,run,user,source.revision)
    answer=CodeItem(id=new_id(),run_id=run.id,session_id=source.id,sequence=2,kind="text",text="discard",complete=True,native_item_id="text:answer:0")
    await service._store.save_progress(source,source.revision,run=run.model_copy(update={"status":"completed"}),items=(answer,))
    connection=SimpleNamespace(fork_thread=AsyncMock(return_value=NativeThread("before-question",permission_defaults={})),close=AsyncMock())
    monkeypatch.setattr(harness,"open_history",AsyncMock(return_value=connection))
    harness.histories["before-question"] = []
    replacement=await service.regenerate(source.id,answer.id,source.revision,True)
    connection.fork_thread.assert_awaited_once_with("source-thread",answer.native_item_id,source.title,prompt="question")
    assert replacement.id == run.id and "Pesquise na web" in replacement.text
    await asyncio.wait_for(harness.started.wait(),2)
    assert [item.id for item in (await service.get_detail(source.id)).items] == [user.id]
    assert service._owners[source.id].state.next_sequence() > answer.sequence
    await harness.connections[-1].finish("turn-1")
    await service.wait_idle(source.id)

@pytest.mark.asyncio
async def test_only_sdk_authored_progress_is_emitted_not_tool_description(code):
    """A command's description belongs in Work, never in the shimmer."""
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(
        session.id, new_id(), session.revision, "Corrigir animação",
        expected_epoch=service.epoch,
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    subscription, _ = await service.subscribe()
    stream = subscription.__aiter__()
    try:
        await connection.sink(HarnessEvent(
            connection.generation, connection.thread_id, "item", turn_id="turn-1",
            item=ItemUpdate("turn-1", "tool-1", "tool_call", title="Bash",
                text='{"command":"mkdir project"}',
                raw={"input": {"description": "Criar a pasta do novo projeto"}},
                complete=True),
        ))
        await connection.sink(HarnessEvent(
            connection.generation, connection.thread_id, "item", turn_id="turn-1",
            item=ItemUpdate("turn-1", "answer-1", "text",
                text="Resposta do Claude que não é progresso", complete=True),
        ))
        await connection.sink(HarnessEvent(
            connection.generation, connection.thread_id, "activity", turn_id="turn-1",
            message="Reorganizando os arquivos do projeto",
            raw={"source": "sdk", "phase": "summary"},
        ))
        async with asyncio.timeout(3):
            sdk_event = await anext(stream)
            while sdk_event.event != "activity.updated":
                sdk_event = await anext(stream)
        assert sdk_event.data["run_id"] == run.id
        assert sdk_event.data["label"] == "Reorganizando os arquivos do projeto"
        assert sdk_event.data["source"] == "sdk"
        assert sdk_event.data["phase"] == "summary"
        assert "Criar a pasta do novo projeto" not in str(sdk_event.data)
        await connection.finish("turn-1")
    finally:
        await subscription.aclose()


@pytest.mark.asyncio
async def test_compaction_activity_events_are_ephemeral_and_end_cleanly(code):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(session.id, new_id(), session.revision,
        'Resuma esta conversa', expected_epoch=service.epoch)
    await asyncio.wait_for(harness.started.wait(), 3)
    # The turn_started event is committed asynchronously after harness.started.
    # Let that durable transition settle before measuring transient events.
    await asyncio.sleep(0.08)
    conn = harness.connections[0]
    subscription, _ = await service.subscribe()
    feed = subscription.__aiter__()
    try:
        old_version = service._version
        for phase, label in [('compacting','Compactando conversa…'),
                             ('compact_end','Pensando...')]:
            await conn.sink(HarnessEvent(conn.generation,conn.thread_id,'activity',turn_id='turn-1',
                message=label,raw={'phase':phase,'source':'sdk'}))
            async with asyncio.timeout(3):
                event = await anext(feed)
                while event.event != 'activity.updated':
                    event = await anext(feed)
            assert event.data['run_id'] == run.id
            assert event.data['phase'] == phase
            assert event.data['label'] == label
            assert event.data['source'] == 'sdk'
            assert service._version == old_version, 'spinner states cannot mutate history version'
        await conn.finish('turn-1')
    finally:
        await subscription.aclose()


@pytest.mark.asyncio
async def test_sdk_tool_progress_heartbeats_reach_ui_and_do_not_advance_cursor(code):
    service, harness, _ = code
    session = await session_for(code)
    run = await service.send(session.id, new_id(), session.revision,
        'Execute um comando', expected_epoch=service.epoch)
    await asyncio.wait_for(harness.started.wait(), 3)
    await asyncio.sleep(0.08)
    conn = harness.connections[0]
    subscription, _ = await service.subscribe()
    feed = subscription.__aiter__()
    try:
        cursor = service._version
        for phase,label,heartbeat in [('tool','Executando comando',False),
                                       ('tool','Executando comando',True),
                                       ('thinking','Pensando...',False)]:
            await conn.sink(HarnessEvent(conn.generation,conn.thread_id,'activity',
                turn_id='turn-1',message=label,
                raw={'phase':phase,'source':'sdk','heartbeat':heartbeat}))
            async with asyncio.timeout(3):
                progress=await anext(feed)
                while progress.event != 'activity.updated':
                    progress=await anext(feed)
            assert progress.data['run_id']==run.id
            assert progress.data['phase']==phase
            assert progress.data['label']==label
            assert progress.data['source']=='sdk'
            assert service._version==cursor
        await conn.finish('turn-1')
    finally:
        await subscription.aclose()


@pytest.mark.asyncio
async def test_codex_steered_message_matches_receipt_live_and_after_reconnect(code, monkeypatch):
    service, harness, _ = code
    session = await session_for(code)
    run_id, message_id = new_id(), new_id()
    await service.send(session.id, run_id, session.revision, "start", expected_epoch=service.epoch)
    await harness.started.wait()
    connection = harness.connections[0]
    turn_id = "turn-1"
    update = ItemUpdate(turn_id, "native-message", "user", text="continue",
                        client_id=message_id, complete=True)

    async def steer(native_turn_id, client_id, text):
        assert (native_turn_id, client_id, text) == (turn_id, message_id, "continue")
        harness.histories[connection.thread_id].append(update)
        await connection.sink(HarnessEvent(
            connection.generation, connection.thread_id, "item", turn_id=turn_id, item=update,
        ))

    monkeypatch.setattr(connection, "steer_turn", steer, raising=False)
    receipt = await service.send_message(session.id, run_id, message_id, "continue", expected_epoch=service.epoch)
    assert receipt["status"] == "forwarded"
    item = await service._store.get_item(session.id, message_id)
    assert item.native_item_id == "native-message"
    assert item.detail == "forwarded"
    await connection.finish(turn_id)
    await service.wait_idle(session.id)
    await connection.close()

    detail = await service.get_detail(session.id)
    later = new_id()
    harness.input_changed.clear()
    await service.send(session.id, later, detail.session.revision, "next", expected_epoch=service.epoch)
    await asyncio.wait_for(harness.input_changed.wait(), 2)
    assert harness.connections[1].inputs[0][0] == later
    detail = await service.get_detail(session.id)
    assert [item.text for item in detail.items if item.run_id == run_id and item.kind == "user"] == [
        "start", "continue",
    ]
    await harness.connections[1].finish("turn-2")


@pytest.mark.asyncio
async def test_retry_links_original_without_conflating_equal_messages(code):
    from free_claude_code.api.code_sessions_routes import _item_payload

    service, harness, _ = code
    session = await session_for(code)
    original = await service.send(
        session.id, new_id(), session.revision, "Same prompt", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    await connection.finish("turn-1", "failed", "retryable")
    await service.wait_idle(session.id)
    session = (await service.get_detail(session.id)).session
    retry = await service.send(
        session.id, new_id(), session.revision, original.text,
        expected_epoch=service.epoch, retry_of=original.id,
    )
    items = (await service.get_detail(session.id)).items
    assert "retry_of" not in _item_payload(next(i for i in items if i.id == original.id))
    assert _item_payload(next(i for i in items if i.id == retry.id))["retry_of"] == original.id


@pytest.mark.asyncio
async def test_editing_user_message_replaces_it_and_rewinds_later_turns(code):
    service, harness, _ = code
    session = await session_for(code)
    for index, text in enumerate(("keep me", "replace me", "remove me"), 1):
        if index > 1:
            harness.started.clear()
        run = await service.send(
            session.id, new_id(), session.revision, text, expected_epoch=service.epoch
        )
        await asyncio.wait_for(harness.started.wait(), 3)
        connection = harness.connections[0]
        await connection.finish(f"turn-{index}")
        await service.wait_idle(session.id)
        session = (await service.get_detail(session.id)).session
        if index == 2:
            edited_id = run.id

    harness.started.clear()
    edited = await service.regenerate(
        session.id, edited_id, session.revision, edited_text="new text"
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    detail = await service.get_detail(session.id)
    assert [item.text for item in detail.items if item.kind == "user"] == ["keep me", "new text"]
    assert edited.id != edited_id
    assert len(harness.connections) == 2
    assert "keep me" in harness.connections[-1].inputs[-1][1]
    assert "remove me" not in harness.connections[-1].inputs[-1][1]


@pytest.mark.asyncio
async def test_instant_message_edit_sends_only_prefix_and_new_image(code, monkeypatch):
    from contextlib import asynccontextmanager
    import json
    import httpx

    service, harness, directory = code
    monkeypatch.setenv("KODA_GRAPHICS_DB", str(directory / "graphics.db"))
    harness.efforts = (*harness.efforts, "instant")
    session = await session_for(code)
    session = await service.update_settings(session.id, session.revision, {"reasoning_effort": "instant"})
    requests = []

    class Response:
        status_code = 200

        async def aiter_lines(self):
            yield "data: " + json.dumps({
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": f"answer {len(requests)}"},
            })
            yield 'data: {"type":"message_stop"}'

    class Client:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass

        @asynccontextmanager
        async def stream(self, *args, **kwargs):
            requests.append(kwargs["json"])
            yield Response()

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    for message in ("prefix", "edit this", "later"):
        run = await service.send(
            session.id, new_id(), session.revision, message, expected_epoch=service.epoch,
        )
        if message == "edit this":
            selected_id = run.id
        await asyncio.wait_for(service.wait_idle(session.id), 3)
        session = (await service.get_detail(session.id)).session

    image_dir = service._attachments._session_directory(session.id)
    image_dir.mkdir(parents=True, exist_ok=True)
    image_id = new_id()
    (image_dir / f"{image_id}.png").write_bytes(b"image-bytes")
    await service.regenerate(
        session.id, selected_id, session.revision, edited_text="corrected",
        attachment_ids=[image_id],
    )
    await asyncio.wait_for(service.wait_idle(session.id), 3)
    messages = requests[-1]["messages"]
    assert messages[:2] == [
        {"role": "user", "content": "prefix"}, {"role": "assistant", "content": "answer 1"},
    ]
    assert len(messages) == 3
    assert messages[-1]["content"][0] == {"type": "text", "text": "corrected"}
    assert messages[-1]["content"][1]["source"]["media_type"] == "image/png"
    assert messages[-1]["content"][1]["source"]["data"] == "aW1hZ2UtYnl0ZXM="


@pytest.mark.asyncio
async def test_cli_live_history_and_handoff(code, monkeypatch):
    from contextlib import closing
    import json
    import sqlite3

    service, harness, home = code
    monkeypatch.setenv("CODEX_HOME", str(home))
    (home / "sessions").mkdir()
    path = home / "sessions/history.jsonl"
    tid, turn = new_id(), new_id()
    with closing(sqlite3.connect(home / "state_5.sqlite")) as db, db:
        db.execute("CREATE TABLE threads(id,rollout_path,cwd,title,model,created_at,updated_at,source,archived,model_provider)")
        db.execute("INSERT INTO threads VALUES(?,?,?,?,?,1,2,'cli',0,'openai')", (tid, str(path), str(home), "Teste", harness.model))

    def event(kind, **kwargs):
        return json.dumps(dict(type="event_msg", timestamp="2026-01-01T00:00:00Z",
                               payload=dict(type=kind, turn_id=turn, **kwargs))) + "\n"

    path.write_text(event("task_started") + event("item_completed", item=dict(
        type="UserMessage", content=[dict(text="oi")])))
    assert not (await service.list_sessions()).sessions
    session, = (await service.list_sessions(include_cli=True)).sessions
    first = await service.get_detail(session.id)
    assert first.cli_running and first.items[0].text == "oi"
    with pytest.raises(CodeConflictError, match="CLI"):
        await service.send(session.id, new_id(), session.revision, "segue", expected_epoch=service.epoch)
    with path.open("a") as f:
        f.write(event("item_completed", item=dict(type="AgentMessage", content=[dict(text="ok")])).rstrip())
    assert len((await service.get_detail(session.id)).items) == 1
    with path.open("a") as f:
        f.write("\n" + event("task_complete"))
    detail = await service.get_detail(session.id)
    assert not detail.cli_running and [i.text for i in detail.items] == ["oi", "ok"]
    harness.histories[tid] = [ItemUpdate(turn, "a", "user", text="oi", client_id=new_id())]
    await service.send(session.id, new_id(), session.revision, "segue", expected_epoch=service.epoch)
    await asyncio.wait_for(harness.submitted.wait(), 3)
    assert harness.connections[-1].resumed == [tid]
    assert [i.text for i in (await service.get_detail(session.id)).items][:3] == ["oi", "ok", "segue"]


@pytest.mark.asyncio
async def test_continuation_preserves_user_history(code):
    service, harness, _ = code
    session = await session_for(code)
    original = await service.send(
        session.id, new_id(), session.revision, "first", expected_epoch=service.epoch
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    connection = harness.connections[0]
    await connection.finish("turn-1", "interrupted")
    await service.wait_idle(session.id)
    detail = await service.get_detail(session.id)
    harness.started.clear()
    await service.send(
        session.id, new_id(), detail.session.revision, "",
        expected_epoch=service.epoch, continue_of=original.id,
    )
    await asyncio.wait_for(harness.started.wait(), 3)
    assert connection.inputs[-1][1] == ""
    items = (await service.get_detail(session.id)).items
    assert [item.text for item in items if item.kind == "user"] == ["first"]


@pytest.mark.asyncio
async def test_proxy_media_tool_is_published_and_persisted(code, monkeypatch):
    from free_claude_code.providers.openai_responses import local_video

    service, harness, _ = code
    session = await session_for(code)
    original_prepare = harness.prepare
    async def prepare(model, effort, mode, service_tier=None):
        return await original_prepare(model, effort, mode)
    monkeypatch.setattr(harness, "prepare", prepare)
    run = await service.send(session.id, new_id(), session.revision,
        "Watch a video", expected_epoch=service.epoch)
    await asyncio.wait_for(harness.started.wait(), 3)
    conn = harness.connections[0]
    subscription, _ = await service.subscribe()
    feed = subscription.__aiter__()
    req_id = new_id()
    local_video.bind_request_session(req_id, session.id, service.record_proxy_tool_call)
    try:
        args = {"source_ref": "/tmp/test.mp4"}
        item_id = None
        for status in ("running", "completed"):
            await local_video.emit_tool_event(req_id, "media-1", "video_inspector", args,
                status=status, output_text="metadata" if status == "completed" else "")
            async with asyncio.timeout(3):
                while True:
                    event = await anext(feed)
                    if event.event == "item.updated" and event.data["item"]["title"] == "video_inspector":
                        break
            item = event.data["item"]
            assert item["run_id"] == run.id
            assert item["complete"] is (status == "completed")
            assert event.data["runs"][0]["id"] == run.id
            if item_id is None:
                item_id = item["id"]
            assert item["id"] == item_id
            saved = await service._store.get_item(session.id, item_id)
            assert saved.raw["arguments"] == args
            assert saved.complete is (status == "completed")
        assert saved.detail == "metadata"
        await conn.finish("turn-1")
        await service.wait_idle(session.id)
    finally:
        local_video.unbind_request_session(req_id)
        await subscription.aclose()


@pytest.mark.asyncio
async def test_linked_project_relocates_idle_session_and_reopens_agent(code, monkeypatch):
    import json

    service, harness, directory = code
    session = await session_for(code)
    old_cwd = session.cwd
    target = directory / "new-project"
    target.mkdir()
    registry = directory / "projects.json"
    monkeypatch.setenv("FCC_PROJECTS_FILE", str(registry))
    other = await session_for(code)
    run = await service.send(session.id, new_id(), session.revision, "before", expected_epoch=service.epoch)
    await harness.wait_inputs(1)
    first = harness.connections[0]
    original_thread = (await service.get_detail(session.id)).session.native_thread_id
    registry.write_text(json.dumps({"projects": [{"cwd": str(target), "session_ids": [session.id]}]}))
    # Running turns must remain on their original cwd.
    assert (await service.sync_project_cwd(session.id)).cwd == old_cwd
    assert not first.closed
    await first.finish(f"turn-{run.ordinal}")
    await service.wait_idle(session.id)
    # An existing mismatch is also repaired on the next send, even without visiting the project list.
    previous = await service._store.get_session(session.id)
    second = await service.send(session.id, new_id(), previous.revision, "after", expected_epoch=service.epoch)
    await harness.wait_inputs(2)
    assert first.closed
    assert len(harness.connections) == 2
    assert service._owners[session.id].connection_cwd == str(target)
    actual = (await service.get_detail(session.id)).session
    assert actual.cwd == str(target)
    assert actual.native_thread_id == original_thread
    assert (await service.get_detail(other.id)).session.cwd == old_cwd
    await harness.connections[-1].finish(f"turn-{second.ordinal}")
    await service.wait_idle(session.id)

@pytest.mark.asyncio
async def test_graphics_feedback_automatic_native_delivery_and_history(code, monkeypatch):
    import json
    from free_claude_code import graphics as g
    service, harness, directory = code
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(directory/"graphics.db"))
    session=await session_for(code)
    run=await service.send(session.id,new_id(),session.revision,"chart",expected_epoch=service.epoch)
    await asyncio.wait_for(harness.started.wait(),3)
    connection=harness.connections[0]
    receipt=g.register_graphics({"ids":["chart_001"]})
    token=json.loads(receipt.split(":",1)[1])["token"]
    got=asyncio.Event()
    async def steer(turn_id,op,text):
        assert turn_id=="turn-1"
        assert g.is_internal_feedback(text)
        assert '"chartId":"chart_001"' in text
        update=ItemUpdate(turn_id,"feedback-native","user",text=text,client_id=op,complete=True)
        harness.histories[connection.thread_id].append(update)
        await connection.sink(HarnessEvent(connection.generation,connection.thread_id,"item",turn_id=turn_id,item=update))
        got.set()
    monkeypatch.setattr(connection,"steer_turn",steer,raising=False)
    for update in [
        ItemUpdate("turn-1","register","tool_call",title="mcp__koda_graphics__register_graphics",text='{"ids":["chart_001"]}',detail=receipt,complete=True),
        ItemUpdate("turn-1","chart","text",text='<chart id="chart_001">...</chart>',complete=True),
    ]:
        await connection.sink(HarnessEvent(connection.generation,connection.thread_id,"item",turn_id="turn-1",item=update))
    g.record_feedback(token,dict(event="chart_rendered",chartId="chart_001",success=False,type="bar",width=0,height=0,renderTime=42,error="Invalid chart"))
    await service.deliver_graphics_feedback()
    await asyncio.wait_for(got.wait(),3)
    await connection.finish("turn-1")
    await service.wait_idle(session.id)
    assert [i.text for i in (await service.get_detail(session.id)).items if i.kind=="user"]==["chart"]
    await connection.close()
    session=(await service.get_detail(session.id)).session
    harness.input_changed.clear()
    await service.send(session.id,new_id(),session.revision,"next",expected_epoch=service.epoch)
    await asyncio.wait_for(harness.input_changed.wait(),3)
    assert [i.text for i in (await service.get_detail(session.id)).items if i.kind=="user"]==["chart","next"]
    await harness.connections[-1].finish("turn-2")

@pytest.mark.asyncio
@pytest.mark.parametrize("success", [True, False])
async def test_graphics_feedback_instant_hidden_continuation(code, monkeypatch, success):
    import copy,json,httpx
    from contextlib import asynccontextmanager
    from free_claude_code import graphics as g
    service,harness,directory=code
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(directory/"graphics.db"))
    harness.efforts=(*harness.efforts,"instant")
    session=await session_for(code)
    session=await service.update_settings(session.id,session.revision,{"reasoning_effort":"instant"})
    requests=[]
    chart='\n```graphics\n<chart type="bar" id="chart_001">\n<series name="A">\n["Jan",100]\n</series>\n</chart>\n```'
    class Response:
        status_code=200
        def __init__(self, events): self.events=events
        async def aiter_lines(self):
            for event in self.events: yield "data: "+json.dumps(event)
    class Client:
        def __init__(self,*a,**kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*a): pass
        @asynccontextmanager
        async def stream(self,*a,**kw):
            payload=copy.deepcopy(kw["json"])
            requests.append(payload)
            assert "graphics_feedback" not in {t["name"] for t in payload.get("tools",[])}
            if len(requests)==1:
                events=[{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"register","name":"register_graphics"}},{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":'{"ids":["chart_001"]}'}}]
            elif len(requests)==2:
                receipt=payload["messages"][-1]["content"][0]["content"]
                token=json.loads(receipt.split(":",1)[1])["token"]
                g.record_feedback(token,dict(event="chart_rendered",chartId="chart_001",success=success,type="bar",width=800 if success else 0,height=400 if success else 0,renderTime=42))
                events=[{"type":"content_block_delta","delta":{"type":"text_delta","text":chart}}]
            else:
                assert not success and len(requests)==3
                observed = [m for m in payload["messages"] if isinstance(m.get("content"),str)
                            and "<koda_graphics_feedback>" in m["content"]]
                assert observed and all(m["role"]=="assistant" for m in observed)
                assert '"chartId":"chart_001"' in observed[-1]["content"]
                events=[{"type":"content_block_delta","delta":{"type":"text_delta","text":" "}},{"type":"message_stop"}]
            yield Response(events)
    monkeypatch.setattr(httpx,"AsyncClient",Client)
    await service.send(session.id,new_id(),session.revision,"make a chart",expected_epoch=service.epoch)
    await asyncio.wait_for(service.wait_idle(session.id),5)
    detail=await service.get_detail(session.id)
    assert len(requests)==(2 if success else 3)
    assert [i.text for i in detail.items if i.kind=="user"]==["make a chart"]
    assert [i.text for i in detail.items if i.kind=="text"]==[chart]
    assert len(g.pending_feedback("fcc:"+session.id))==(1 if success else 0)
    assert detail.run.status=="completed"
    assert all(i.complete for i in detail.items if i.kind=="text")

@pytest.mark.asyncio
@pytest.mark.parametrize("patch_in_place", [False, True])
async def test_instant_render_error_interrupts_open_stream_and_repairs_same_run(code, monkeypatch, patch_in_place):
    import copy
    import httpx
    import json
    from contextlib import asynccontextmanager
    from free_claude_code import graphics as graphics

    service, harness, directory = code
    monkeypatch.setenv("KODA_GRAPHICS_DB", str(directory / "graphics.db"))
    harness.efforts = (*harness.efforts, "instant")
    session = await session_for(code)
    session = await service.update_settings(session.id, session.revision, {"reasoning_effort": "instant"})
    cancelled_invalid_stream = asyncio.Event()
    never = asyncio.Event()
    requests = []
    invalid = 'Vou fazer um cronômetro.\n\n```koda-ui\n<ui id="clock">\n{"children":[{"type":"button","border":true}]}\n</ui>\n```'
    fixed = '```koda-ui\n<ui id="clock_fixed">\n{"children":[{"type":"text","text":"00:00"}]}\n</ui>\n```'

    def sse(event):
        return "data: " + json.dumps(event)

    def text(message):
        return sse({"type":"content_block_delta","delta":{"type":"text_delta","text":message}})

    class Response:
        status_code = 200

        def __init__(self, index, payload):
            self.index = index
            self.payload = payload

        async def aiter_lines(self):
            if self.index == 3 and patch_in_place:
                yield sse({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"patch","name":"repair_ui"}})
                command={"id":"clock","path":["children",0,"border"],"action":"remove"}
                yield sse({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":json.dumps(command)}})
            elif self.index in (1, 3):
                visual_id = "clock" if self.index == 1 else "clock_fixed"
                yield sse({"type":"content_block_start","index":0,"content_block":{
                    "type":"tool_use","id":f"register-{self.index}","name":"register_ui"}})
                yield sse({"type":"content_block_delta","index":0,"delta":{
                    "type":"input_json_delta","partial_json":json.dumps({"ids":[visual_id]})}})
            elif self.index == 2:
                receipt = self.payload["messages"][-1]["content"][0]["content"]
                token = json.loads(receipt.split(":", 1)[1])["token"]
                yield text(invalid[:-3])
                assert not graphics.closed_visual_ids(invalid[:-3])
                yield text(invalid[-3:])
                await asyncio.sleep(.05)
                graphics.record_feedback(token, dict(event="ui_rendered",uiId="clock",success=False,
                    type="interactive",width=0,height=0,renderTime=15,error="Propriedade desconhecida: border"))
                await service.deliver_graphics_feedback()
                try:
                    await never.wait()
                finally:
                    cancelled_invalid_stream.set()
            else:
                yield text("Continuação depois da interface." if patch_in_place else fixed)
                yield sse({"type":"message_stop"})

    class Client:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass

        @asynccontextmanager
        async def stream(self, *args, **kwargs):
            payload = copy.deepcopy(kwargs["json"])
            requests.append(payload)
            index = len(requests)
            if index == 3:
                assert cancelled_invalid_stream.is_set()
                observed = [m for m in payload["messages"] if isinstance(m.get("content"),str)
                            and "Propriedade desconhecida: border" in m["content"]]
                assert observed and all(m["role"]=="assistant" for m in observed)
                assert any(t["name"] == "repair_ui" for t in payload["tools"])
            assert index <= 4
            yield Response(index,payload)

    monkeypatch.setattr(httpx,"AsyncClient",Client)
    await service.send(session.id,new_id(),session.revision,"gere um cronômetro",expected_epoch=service.epoch)
    await asyncio.wait_for(service.wait_idle(session.id),6)
    detail=await service.get_detail(session.id)
    assert len(requests)==4
    assert [item.text for item in detail.items if item.kind=="user"]==["gere um cronômetro"]
    visible = [item.text for item in detail.items if item.kind=="text"]
    if patch_in_place:
        assert visible == [invalid.replace(',"border":true',''),"Continuação depois da interface."]
    else:
        assert visible == [invalid, fixed]
    assert detail.run.status=="completed"
    assert not graphics.pending_feedback("fcc:"+session.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("compose_message, compact",[(False,False),(True,False),(True,"legacy"),(True,"rules")])
async def test_generate_ui_composes_from_responses_argument_deltas(code, monkeypatch, compose_message, compact):
    import httpx
    import json
    from contextlib import asynccontextmanager
    from free_claude_code import graphics
    from free_claude_code.core.openai_responses.provider_stream import ResponsesProviderStream

    service, harness, directory = code
    monkeypatch.setenv("KODA_GRAPHICS_DB", str(directory / "graphics.db"))
    harness.efforts = (*harness.efforts, "instant")
    session = await session_for(code)
    session = await service.update_settings(session.id, session.revision, {"reasoning_effort": "instant"})
    before_tick = (
        '{"definition":{"runtime":{"state":{"seconds":0,"running":true}},'
        '"children":[{"type":"display","expr":{"var":"seconds"}}],'
    )
    after_tick = '"events":{"tick":[{"do":"set","key":"seconds","value":{"op":"add","args":[{"var":"seconds"},1]}}]},"tickMs":1000}}'
    tool_name = "compose_message" if compose_message else "generate_ui"
    if compose_message:
        before_tick = ('{"parts":[{"text":"Status: "},{"id":"v1","badge":{"text":"Funcionando","color":"success"}},'
            '{"text":" na conversa."},{"id":"v2","widget":'+before_tick.split(":",1)[1])
        after_tick += ',{"text":"Pronto."},{"id":"v3","highlight":{"text":"Agora"}}]}'
    if compact:
        state = '<state seconds="0" running="true"/>' if compact == "rules" else '<state>{"seconds":0,"running":true}</state>'
        rules = (
            'tick: seconds = add($seconds, 1)' if compact == "rules"
            else '{"tick":[{"do":"set","key":"seconds","value":{"op":"add","args":[{"var":"seconds"},1]}}]}'
        )
        before_tick = (
            '{"parts":[{"text":"Status: "},{"id":"v1","markup":'
            + json.dumps('<badge color="success">Funcionando</badge>')
            + '},{"text":" na conversa."},{"id":"v2","markup":'
            + json.dumps(f'<ui tickMs="1000">{state}<display expr="$seconds"/>')[:-1]
        )
        after_tick = (
            json.dumps(f'<events>{rules}</events></ui>')[1:]
            + '},{"text":"Pronto."},{"id":"v3","highlight":{"text":"Agora"}}]}'
        )
    requests = []

    class Response:
        status_code = 200

        def __init__(self, round_number):
            self.round_number = round_number

        async def aiter_lines(self):
            if self.round_number == 1:
                bridge = ResponsesProviderStream(message_id="msg_ui", model="test", input_tokens=1)
                def feed(kind, data):
                    for frame in bridge.feed(kind, data):
                        yield from frame.splitlines()
                item = {"id":"fc_clock","call_id":"call_clock","type":"function_call","name":tool_name}
                for line in feed("response.output_item.added", {"item":item}):
                    yield line
                for line in feed("response.function_call_arguments.delta", {"item_id":"fc_clock","delta":before_tick}):
                    yield line
                detail = await service.get_detail(session.id)
                preview = next(i for i in detail.items if i.kind=="text" and "koda-ui" in i.text)
                assert not preview.complete
                assert '"seconds"' in preview.text
                if not compact:
                    assert '"tickMs"' not in preview.text
                closed = graphics.closed_visual_ids(preview.text)
                assert len(closed) == (1 if compose_message else 0)
                if compose_message:
                    assert preview.text.startswith("Status: <koda-span ")
                    assert "Funcionando</koda-span> na conversa." in preview.text
                for line in feed("response.function_call_arguments.delta", {"item_id":"fc_clock","delta":after_tick}):
                    yield line
                for line in feed("response.output_item.done", {"item":dict(item,arguments=before_tick+after_tick)}):
                    yield line
                for line in feed("response.completed", {"response":{"status":"completed","output":[item]}}):
                    yield line
            else:
                pytest.fail("A complete visual answer must not need a second model request.")

    class Client:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass

        @asynccontextmanager
        async def stream(self, *args, **kwargs):
            requests.append(kwargs["json"])
            yield Response(len(requests))

    monkeypatch.setattr(httpx,"AsyncClient",Client)
    await service.send(session.id,new_id(),session.revision,"gere o cronômetro",expected_epoch=service.epoch)
    await asyncio.wait_for(service.wait_idle(session.id),6)
    detail = await service.get_detail(session.id)
    assert detail.run.status=="completed"
    assert len(requests)==1
    assert any(tool["name"]=="compose_message" for tool in requests[0]["tools"])
    assert all(tool["name"]!="generate_ui" for tool in requests[0]["tools"])
    widgets=[i for i in detail.items if i.kind=="text" and "koda-ui" in i.text]
    assert len(widgets)==1 and '"tickMs":1000' in widgets[0].text
    if compose_message:
        assert "Pronto.<koda-span " in widgets[0].text
        assert widgets[0].text.count("<koda-span ")==2
        assert not graphics.pending_feedback("fcc:"+session.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("manual_stop",[False,True])
async def test_instant_stalled_model_finishes_even_without_sse_output(code, monkeypatch, manual_stop):
    import httpx
    from contextlib import asynccontextmanager

    service, harness, _directory = code
    monkeypatch.setattr(type(service),"_instant_idle_seconds", 5.0 if manual_stop else 0.12)
    harness.efforts = (*harness.efforts, "instant")
    session = await session_for(code)
    session = await service.update_settings(session.id, session.revision, {"reasoning_effort":"instant"})
    streaming = asyncio.Event()
    closed = asyncio.Event()

    class Response:
        status_code = 200
        async def aiter_lines(self):
            streaming.set()
            while True:
                yield ': keepalive'
                await asyncio.sleep(.015)

    class Client:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        @asynccontextmanager
        async def stream(self,*args,**kwargs):
            try:
                yield Response()
            finally:
                closed.set()

    monkeypatch.setattr(httpx,"AsyncClient",Client)
    run_id=new_id()
    await service.send(session.id,run_id,session.revision,"oi",expected_epoch=service.epoch)
    await asyncio.wait_for(streaming.wait(),1)
    if manual_stop:
        await service.stop(session.id,run_id)
    await asyncio.wait_for(service.wait_idle(session.id),1)
    detail=await service.get_detail(session.id)
    assert closed.is_set()
    assert detail.run.status==("interrupted" if manual_stop else "failed")
    if not manual_stop:
        assert "parou de enviar" in detail.run.error


@pytest.mark.asyncio
@pytest.mark.parametrize("wording",["escreva exatamente isso; ","digita de novo o que eu colei, sem montar a interface: "])
async def test_instant_model_generates_literal_visual_source(code, monkeypatch, wording):
    from contextlib import asynccontextmanager
    import httpx
    import json
    service,harness,_=code
    harness.efforts=(*harness.efforts,"instant")
    session=await session_for(code)
    session=await service.update_settings(session.id,session.revision,{"reasoning_effort":"instant"})
    source='```koda-ui\n<ui id="old">\n{"children":[{"type":"text","text":"Oi"}]}\n</ui>\n```'
    prompt=wording+source
    requests=[]
    class Client:
        def __init__(self,*args,**kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        @asynccontextmanager
        async def stream(self,*args,**kwargs):
            request=kwargs["json"]
            requests.append(request)
            assert request["messages"][-1]["content"]==prompt
            assert "by meaning, not keywords" in request["system"]
            assert "are literal data" in request["system"]
            class Response:
                status_code=200
                async def aiter_lines(self):
                    yield "data: "+json.dumps({"type":"content_block_delta","delta":{"type":"text_delta","text":source}})
                    yield 'data: {"type":"message_stop"}'
            yield Response()
    monkeypatch.setattr(httpx,"AsyncClient",Client)
    await service.send(session.id,new_id(),session.revision,prompt,expected_epoch=service.epoch)
    await asyncio.wait_for(service.wait_idle(session.id),2)
    detail=await service.get_detail(session.id)
    assert len(requests)==1 and detail.run.status=="completed"
    assert [(i.kind,i.text) for i in detail.items if i.kind!="user"]==[("text",source)]


@pytest.mark.asyncio
@pytest.mark.parametrize("fragment", [False, True], ids=["legacy-document", "compact-fragment"])
async def test_instant_chart_and_html_compose_and_edit_without_manual_registration(code, monkeypatch, fragment):
    from contextlib import asynccontextmanager
    from contextlib import closing
    import httpx
    import json
    from free_claude_code import graphics

    service,harness,directory=code
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(directory/"graphics.db"))
    harness.efforts=(*harness.efforts,"instant")
    session=await session_for(code)
    session=await service.update_settings(session.id,session.revision,{"reasoning_effort":"instant"})
    html_start='<style>main{padding:12px}</style><main><h1>Oi' if fragment else '<!DOCTYPE html><html><body><h1>Oi'
    head='{"parts":[{"text":"Resultados: "},{"id":"v1","miniapp":"' + html_start
    html_end='</h1></main>"},' if fragment else '</h1></body></html>"},'
    tail='{"id":"v2","chart":{"type":"bar","title":"A < B","series":[{"name":"Valores","points":[["Jan",3],["Fev",6]]}]}},{"text":" Feito."}]}'
    requests=[]
    parent=None
    def sse(event):
        return "data: "+json.dumps(event)

    class Response:
        status_code=200
        def __init__(self,n):
            self.n=n
        async def aiter_lines(self):
            tool="compose_message" if self.n==1 else "edit_miniapp"
            yield sse({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call_visual","name":tool}})
            if self.n==1:
                yield sse({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":head}})
                detail=await service.get_detail(session.id)
                item=next(i for i in detail.items if i.kind=="text" and "Resultados:" in i.text)
                assert html_start in item.text
                assert item.text.lower().count("<!doctype html>") == 1
                assert not item.complete
                assert not graphics.closed_visual_ids(item.text)
                rest=html_end+tail
            else:
                assert self.n==2
                rest=json.dumps({"ids":["updated"],"handle":parent,"changes":[{"old":">Oi<","new":">Olá<"}]})
            yield sse({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":rest}})
            yield sse({"type":"content_block_stop","index":0})
            yield sse({"type":"message_stop"})

    class Client:
        def __init__(self,*args,**kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        @asynccontextmanager
        async def stream(self,*args,**kwargs):
            requests.append(kwargs["json"])
            assert all(t["name"] not in {"register_ui","register_graphics"} for t in requests[-1]["tools"])
            guidance=requests[-1]["system"]
            assert "STATEFUL NODES" in guidance and "STATIC/FORM ROOT" in guidance
            assert "MANDATORY OUTPUT ORDER" not in guidance
            assert "compose_message" in guidance
            assert "badge(text,expr,color,icon)" in guidance
            assert "ellipse(x,y,rx,ry,strokeWidth?,shadow?)" in guidance
            assert "width and height each 1–2048" in guidance
            assert len(requests)<=2
            yield Response(len(requests))

    monkeypatch.setattr(httpx,"AsyncClient",Client)
    await service.send(session.id,new_id(),session.revision,"gere um miniapp HTML e um gráfico",expected_epoch=service.epoch)
    await asyncio.wait_for(service.wait_idle(session.id),5)
    detail=await service.get_detail(session.id)
    composed=next(i for i in detail.items if i.kind=="text")
    assert composed.complete and "Feito." in composed.text
    assert {kind for kind,_ in graphics.closed_visual_ids(composed.text)}=={"ui","chart"}
    assert 'title="A \\u003c B"' in composed.text and '["Fev",6]' in composed.text
    with closing(graphics._db()) as db:
        parent,=db.execute("select handle from miniapp_versions where scope=?",("fcc:"+session.id,)).fetchone()
    await service.send(session.id,new_id(),detail.session.revision,"troque Oi por Olá",expected_epoch=service.epoch)
    await asyncio.wait_for(service.wait_idle(session.id),5)
    edited=await service.get_detail(session.id)
    assert edited.run.status=="completed" and len(requests)==2
    assert any(i.kind=="text" and '{"revision":true}' in i.text for i in edited.items)
    with closing(graphics._db()) as db:
        versions=db.execute("select parent,source from miniapp_versions where scope=?",("fcc:"+session.id,)).fetchall()
    if fragment:
        old_document = next(source for base, source in versions if base is None)
        assert old_document.lower().count("<!doctype html>") == 1
        assert "<main><h1>Oi</h1></main>" in old_document
        assert old_document.index("main{padding:12px}") < old_document.index("<main>")
        assert (parent, old_document.replace(">Oi<", ">Olá<")) in versions
    else:
        assert (None,"<!DOCTYPE html><html><body><h1>Oi</h1></body></html>") in versions
        assert (parent,"<!DOCTYPE html><html><body><h1>Olá</h1></body></html>") in versions


def test_compose_requires_unique_visual_ids_and_does_not_reissue_quoted_ids(tmp_path, monkeypatch):
    import json
    from free_claude_code import graphics

    ids=["native_one","native_two"]
    original='\x60\x60\x60koda-ui\n<ui id="pasted_old">\n{"children":[{"type":"text","text":"São Paulo"}]}\n</ui>\n\x60\x60\x60'
    ui={"children":[{"type":"text","text":"UI nova"}]}
    arguments={"parts":[{"text":"Antes"},{"id":"v2","widget":ui},{"text":original}]}
    projected=graphics.composed_message_source(ids,json.dumps(arguments),complete=True)
    assert projected.startswith("Antes\n\n\x60\x60\x60koda-ui\n<ui id=\"native_two\">")
    assert projected.endswith(original)
    assert 'id="native_one"' not in projected
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(tmp_path/"graphics.db"))
    receipt=json.loads(graphics.register_ui_projection({"ids":ids}).split(":",1)[1])
    assert "pasted_old" not in receipt["ids"]
    with pytest.raises(ValueError,match="unique id"):
        graphics.composed_message_source(ids,json.dumps({"parts":[{"widget":ui}]}),complete=True)
    with pytest.raises(ValueError,match="unique id"):
        graphics.composed_message_source(ids,json.dumps({"parts":[{"id":"v1","widget":ui},{"id":"v1","widget":ui}]}),complete=True)
    preview=graphics.composed_message_source(ids,'{"parts":[{"id":"v2","widget":{"children":[',complete=False)
    assert '<ui id="native_two">' in preview and not graphics.closed_visual_ids(preview)


def test_compose_projects_a_badge_icon_without_promoting_surrounding_text():
    import json
    from free_claude_code import graphics
    parts=[{"id":"v1","badge":{"text":"Concluído","color":"success","icon":"check-circle"}},
           {"text":" O aplicativo foi atualizado."}]
    source=graphics.composed_message_source(["native_done"],json.dumps({"parts":parts}),complete=True)
    assert 'icon="check-circle"' in source
    assert source.endswith("Concluído</koda-span> O aplicativo foi atualizado.")
    parts[0]["badge"]["icon"]="✅"
    with pytest.raises(ValueError,match="named native badge icon"):
        graphics.composed_message_source(["native_done"],json.dumps({"parts":parts}),complete=True)
