"""Turn admission through the actual Koda HTTP routes, using only fixtures."""
import asyncio
import time
from unittest.mock import AsyncMock

import pytest
from free_claude_code.application.code_sessions import CodeService
from free_claude_code.application.code_sessions import service as mod
from free_claude_code.runtime.code_sessions_sqlite import SQLiteCodeStore
from tests.api.test_code_sessions_routes import code_api, create_session
from tests.application.test_quota_resume import exhaust, new_id, fake_harness
from tests.code_sessions_support import close_code_database


@pytest.fixture(autouse=True)
def no_title(monkeypatch):
    monkeypatch.setattr(CodeService, "_generate_ai_title", AsyncMock())
    monkeypatch.setattr(mod, "_NEW_TURN_QUOTA_POLL_SECONDS", .01)


def use_openai(harness):
    harness.model = "openai/test"
    harness.configurations = {harness.model: "capabilities-1"}
    harness.context_windows = {harness.model: None}


@pytest.mark.asyncio
async def test_offer_is_not_consent_schedule_from_http_is_idempotent(code_api):
    client, service, harness, _, _ = code_api
    use_openai(harness)
    reset = int(time.time()*1000) + 60000
    check = service._new_turn_quota = AsyncMock(return_value=(True, reset))
    session = await create_session(code_api)
    url = "/admin/api/code/sessions/" + session["id"]
    run_id = new_id()
    up = await client.post(url+"/attachments", files={"file": ("info.txt", b"test", "text/plain")})
    assert up.status_code == 201
    payload = {"expected_revision":session["revision"], "expected_epoch":service.epoch, "text":"Minha mensagem",
               "operation_id":run_id, "attachment_ids":[up.json()["attachment_id"]]}
    send = await client.post(url+"/turns",json=payload)
    assert send.status_code == 202
    offer = send.json()
    assert offer["error_details"]["fcc_new_turn_quota"] == "offered"
    assert offer["error_details"]["fcc_quota_reset_at_ms"] == reset
    assert offer["active_work_ms"] == 0 and offer["active_work_started_at"] is None
    assert (await client.post(url+"/turns",json=payload)).json() == offer
    assert (await client.get(url)).json()["run"]["error_details"] == offer["error_details"]
    assert not harness.connections and check.await_count == 1
    auto = url+"/runs/"+run_id+"/quota-auto-start"
    # Unknown is not permission to start; multiple taps enroll one worker.
    check.return_value = (None, None)
    replies = await asyncio.gather(client.post(auto), client.post(auto))
    assert all(r.status_code == 200 and r.json()["error_details"]["fcc_new_turn_quota"] == "scheduled" for r in replies)
    await asyncio.sleep(.03)
    assert not harness.connections
    check.return_value = (False,None)
    await asyncio.wait_for(harness.started.wait(),2)
    connection = harness.connections[0]
    assert len(connection.inputs)==1 and "Minha mensagem" in connection.inputs[0][1]
    assert up.json()["attachment_id"] in connection.inputs[0][1]
    assert (await client.post(auto)).status_code == 200
    await connection.finish("turn-1")
    assert [i["text"] for i in (await client.get(url)).json()["items"] if i["kind"]=="user"] == ["Minha mensagem"]


@pytest.mark.parametrize("schedule",[False,True])
@pytest.mark.asyncio
async def test_new_turn_restart_never_confers_consent(database_factory,tmp_path,schedule):
    harness = fake_harness()
    check = AsyncMock(return_value=(True,None))
    def svc():
        return CodeService(SQLiteCodeStore(database_factory(tmp_path/"db",tmp_path/"lock")),harness,new_turn_quota=check)
    first = svc()
    await first.start()
    try:
        sess=await first.create_session(new_id(),str(tmp_path))
        run=await first.send(sess.id,new_id(),sess.revision,"Exemplo",expected_epoch=first.epoch)
        if schedule: await first.schedule_quota_start(sess.id,run.id)
    finally:
        await first.close()
        await close_code_database(first)
    check.reset_mock()
    check.return_value=(False,None)
    second=svc()
    await second.start()
    try:
        if schedule:
            await asyncio.wait_for(harness.started.wait(),2)
            assert len(harness.connections)==1 and harness.connections[0].inputs[0][1]=="Exemplo"
            await harness.connections[0].finish("turn-1")
        else:
            await asyncio.sleep(.05)
            assert not harness.connections and not check.called
            stopped=await second.stop(sess.id,run.id)
            assert stopped.status=="interrupted"
            assert (await second.schedule_quota_start(sess.id,run.id)).status=="interrupted"
            assert not harness.connections
    finally:
        await second.close()
        await close_code_database(second)


@pytest.mark.asyncio
async def test_cancel_scheduled_no_resend_even_after_available(code_api):
    client, service, harness, _, _=code_api
    use_openai(harness)
    check=service._new_turn_quota=AsyncMock(return_value=(True,None))
    session=await create_session(code_api)
    url="/admin/api/code/sessions/"+session["id"]
    rid=new_id()
    await client.post(url+"/turns",json={"operation_id":rid,"text":"oi","expected_epoch":service.epoch,"expected_revision":session["revision"]})
    await client.post(url+"/runs/"+rid+"/quota-auto-start")
    assert (await client.post(url+"/stop",json={"operation_id":rid})).json()["status"]=="interrupted"
    check.return_value=(False,None)
    await asyncio.sleep(.04)
    assert not harness.connections


@pytest.mark.parametrize("blocked,expected", [(True,"offered"),(False,"failed"),(None,"failed")])
@pytest.mark.asyncio
async def test_native_first_429_requires_evidence_and_consent(code_api,blocked,expected):
    client,service,harness,_,_=code_api
    use_openai(harness)
    service._quota_resume_delay=AsyncMock(return_value=None)
    check=service._new_turn_quota=AsyncMock(return_value=(None,None))
    sess=await create_session(code_api)
    run=await service.send(sess["id"],new_id(),sess["revision"],"Comando",expected_epoch=service.epoch)
    await asyncio.wait_for(harness.started.wait(),2)
    conn=harness.connections[0]
    check.return_value=(blocked,None)
    await exhaust(conn)
    detail=(await service.get_detail(sess["id"])).run
    assert detail.error_details.get("fcc_new_turn_quota",detail.status)==expected
    if blocked:
        assert detail.active_work_ms==0 and detail.active_work_started_at is None
        assert len(conn.inputs)==1
        check.return_value=(False,None)
        await service.schedule_quota_start(sess["id"],run.id)
        await asyncio.wait_for(harness.wait_inputs(2),2)
        assert conn.inputs[-1][1]==""
        await conn.finish("turn-2")


@pytest.mark.asyncio
async def test_genuine_mid_turn_quota_never_offers_button(code_api,monkeypatch):
    _,service,harness,_,_=code_api
    use_openai(harness)
    monkeypatch.setattr(mod,"_QUOTA_RESUME_INITIAL_DELAY",0)
    service._quota_resume_delay=AsyncMock(return_value=None)
    check=service._new_turn_quota=AsyncMock(return_value=(False,None))
    sess=await create_session(code_api)
    await service.send(sess["id"],new_id(),sess["revision"],"Trabalhar",expected_epoch=service.epoch)
    await asyncio.wait_for(harness.started.wait(),2)
    conn=harness.connections[0]
    await conn.text("turn-1","work","Já trabalhei",complete=True)
    await exhaust(conn)
    await asyncio.wait_for(harness.wait_inputs(2),2)
    assert check.await_count==1 and conn.inputs[-1][1]==""
    await conn.finish("turn-2")


@pytest.mark.asyncio
async def test_enrolled_can_refresh_expired_access_without_guessing_reset(code_api):
    _, service, harness, _, _ = code_api
    use_openai(harness)
    check = service._new_turn_quota = AsyncMock(return_value=(True, None))
    # This older refresh-capable verifier explicitly reports None only for confirmed availability.
    verified = service._quota_resume_delay = AsyncMock(side_effect=[60.0, None])
    sess = await create_session(code_api)
    run = await service.send(sess["id"], new_id(), sess["revision"], "Depois da cota", expected_epoch=service.epoch)
    assert not verified.called
    check.return_value = (None, None)
    await service.schedule_quota_start(sess["id"], run.id)
    await asyncio.wait_for(harness.started.wait(), 2)
    assert verified.await_count == 2
    assert len(harness.connections[0].inputs) == 1
    await harness.connections[0].finish("turn-1")


@pytest.mark.asyncio
async def test_instant_first_packet_rejected_then_delivered_once(code_api, monkeypatch):
    import httpx
    from contextlib import asynccontextmanager
    _, service, harness, _, _ = code_api
    use_openai(harness)
    harness.efforts = (*harness.efforts, "instant")
    check = service._new_turn_quota = AsyncMock(side_effect=[(None,None),(True,None),(False,None)])
    sess = await create_session(code_api)
    selected = await service.update_settings(sess["id"],sess["revision"],{"reasoning_effort":"instant"})
    statuses=iter([429,200])
    calls=[]
    class Response:
        def __init__(self,status): self.status_code=status
        async def aread(self): return b'{"error":{"type":"usage_limit_reached"}}'
        async def aiter_lines(self):
            yield 'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Pronto"}}'
            yield 'data: {"type":"message_stop"}'
    class Client:
        def __init__(self,*a,**kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*a): pass
        @asynccontextmanager
        async def stream(self,*a,**kw):
            calls.append(kw["json"]["messages"][-1]["content"])
            yield Response(next(statuses))
    monkeypatch.setattr(httpx,"AsyncClient",Client)
    run=await service.send(selected.id,new_id(),selected.revision,"Só uma vez",expected_epoch=service.epoch)
    async with asyncio.timeout(3):
        while (await service.get_detail(selected.id)).run.error_details.get("fcc_new_turn_quota") != "offered":
            await asyncio.sleep(.01)
    assert calls == ["Só uma vez"] and check.await_count == 2
    await service.schedule_quota_start(selected.id,run.id)
    await asyncio.wait_for(service.wait_idle(selected.id),3)
    detail=await service.get_detail(selected.id)
    assert detail.run.status == "completed" and detail.run.id == run.id
    assert calls == ["Só uma vez","Só uma vez"]  # first attempt rejected before any output.
    assert [i.text for i in detail.items if i.kind == "text"] == ["Pronto"]
