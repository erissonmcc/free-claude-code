import asyncio
import json

import httpx2
import pytest

from free_claude_code import graphics
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from free_claude_code.providers.openai_responses import local_video, local_visual
from tests.providers.test_openai_responses_transport import _client, _transport, _sse, _completed_response


def call(name, raw, id="v"):
    return dict(type="function_call", name=name, id="fc_"+id, call_id="call_"+id, arguments=raw, status="completed")


def stream(items):
    events=[]
    for index,item in enumerate(items):
        def push(kind, **kwargs):
            events.append(dict(type=kind, output_index=index, sequence_number=len(events), **kwargs))
        initial = dict(item, status="in_progress")
        if item["type"]=="function_call":
            initial["arguments"]=""
        push("response.output_item.added", item=initial)
        if item["type"]=="function_call":
            push("response.function_call_arguments.delta",item_id=item["id"],delta=item["arguments"])
        push("response.output_item.done",item=item)
    events.append(dict(type="response.completed",sequence_number=len(events),response={**_completed_response(),"output":items}))
    return events


def request(**kw):
    return OpenAIResponsesRequest(model="gpt-6.3-astra", input=[dict(role="user",content="Show a chart")], **kw)


async def collect(client, req_id, *, req=None, authorized=True):
    frames=_transport(client).stream_responses(req or request(),input_tokens=20,request_id=req_id,
        response_model="koda-work",reasoning=DEFAULT_REASONING_POLICY,local_video=authorized)
    return "".join([s async for s in frames])


def bind(req_id, sink, *, run="run1"):
    async def no_tool(*args, **kw):
        pytest.fail("compose must not be published as ordinary tool activity")
    local_video.bind_request_session(req_id, "session", no_tool, run_id=run, on_visual=sink, visual_generation="generation1")


@pytest.mark.asyncio
@pytest.mark.parametrize("part", [
    {"id":"v1","markup":'<badge color="success">OK</badge>'},
    {"id":"v1","miniapp":"<style>button{color:teal}</style><button>Jogar</button>"},
    {"id":"v1","chart":{"type":"bar","series":[{"points":[["Jan",20]]}]}},
])
@pytest.mark.parametrize("with_shell", [False,True])
async def test_compose_one_inference_only_final_is_published(part,with_shell):
    raw=json.dumps({"parts":[{"text":"Start "},part,{"text":" end."}]})
    visual=call("compose_message",raw)
    shell=call("shell_command","{}","s")
    reasoning={"type":"reasoning","id":"rs_a","summary":[]}
    items=[reasoning,visual,*([shell] if with_shell else [])]
    trace=[]; calls=[]
    ids=[f"native_test_{n}" for n in range(16)]
    async def sink(session,run,owner,raw,*,status):
        assert (session,run)==("session","run1")
        trace.append((owner,status,graphics.composed_message_source(ids,raw,complete=status=="completed")))
    class Live(httpx2.AsyncByteStream):
        async def __aiter__(self):
            for e in stream(items):
                if e["type"]=="response.output_item.done" and e.get("item")==visual:
                    assert trace == [], "no preview or receipt may be published while generating"
                yield _sse(e).encode()
    def handler(req):
        body=json.loads(req.content);calls.append(body)
        assert next(t for t in body["tools"] if t.get("name")=="compose_message")["parameters"]==graphics.COMPOSE_MESSAGE_SCHEMA
        assert "Use compose_message" in body["instructions"] and "read_miniapp for" not in body["instructions"]
        assert any(t.get("name")=="shell_command" for t in body["tools"])
        return httpx2.Response(200,headers={"content-type":"text/event-stream"},stream=Live())
    client=_client(handler); bind("q-work",sink)
    if "miniapp" in part:
        html = part["miniapp"]
        local_visual.record_preview(("session","run1","generation1"), {"html":html}, preview_parts(html))
    try:
        shell_def=dict(type="function",name="shell_command",parameters={"type":"object","properties":{}})
        result=await collect(client,"q-work",req=request(tools=[shell_def]))
        assert len(calls)==1 and "compose_message" not in result and "fc_v" not in result
        assert "rs_a" in result and "response.completed" in result and '"usage"' in result
        assert ("fc_s" in result) == with_shell
        assert [row[1] for row in trace]==["completed"]
        assert "Start " in trace[-1][2] and " end." in trace[-1][2]
        assert local_video.request_visual_sink("q-work") is None
        if with_shell:
            shell_events=[json.loads(row[6:]) for row in result.splitlines() if row.startswith("data: ") and '"fc_s"' in row]
            assert all(row.get("output_index",1)==1 for row in shell_events)
    finally:
        local_video.unbind_request_session("q-work")
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("authorized,sink,run",[(False,True,"r"),(True,False,"r"),(True,True,None)])
async def test_not_offered_without_scoped_authorized_callback(authorized,sink,run):
    async def no_visual(*args,**kwargs): pytest.fail("unexpected sink")
    def handler(req):
        assert not any(t.get("name")=="compose_message" for t in json.loads(req.content).get("tools",[]))
        return httpx2.Response(200,headers={"content-type":"text/event-stream"},text=_sse(*stream([])))
    client=_client(handler)
    if sink: bind("x-work",no_visual,run=run)
    try:
        assert "response.completed" in await collect(client,"x-work",authorized=authorized)
    finally: local_video.unbind_request_session("x-work"); await client.close()


@pytest.mark.asyncio
async def test_bad_visual_is_aborted_and_repaired_once():
    good=json.dumps({"parts":[{"id":"v1","markup":"<badge>OK</badge>"}]})
    bad='{"parts":[{"id":"v1","markup":"<badge>incomplete'
    calls=[]; trace=[]
    async def sink(session,run,owner,raw,*,status):
        trace.append((owner,status))
        if status=="completed": graphics.composed_message_source(graphics.COMPOSE_VISUAL_IDS,raw,complete=True)
    def handler(req):
        body=json.loads(req.content); calls.append(body)
        if len(calls)==2:
            assert "Koda did not display" in body["input"][-1]["output"]
        item=call("compose_message",bad if len(calls)==1 else good)
        return httpx2.Response(200,headers={"content-type":"text/event-stream"},text=_sse(*stream([item])))
    client=_client(handler);bind("bad-visual",sink)
    try:
        assert "response.completed" in await collect(client,"bad-visual")
        assert len(calls)==2
        assert [x[1] for x in trace]==["completed"]
    finally: await client.close()


def test_preserves_caller_tool_name_and_choice():
    for body in [{"tools":[{"name":"compose_message","type":"function","parameters":{}}]}, {"tool_choice":"none"}]:
        assert local_visual.setup(body)==(body,False)


def preview_parts(html):
    return [{"type":"input_text","text":json.dumps({"ok":True,"digest":local_visual.digest(html),"error":None})},
            {"type":"input_image","image_url":"data:image/png;base64,aGk="}]


@pytest.mark.asyncio
async def test_private_rehearsal_screenshot_only_to_model_and_final_only_after_inspection(monkeypatch):
    html="<style></style><button>Jogar</button>"
    draft_args=json.dumps({"html":html})
    final_args=json.dumps({"parts":[{"id":"v1","miniapp":html}]})
    inspections=[]; calls=[]; visible=[]
    async def fake_browser(args):
        inspections.append(args)
        return preview_parts(args["html"])
    monkeypatch.setattr(local_visual.work_preview,"execute",fake_browser)
    async def sink(session,run,owner,raw,*,status): visible.append((status,raw))
    def handler(req):
        body=json.loads(req.content); calls.append(body)
        assert visible==[]
        if len(calls)==1:
            # Jumping straight to publish must not work.
            return httpx2.Response(200,headers={"content-type":"text/event-stream"},
                                   text=_sse(*stream([call("compose_message",final_args,"early")])))
        if len(calls)==2:
            assert "preview_miniapp" in body["input"][-1]["output"]
            return httpx2.Response(200,headers={"content-type":"text/event-stream"},
                                   text=_sse(*stream([call("preview_miniapp",draft_args,"private")])))
        assert len(calls)==3 and body["input"][-1]["output"]==preview_parts(html)
        return httpx2.Response(200,headers={"content-type":"text/event-stream"},
                               text=_sse(*stream([call("compose_message",final_args,"approved")])))
    client=_client(handler);bind("workflow-private",sink,run="private-run")
    try:
        result=await collect(client,"workflow-private")
        assert "response.completed" in result and "<button>" not in result and "aGk=" not in result
        assert "preview_miniapp" not in result and "compose_message" not in result
        assert inspections==[{"html":html}] and visible==[("completed",final_args)]
    finally: await client.close()


def test_preview_digest_is_scoped_and_requires_real_screen():
    html="<b>approved</b>"
    raw=lambda source: json.dumps({"parts":[{"id":"v1","miniapp":source}]})
    scope=("owner-test","run-A","attempt1"); other=("owner-test","run-B","attempt1")
    assert not local_visual.record_preview(scope,{"html":html},preview_parts(html)[:1])
    assert not local_visual.record_preview(scope,{"html":html},preview_parts("different"))
    assert local_visual.record_preview(scope,{"html":html},preview_parts(html))
    local_visual.verify_miniapps(raw(html),scope)
    for changed,where in [(html,other),(html,("another-owner","run-A","attempt1")),(html,("owner-test","run-A","regenerated")),(html+"!",scope)]:
        with pytest.raises(ValueError,match="exact final HTML"): local_visual.verify_miniapps(raw(changed),where)

def test_unidentified_argument_deltas_never_escape_on_cancellation():
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter
    cap=local_visual.VisualCapture(NativeResponsesPresenter(public_model="work"), None)
    anonymous={"type":"response.function_call_arguments.delta","item_id":"unknown","output_index":4,"delta":"private draft"}
    assert tuple(cap.feed(anonymous["type"],anonymous))==()
    item=call("compose_message","")
    assert tuple(cap.feed("response.output_item.added",{"output_index":0,"item":item}))==()
    delta={**anonymous,"item_id":item["id"],"output_index":0}
    assert tuple(cap.feed(delta["type"],delta))==()
    stopped=list(cap.feed("response.incomplete",{"type":"response.incomplete","response":{**_completed_response(),"output":[item]}}))
    assert "response.incomplete" in "".join(stopped) and "private draft" not in "".join(stopped)
    assert not cap.success

@pytest.mark.asyncio
async def test_publication_key_stable_on_redelivery_but_not_regeneration():
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter
    keys=[]
    async def sink(key, raw, *, status):
        keys.append(key)
    compose=call("compose_message",json.dumps({"parts":[{"id":"v1","markup":"<badge>OK</badge>"}]}))
    for generation in ["a","a","b"]:
        cap=local_visual.VisualCapture(NativeResponsesPresenter(public_model="work"),sink)
        await cap.finish(compose,("session","run",generation))
    assert keys[0]==keys[1]!=keys[2]
