import json
import pathlib
import subprocess
import tempfile

import httpx2
import pytest
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.providers.openai_responses import local_video
from tests.providers.test_openai_responses_transport import (
    _client, _transport, _sse, _completed_response, _text_delta, _completed_event,
)

@pytest.mark.asyncio
@pytest.mark.parametrize("claude", [False,True])
async def test_gateway_native_video_round(claude):
    with tempfile.TemporaryDirectory() as d:
        v=str(pathlib.Path(d)/"test.mp4")
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=red:s=96x64:d=1:r=10","-f","lavfi","-i","sine=frequency=440:duration=1","-c:v","libx264","-c:a","aac","-shortest","-y",v],check=True)
        seen=[]
        item={"type":"function_call","id":"fc_local","call_id":"call_local","name":"video_view","arguments":json.dumps({"source_ref":v,"end":1,"fps":1,"modalities":["frames","audio"]}),"status":"completed"}
        def handler(request):
            body=json.loads(request.content);seen.append(body)
            if len(seen)==1:
                assert {"video_get_metadata","video_view","video_tool_info","video_tool_mock_media"}.issubset({t.get("name") for t in body["tools"]})
                resp=_completed_response();resp["output"]=[]
                events=[{"type":"response.output_item.added","output_index":0,"item":{**item,"arguments":"","status":"in_progress"},"sequence_number":0},
                        {"type":"response.function_call_arguments.delta","item_id":"fc_local","output_index":0,"delta":item["arguments"],"sequence_number":1},
                        {"type":"response.output_item.done","item":item,"output_index":0,"sequence_number":2},
                        {"type":"response.completed","response":resp,"sequence_number":3}]
            else:
                outputs=[x for x in body["input"] if x.get("type")=="function_call_output"]
                assert len(outputs)==1 and outputs[0]["call_id"]=="call_local"
                parts=outputs[0]["output"]
                assert [x["type"] for x in parts]==["input_text","input_text","input_image","input_text","input_audio"], [x["type"] for x in parts]
                meta=json.loads(parts[0]["text"])
                assert meta["frame_count"]==1 and meta["audio_status"]=="present" and meta["timestamp_basis"]=="research_fps_grid"
                assert parts[1]["text"]=="Frame at 0.000000000 seconds."
                assert parts[2]["image_url"].startswith("data:image/png;base64,") and parts[2]["detail"]=="original"
                assert parts[3]["text"].startswith("Audio samples [0, ") and parts[3]["text"].endswith(") at 24000 Hz.")
                assert parts[4]["audio_url"].startswith("data:audio/wav;base64,")
                events=[_text_delta("red with sound"),_completed_event()]
            return httpx2.Response(200,headers={"content-type":"text/event-stream"},text=_sse(*events))
        client=_client(handler)
        transport=_transport(client)
        try:
            if claude:
                req=MessagesRequest(model="gpt-6.3-astra",messages=[{"role":"user","content":"Watch video "+v}])
                stream=transport.stream_messages(req,input_tokens=20,request_id="test",response_model="public",reasoning=DEFAULT_REASONING_POLICY,local_video=True)
            else:
                req=OpenAIResponsesRequest(model="gpt-6.3-astra",input=[{"role":"user","content":"Watch video "+v}])
                stream=transport.stream_responses(req,input_tokens=20,request_id="test",response_model="public",reasoning=DEFAULT_REASONING_POLICY,local_video=True)
            result="".join([x async for x in stream])
            assert "red with sound" in result and "video_view" not in result
            assert len(seen)==2
        finally: await client.close()

def test_source_auth_and_intent(tmp_path):
    v=str(tmp_path/"sample.mp4")
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=blue:s=160x90:d=1:r=10","-c:v","libx264","-y",v],check=True)
    auth=local_video.AuthorizedMedia("Watch "+v)
    meta_parts=local_video.execute("video_get_metadata",{"path":v},auth)
    meta=json.loads(meta_parts[0]["text"])
    assert meta["source_ref"]==str(pathlib.Path(v).resolve()) and meta["width"]==160 and meta["height"]==90
    view_parts=local_video.execute("video_view",{"source_ref":meta["source_ref"],"resolution":90,"fps":1},auth)
    assert view_parts[1]["text"]=="Frame at 0.000000000 seconds."
    assert view_parts[2]["type"]=="input_image" and view_parts[2]["detail"]=="original"
    assert local_video.setup({"input":"Write a Python function"}) is None
    assert local_video.setup({"input":"watch a video","tool_choice":"none"}) is None


def test_persistent_media_definitions():
    reasoning = {"experimental": {"persistent": {"deadline": "24h"}}}
    body = {"model": "gpt-6.3-astra", "input": "watch a video", "reasoning": reasoning}
    configured, definitions, _ = local_video.setup(body)
    assert configured["reasoning"] == reasoning
    assert set(definitions) == {"video_get_metadata", "video_view", "video_tool_info", "video_tool_mock_media"}
    assert "fcc_video_read" not in definitions


def test_fcc_native_launcher_disables_only_legacy_mcp(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from free_claude_code.application.model_catalog import CatalogModel
    from free_claude_code.harnesses.codex import prepare_codex_launch
    from free_claude_code.harnesses.resources import LaunchResources
    monkeypatch.setattr(pathlib.Path, 'home', classmethod(lambda cls: tmp_path))
    (tmp_path / '.fcc').mkdir()
    (tmp_path / '.fcc/local-video-client-key').write_text('test-only')
    for model, url, expected in [('gpt-6.3-astra', 'http://127.0.0.1:8082', True), ('gpt-6.2-sol', 'http://127.0.0.1:8082', False), ('gpt-6.3-astra', 'https://example.com', False)]:
        models = (CatalogModel(model, model, model, True),)
        with ExitStack() as stack:
            launch = prepare_codex_launch(binary_path='codex', proxy_root_url=url, model=model, models=models, base_env={}, args=[], files=LaunchResources(stack))
            assert ('mcp_servers.video_inspector.enabled=false' in launch.command) is expected


def test_native_media_names():
    _, definitions, _ = local_video.setup({"input": "watch a video"})
    assert set(definitions) == {"video_get_metadata", "video_view", "video_tool_info", "video_tool_mock_media"}
    assert local_video.engine_name("video_get_metadata") == "get_metadata"
    assert local_video.engine_name("video_view") == "video_view"
    assert local_video.engine_name("video_tool_info") == "video_tool_info"
    assert local_video.engine_name("video_tool_mock_media") == "video_tool_mock_media"
    for name in ("inspect_file", "sample_video", "consecutive_frames", "import_video", "batch_media", "test_media", "status"):
        assert local_video.engine_name("video_" + name) == name
        assert local_video.engine_name("fcc_video_" + name) == name
    assert local_video.engine_name("video_inspector") == "read_video"


@pytest.mark.asyncio
async def test_native_duplicate_calls_do_not_reexecute(monkeypatch):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter
    client = _client(lambda request: None)
    transport = _transport(client)
    executed=[]; bodies=[]
    args={"source_ref":"/tmp/audio.wav","modalities":["audio"]}
    def fake_execute(name, arguments, auth, **kw):
        executed.append((name,arguments)); return [{"type":"input_text","text":"{\"next_cursor\":null,\"audio_returned\":true}"}]
    async def fake_stream(body, **kw):
        bodies.append(body)
        cap=kw["presenter_factory"](False); cap.success=True
        if len(bodies)<=3:
            name="video_view"
            a=args if len(bodies)==1 else {**args,"start":0.0,"fps":20}
            cap.output=[{"type":"function_call","id":f"fc_{len(bodies)}","call_id":f"call_{len(bodies)}","name":name,"arguments":json.dumps(a)}]
            yield "hidden"
        else:
            assert all(t.get("name") not in {"video_view","video_get_metadata"} for t in body["tools"])
            assert any(t.get("name")=="client_tool" for t in body["tools"])
            assert len([i for i in body["input"] if i.get("type")=="function_call_output"])==3
            assert json.loads(body["input"][-1]["output"][0]["text"])["status"]=="duplicate_skipped"
            yield "final"
    monkeypatch.setattr(local_video,"execute",fake_execute)
    monkeypatch.setattr(transport,"_run_stream_once",fake_stream)
    try:
        result=[x async for x in transport._run_stream({"model":"gpt-6.3-astra","input":"listen to audio","tools":[{"name":"client_tool"}]},local_video=True,request_id="test",presenter_factory=lambda _:NativeResponsesPresenter(public_model="public"))]
        assert result==["final"] and len(executed)==1 and len(bodies)==4
    finally: await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("fails_again", [False,True])
async def test_media_continuation_500_recovers_without_replaying_turn(monkeypatch,fails_again):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter
    from free_claude_code.core.failures import ExecutionFailure,FailureKind
    client=_client(lambda request:None); transport=_transport(client)
    executed=[]; bodies=[]
    args={"source_ref":"/tmp/audio.wav","modalities":["audio"]}
    def fake_execute(name, arguments, auth, *,audio_page_seconds=None):
        executed.append(audio_page_seconds)
        return [{"type":"input_text","text":json.dumps({"next_cursor":"next" if audio_page_seconds else None})},{"type":"input_audio","audio_url":"a"*(13_000_000 if audio_page_seconds is None else 10)}]
    async def fake_stream(body, **kw):
        bodies.append(body);cap=kw["presenter_factory"](False);cap.success=True
        if len(bodies)==1:
            cap.output=[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"video_view","arguments":json.dumps(args)}]
            yield "hidden"
        elif len(bodies)==2:
            raise ExecutionFailure(FailureKind.UPSTREAM,500,"provider error",True)
        else:
            outputs=[i for i in body["input"] if i.get("type")=="function_call_output"]
            assert len(outputs)==1 and outputs[0]["call_id"]=="call_1"
            assert len(outputs[0]["output"][1]["audio_url"])==10
            if fails_again: raise ExecutionFailure(FailureKind.UPSTREAM,500,"provider error again",True)
            yield "final"
    monkeypatch.setattr(local_video,"execute",fake_execute)
    monkeypatch.setattr(transport,"_run_stream_once",fake_stream)
    try:
        stream=transport._run_stream({"model":"gpt-6.3-astra","input":"listen to audio"},local_video=True,request_id="test",presenter_factory=lambda _:NativeResponsesPresenter(public_model="public"))
        if fails_again:
            with pytest.raises(ExecutionFailure) as caught:
                _=[x async for x in stream]
            assert caught.value.status_code==422 and not caught.value.retryable
        else:
            assert [x async for x in stream]==["final"]
        assert executed==[None,300] and len(bodies)==3
    finally: await client.close()


def test_transport_audio_page_preserves_cursor(tmp_path):
    p=str(tmp_path/"audio.wav")
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","sine=frequency=440:duration=8","-y",p],check=True)
    auth=local_video.AuthorizedMedia("audio "+p)
    args={"source_ref":p,"modalities":["audio"]}
    first=local_video.execute("video_view",args,auth,audio_page_seconds=3)
    x=json.loads(first[0]["text"])
    assert x["audio_window_seconds"]==[0,3] and x["next_cursor"] and x["transport_audio_page_seconds"]==3
    assert first[1]["text"]=="Audio samples [0, 72000) at 24000 Hz."
    second=local_video.execute("video_view",dict(args,cursor=x["next_cursor"]),auth,audio_page_seconds=3)
    y=json.loads(second[0]["text"]); assert y["audio_window_seconds"]==[3,6] and y["next_cursor"]
    assert second[1]["text"]=="Audio samples [72000, 144000) at 24000 Hz."
    third=local_video.execute("video_view",dict(args,cursor=y["next_cursor"]),auth)
    z=json.loads(third[0]["text"]); assert z["audio_status"]=="present" and z["next_cursor"] is None
    assert third[1]["text"]=="Audio samples [144000, 192000) at 24000 Hz."


def test_video_view_official_parity_pagination_scaling_and_mock(tmp_path):
    import base64
    v=str(tmp_path/"long.mp4")
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc=duration=15:size=640x360:rate=10","-c:v","libx264","-pix_fmt","yuv420p","-y",v],check=True)
    auth=local_video.AuthorizedMedia("watch "+v)
    # 1. modalities=[] returns metadata only
    meta_only=local_video.execute("video_view",{"source_ref":v,"modalities":[]},auth)
    assert len(meta_only)==1
    m=json.loads(meta_only[0]["text"])
    assert m["frame_count"]==0 and m["audio_status"]=="not_requested" and m["next_cursor"] is None
    assert m["width"]==640 and m["height"]==360
    # 2. 15s @ 1 fps => page 1 has 12 PNG frames (ceil scaling: 112 -> 200x112), page 2 has 3 frames
    p1=local_video.execute("video_view",{"source_ref":v,"fps":1,"resolution":112,"modalities":["frames"]},auth)
    m1=json.loads(p1[0]["text"])
    assert m1["frame_count"]==12 and m1["next_cursor"] and m1["next_cursor"].endswith(".12.0")
    assert p1[1]["text"]=="Frame at 0.000000000 seconds."
    assert p1[2]["detail"]=="original" and p1[2]["image_url"].startswith("data:image/png;base64,")
    raw_png=base64.b64decode(p1[2]["image_url"].split(",",1)[1])
    assert raw_png[:8]==b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(raw_png[16:20],"big")==200 and int.from_bytes(raw_png[20:24],"big")==112
    p2=local_video.execute("video_view",{"source_ref":v,"fps":1,"resolution":112,"modalities":["frames"],"cursor":m1["next_cursor"]},auth)
    m2=json.loads(p2[0]["text"])
    assert m2["frame_count"]==3 and m2["next_cursor"] is None
    assert p2[1]["text"]=="Frame at 12.000000000 seconds."
    # 3. video_tool_mock_media matches official text + 2 PNG + 1 WAV
    mock=local_video.execute("video_tool_mock_media",{},auth)
    assert [x["type"] for x in mock]==["input_text","input_image","input_image","input_audio"]
    assert "Two ordered synthetic video frames" in mock[0]["text"]
    assert mock[1]["detail"]=="original" and mock[1]["image_url"].startswith("data:image/png;base64,")
    assert mock[3]["audio_url"].startswith("data:audio/wav;base64,")
    # 4. video_tool_info
    info=json.loads(local_video.execute("video_tool_info",{},auth)[0]["text"])
    assert info["reachable"] is True and info["audio_sample_rate"]==24000 and info["page_frames"]==12


def test_api_audio_budget_keeps_latest_and_text(monkeypatch):
    def part(n): return {"type":"input_audio","audio_url":"test","decoded":n}
    monkeypatch.setattr(local_video,"decoded_audio_bytes",lambda p:p["decoded"])
    cap=64*1024*1024
    one=1200*48000
    old={"type":"function_call_output","call_id":"old","output":[{"type":"input_text","text":"old metadata"},part(one)]}
    new={"type":"function_call_output","call_id":"new","output":[{"type":"input_text","text":"new metadata"},part(one)]}
    note={"type":"message","role":"assistant","content":[{"type":"output_text","text":"saved findings"}]}
    history=[old,note,new]
    fit,n,unknown=local_video.fit_audio_history(history,{"old","new"},protected_call_ids={"new"})
    assert n==1 and unknown==0 and fit[0]["output"][0]==old["output"][0]
    assert fit[0]["output"][1]["type"]=="input_text" and fit[1]==note and fit[2]==new
    assert history[0]["output"][1]["type"]=="input_audio"
    small={"type":"function_call_output","call_id":"new","output":[part(cap-one)]}
    fit,n,unknown=local_video.fit_audio_history([old,small],{"old","new"},protected_call_ids={"new"})
    assert n==0 and fit==[old,small]
    user={"type":"message","role":"user","content":[part(one)]}
    with pytest.raises(ValueError,match="64 MiB"):
        local_video.fit_audio_history([user,new],{"new"},protected_call_ids={"new"})


def test_official_audio_limits_and_wav_estimate(tmp_path,monkeypatch):
    import base64,io,wave
    b=io.BytesIO()
    with wave.open(b,"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(b"\0"*32000)
    part={"type":"input_audio","audio_url":"data:audio/wav;base64,"+base64.b64encode(b.getvalue()).decode()}
    assert local_video.decoded_audio_bytes(part)==48000
    assert local_video.engine().AUDIO_REQUEST_MAX_DECODED_BYTES==64*1024*1024
    assert local_video.engine().AUDIO_BLOCK_SECONDS==1200
    assert local_video.engine().AUDIO_URL_MAX_CHARS==50*1024*1024


@pytest.mark.asyncio
async def test_native_media_survives_client_tool_round_trip(monkeypatch):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter
    client=_client(lambda request:None); transport=_transport(client)
    executed=[]; requests=[]
    args={"source_ref":"/tmp/audio.wav","modalities":["audio"],"cursor":"page:900"}
    public={"type":"function_call","id":"fc_public","call_id":"call_public","name":"exec_command","arguments":"{}"}
    base=[{"role":"user","content":"listen to audio"}]
    async def sink(*a,**kw):pass
    def fake_execute(name,arguments,auth,**kw):
        executed.append(arguments);return [{"type":"input_text","text":json.dumps({"audio_window_seconds":[900,1200],"next_cursor":"page:1200"})},{"type":"input_audio","audio_url":"synthetic"}]
    async def fake_stream(body,**kw):
        requests.append(body);n=len(requests);cap=kw["presenter_factory"](False);cap.success=True
        if n in (1,3):
            if n==3:
                items=body["input"]; assert [i.get("call_id") for i in items if i.get("type")=="function_call_output"]==["local1","call_public"]
                assert next(i for i in items if i.get("call_id")=="local1" and i.get("type")=="function_call_output")["output"][1]["type"]=="input_audio"
            cap.output=[{"type":"function_call","id":f"fc_local{n}","call_id":f"local{n}","name":"video_view","arguments":json.dumps(args)}];yield "hidden"
        elif n==2:cap.output=[public];yield "public"
        else:
            meta=json.loads(body["input"][-1]["output"][0]["text"]);assert meta["status"]=="duplicate_skipped" and meta["previous_result"]["next_cursor"]=="page:1200";yield "final"
    monkeypatch.setattr(local_video,"execute",fake_execute);monkeypatch.setattr(transport,"_run_stream_once",fake_stream)
    opts={"local_video":True,"presenter_factory":lambda _:NativeResponsesPresenter(public_model="public")}
    try:
        local_video.bind_request_session("r1","history-test",sink,run_id="run1")
        assert [x async for x in transport._run_stream({"model":"gpt-6.3-astra","input":base},request_id="r1",**opts)]==["public"]
        local_video.bind_request_session("r2","history-test",sink,run_id="run1")
        next_input=base+[public,{"type":"function_call_output","call_id":"call_public","output":"saved"},{"role":"user","content":"injected context"}]
        assert [x async for x in transport._run_stream({"model":"gpt-6.3-astra","input":next_input},request_id="r2",**opts)]==["final"]
        assert len(executed)==1
        local_video.bind_request_session("r3","history-test",sink,run_id="run2")
        _,ids,seen=local_video.restore_media_history("r3",next_input);assert ids=={"local1"} and not seen
        local_video.bind_request_session("r4","unrelated-session",sink,run_id="run1")
        assert local_video.restore_media_history("r4",next_input)==(next_input,set(),{})
        assert local_video.restore_media_history("r3",base)==(base,set(),{})
    finally:
        for r in ('r1','r2','r3','r4'):local_video.unbind_request_session(r)
        local_video._MEDIA_HISTORY.pop('history-test',None);await client.close()


def test_uploaded_video_scope_allows_only_the_attached_source(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from free_claude_code.providers.openai_responses import local_video as media
    p=tmp_path/"code-attachments"/"session"/"video.mp4"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"raw")
    recorded=[]
    def call(name,args,**kwargs):
        recorded.append((name,dict(args)))
        return [{"type":"text","text":'{"status":"ok"}'}]
    fake=SimpleNamespace(TOOLS=[
        {"name":"get_metadata","description":"meta","inputSchema":{"type":"object"}},
        {"name":"video_view","description":"view","inputSchema":{"type":"object"}},
    ],call=call)
    monkeypatch.setattr(media,"engine",lambda:fake)
    body={"input":[{"role":"user","content":[{"type":"input_text","text":"Analise."}]}],"model":"gpt-6.3-astra"}
    payload,tools,_=media.setup(body,uploaded_only=True)
    assert list(tools)==["video_view"]
    assert payload["tools"][0]["name"]=="video_view"
    auth=media.AuthorizedMedia("analise",allowed_uploads=[str(p)])
    result=media.execute("video_view",{"source_ref":str(p)},auth)
    assert media.result_metadata(result)["status"]=="ok"
    assert "frame_layout" not in recorded[0][1]
    blocked=media.execute("video_view",{"source_ref":str(p.with_name("other.mp4"))},auth)
    assert "exact video path attached" in blocked[0]["text"]
    assert len(recorded)==1
