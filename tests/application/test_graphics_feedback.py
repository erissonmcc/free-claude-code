import json
from free_claude_code import graphics as g

def test_feedback_auto_delivery_is_scoped_and_idempotent(tmp_path,monkeypatch):
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(tmp_path/"graphics.db"))
    receipt=g.register_graphics({"ids":["chart_001"]})
    token=json.loads(receipt.split(":",1)[1])["token"]
    event={"event":"chart_rendered","chartId":"chart_001","success":True,"type":"bar","width":800,"height":400,"renderTime":42}
    call=dict(kind="tool_call",title="register_graphics",text='{"ids":["chart_001"]}',native_item_id="call",run_id="run",sequence=1,complete=True)
    result=dict(kind="tool_result",text=receipt,native_item_id="result:call",run_id="run",sequence=2,complete=True)
    g.bind_receipts("fcc:session",[call,result])
    assert g.pending_feedback("fcc:session")==[]
    g.record_feedback(token,event)
    assert g.pending_feedback("fcc:other")==[]
    assert g.pending_feedback("fcc:session","other-run")==[]
    rows=g.pending_feedback("fcc:session","run")
    assert len(rows)==1 and json.loads(rows[0][2])==event
    assert g.is_internal_feedback(g.feedback_context(rows,continuation=True))
    assert token not in g.feedback_context(rows)
    g.acknowledge_feedback("fcc:session",rows)
    assert g.pending_feedback("fcc:session")==[]
    g.record_feedback(token,event)
    assert g.pending_feedback("fcc:session")==[]

def test_rejects_unrelated_or_failed_registration(tmp_path,monkeypatch):
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(tmp_path/"graphics.db"))
    receipt=g.register_graphics({"ids":["x"]})
    token=json.loads(receipt.split(":",1)[1])["token"]
    event={"event":"chart_rendered","chartId":"x","success":False,"type":"bar","width":0,"height":0,"renderTime":0}
    g.record_feedback(token,event)
    call=dict(kind="tool_call",title="mcp__koda_graphics__register_graphics",text='{"ids":["x"]}',native_item_id="call",run_id="r",sequence=1,complete=True)
    result=dict(kind="tool_result",text=receipt,native_item_id="result:wrong",run_id="r",sequence=2,complete=True)
    g.bind_receipts("wrong",[call,result])
    g.bind_receipts("failed",[call,dict(result,native_item_id="result:call",raw={"is_error":True})])
    assert g.pending_feedback("wrong")==g.pending_feedback("failed")==[]
    g.bind_receipts("right",[dict(call,detail=json.dumps({"content":[{"type":"text","text":receipt}]}))])
    rows=g.pending_feedback("right")
    assert len(rows)==1
    g.acknowledge_feedback("right",rows)
    g.record_feedback(token,dict(event,success=True,width=800,height=400))
    assert len(g.pending_feedback("right"))==1

def test_unused_ids_and_duplicate_registration_report_only_real_failures(tmp_path,monkeypatch):
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(tmp_path/"graphics.db"))
    one=g.register_graphics({"ids":["used","absent"]})
    two=g.register_graphics({"ids":["used"]})
    def registration(receipt,ids,seq):
        return dict(kind="tool_call",title="register_graphics",text=json.dumps({"ids":ids}),detail=receipt,run_id="r",sequence=seq,complete=True)
    items=[registration(one,["used","absent"],1),registration(two,["used"],2),dict(kind="text",run_id="r",sequence=3,text='```graphics\n<chart type="bar" id="used">\n</chart>\n```')]
    g.finalize_missing("s","r",items)
    rows=g.pending_feedback("s","r")
    assert len(rows)==2
    assert {json.loads(r[2])["error"] for r in rows}=={"Registered chart ID was not emitted.","Duplicate chart registration in this response."}
    assert g.feedback({"token":json.loads(one.split(":",1)[1])["token"]})["events"][0]["status"]=="pending"
    # Regeneration may reuse the run ID, so old receipts must be revoked.
    g.discard_run_feedback("s",["r"])
    assert g.pending_feedback("s")==[]
    fresh=g.register_graphics({"ids":["used"]})
    g.bind_receipts("s",[registration(fresh,["used"],4)])
    assert g.feedback({"token":json.loads(fresh.split(":",1)[1])["token"]})["events"][0]["status"]=="pending"
    assert list(g.graphics_blocks('````markdown\n```graphics\n<chart id="x">\n```\n````'))==[]

def test_ui_receipts_are_typed_and_delivered_automatically(tmp_path,monkeypatch):
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(tmp_path/"graphics.db"))
    receipt=g.register_ui({"ids":["calc"]})
    token=json.loads(receipt.split(":",1)[1])["token"]
    call=dict(kind="tool_call",title="register_ui",text='{"ids":["calc"]}',detail=receipt,run_id="r",sequence=1,complete=True)
    msg=dict(kind="text",run_id="r",sequence=2,text='```koda-ui\n<ui id="calc">\n{}\n</ui>\n```')
    g.finalize_missing("scope","r",[call,msg])
    assert g.pending_feedback("scope")==[]
    event=dict(event="ui_rendered",uiId="calc",success=True,type="interactive",width=300,height=200,renderTime=30)
    g.record_feedback(token,event)
    rows=g.pending_feedback("scope","r")
    assert json.loads(rows[0][2])==event
    assert g.pending_feedback("other")==[]
    import pytest
    with pytest.raises(ValueError):
        g.record_feedback(token,dict(event="chart_rendered",chartId="calc",success=True,type="bar",width=300,height=200,renderTime=30))
    g.acknowledge_feedback("scope",rows)
    assert not g.pending_feedback("scope")

def test_inline_ui_is_recognized_and_fenced_examples_are_not(tmp_path,monkeypatch):
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(tmp_path/"graphics.db"))
    receipt=g.register_ui({"ids":["span"]})
    call=dict(kind="tool_call",title="register_ui",text='{"ids":["span"]}',detail=receipt,run_id="r",sequence=1,complete=True)
    span='<koda-span id="span" background="#176B3A">Disponível</koda-span>'
    assert list(g.graphics_blocks("Estado: "+span,"ui"))==["span"]
    assert list(g.graphics_blocks("`"+span+"`","ui"))==[]
    assert list(g.graphics_blocks("```html\n"+span+"\n```","ui"))==[]
    g.finalize_missing("scope","r",[call,dict(kind="text",run_id="r",sequence=2,text="Estado: "+span)])
    assert not g.pending_feedback("scope")


def test_assistant_context_preserves_user_messages_and_ordered_tool_pairs():
    import json
    from free_claude_code import graphics as g
    event={"event":"ui_rendered","uiId":"clock","success":False}
    hidden=g.feedback_context([("x","clock",json.dumps(event))],continuation=True)
    prompt={"role":"user","content":"gere o cronômetro"}
    tool={"role":"assistant","content":[{"type":"tool_use","id":"reg","name":"register_ui"}]}
    result={"role":"user","content":[{"type":"tool_result","tool_use_id":"reg","content":"result"}]}
    trusted={"role":"user","content":hidden}
    output=g.assistant_context_messages([prompt,tool,result,trusted],trusted_steers=[hidden.strip()])
    assert output[0]["role"]=="assistant" and hidden.strip() in output[0]["content"]
    assert output[1:]==[prompt,tool,result]
    assert g.assistant_context_messages([prompt,trusted])==[prompt,trusted]
    assert g.split_graphics_prefix(hidden+prompt["content"])[1]==prompt["content"]
    assert g.split_graphics_prefix("Pergunta real: "+hidden)[0]==[]


def test_ui_patch_preserves_id_children_and_prose_and_rejects_non_parameters():
    import pytest
    from free_claude_code import graphics as g
    text='Intro.\n```koda-ui\n<ui id="clock">\n{"children":[{"type":"row","border":1,"children":[{"type":"text","text":"00:00"}]}]}\n</ui>\n```\nFinal.'
    patched=g.patch_native_ui_parameter(text,{"id":"clock","path":["children",0,"border"],"action":"remove"})
    assert patched==text.replace(',"border":1','')
    with pytest.raises(ValueError):
        g.patch_native_ui_parameter(text,{"id":"clock","path":["children",0,"children"],"action":"remove"})
    with pytest.raises(ValueError):
        g.patch_native_ui_parameter(text,{"id":"different","path":["children",0,"border"],"action":"remove"})
    assert "row allows children, gap, padding, background, radius, height, align, distribution" in g.UI_GUIDANCE
