import json
import pytest
from free_claude_code import graphics as g

PAGE='<!DOCTYPE html><html><head><style>button{color:red}</style></head><body><button>Play</button><script>let speed=5;</script></body></html>'
def receipt(raw): return json.loads(raw.split(":",1)[1])
def call(name,args,out,run="r1",seq=1):
    return dict(kind="tool_call",title=name,text=json.dumps(args),detail=out,run_id=run,sequence=seq,complete=True)
def message(cid,body,run="r1",seq=2):
    return dict(kind="text",run_id=run,sequence=seq,complete=True,text='~~~koda-ui\n<ui id="'+cid+'">\n'+body+'\n</ui>\n~~~')
def versions(scope):
    with g.closing(g._db()) as db:
        return db.execute("SELECT handle,id,source,parent FROM miniapp_versions WHERE scope=? ORDER BY rowid",(scope,)).fetchall()
@pytest.fixture
def original(tmp_path,monkeypatch):
    monkeypatch.setenv("KODA_GRAPHICS_DB",str(tmp_path/"graphics.db"))
    args={"ids":["snake"]}
    out=g.register_ui(args)
    items=[call("register_ui",args,out),message("snake",PAGE)]
    g.finalize_missing("s","r1",items)
    assert len(versions("s"))==1
    return versions("s")[0][0],items

def test_edits_preserve_old_versions_and_chain(original):
    handle,items=original
    args={"handle":handle,"ids":["snake_v2"],"changes":[{"old":"color:red","new":"color:blue"},{"old":"speed=5","new":"speed=7"}]}
    out=g.edit_miniapp(args,"s")
    assert len(versions("s"))==1
    updated=PAGE.replace("color:red","color:blue").replace("speed=5","speed=7")
    assert receipt(out)["revision"]["source"]==updated
    edit_items=[call("edit_miniapp",args,out,"r2"),message("snake_v2",'{"revision":true}',"r2")]
    g.finalize_missing("s","r2",edit_items)
    g.finalize_missing("s","r2",edit_items)
    old,new=versions("s")
    assert old[2]==PAGE and new[2]==updated and new[3]==handle
    assert json.loads(g.read_miniapp({"handle":old[0]}))["source"]==PAGE
    assert json.loads(g.read_miniapp({"handle":new[0]}))["source"]==updated
    assert new[0] in g.miniapp_context("s") and handle in g.miniapp_context("s")
    assert not g.miniapp_context("other")
    next_args={"handle":new[0],"ids":["snake_v3"],"changes":[{"old":"speed=7","new":"speed=9"}]}
    next_out=g.edit_miniapp(next_args)
    g.finalize_missing("s","r3",[call("edit_miniapp",next_args,next_out,"r3"),message("snake_v3",'{"revision":true}',"r3")])
    assert [r[1] for r in versions("s")]==["snake","snake_v2","snake_v3"]
    g.discard_run_feedback("s",["r3"])
    assert len(versions("s"))==2

def test_invalid_or_ambiguous_patch_is_atomic(original):
    handle,_=original
    for old in ("missing","button"):
        with pytest.raises(ValueError):
            g.edit_miniapp({"handle":handle,"ids":["new"],"changes":[{"old":"speed=5","new":"speed=6"},{"old":old,"new":"x"}]},"s")
    with pytest.raises(ValueError):
        g.read_miniapp({"handle":handle},"other")
    with pytest.raises(ValueError):
        g.edit_miniapp({"handle":handle,"ids":["new"],"changes":[{"old":"speed=5","new":"speed=6"}]},"other")
    assert versions("s")[0][2]==PAGE and len(versions("s"))==1
    with g.closing(g._db()) as db:
        assert db.execute("SELECT COUNT(*) FROM miniapp_pending_edits").fetchone()[0]==0

def test_wrong_scope_and_unemitted_edits_are_not_indexed(original):
    handle,_=original
    args={"handle":handle,"ids":["new"],"changes":[{"old":"speed=5","new":"speed=6"}]}
    out=g.edit_miniapp(args)
    items=[call("edit_miniapp",args,out,"r2"),message("new",'{"revision":true}',"r2")]
    g.finalize_missing("other","r2",items)
    assert not versions("other")
    g.bind_receipts("s",items[:1])
    assert len(versions("s"))==1
    g.bind_receipts("s",items)
    assert len(versions("s"))==2

def test_only_registered_closed_html_is_indexed(original):
    _,_=original
    args={"ids":["fake"]}
    out=g.register_ui(args)
    msg=message("fake",PAGE,"r2")
    g.bind_receipts("s",[msg])
    g.bind_receipts("s",[call("register_ui",args,out,"r2",seq=3),msg])
    assert len(versions("s"))==1
    g.bind_receipts("s",[call("register_ui",args,out,"r2"),dict(msg,text=msg["text"][:-3])])
    assert len(versions("s"))==1
