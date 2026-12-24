import json

from free_claude_code.application.code_sessions.cli_history import _event, _Log


def test_cli_tools_use_koda_structured_inputs_and_output():
    log = _Log()
    for offset, item in enumerate([
        dict(type="CommandExecution", command=["/usr/bin/bash", "-lc", "cat a.txt"],
             cwd="file:///work/my%20folder", aggregated_output="ok", exit_code=0),
        dict(type="McpToolCall", server="docs", tool="lookup", arguments={"q": "api"},
             result={"content": [{"text": "found"}]}),
        dict(type="FileChange", changes={"/work/a": {"type": "update", "unified_diff": "+abc"}}),
        dict(type="WebSearch", action={"type": "open_page", "url": "https://example.org"}),
        dict(type="ImageView", path="file:///work/a.png"),
    ]):
        _event(log, "session", dict(type="item_completed", turn_id="turn", item=item), 10, offset)
    assert [i.title for i in log.items] == ["Bash", "mcp__docs__lookup", "Edit", "WebFetch", "Read"]
    bash, mcp, edit, web, image = log.items
    assert json.loads(bash.text) == {"command": "cat a.txt", "cwd": "/work/my folder"}
    assert bash.detail == "ok\nExit code: 0"
    assert json.loads(mcp.text) == {"q": "api"}
    assert "found" in mcp.detail
    assert json.loads(edit.text)["file_path"] == "/work/a"
    assert "+abc" in edit.detail
    assert json.loads(web.text)["url"] == "https://example.org"
    assert json.loads(image.text)["file_path"] == "/work/a.png"
    from free_claude_code.api.code_sessions_routes import _item_payload
    assert _item_payload(image)["tool_image_view"] is True
    assert "tool_image_view" not in _item_payload(bash)


def test_cli_turn_order_survives_sliding_window(tmp_path, monkeypatch):
    from free_claude_code.application.code_sessions import cli_history
    from free_claude_code.application.code_sessions.models import CodeSession
    path = tmp_path / "history.jsonl"
    session = CodeSession(id="s", model="m", cwd=str(tmp_path))
    monkeypatch.setattr(cli_history, "discover", lambda *_: [(session, path)])

    def append(turn, count):
        with path.open("a") as output:
            for i in range(count):
                event = dict(type="item_completed", turn_id=turn,
                             item=dict(type="AgentMessage", content=[dict(text=str(i))]))
                print(json.dumps(dict(type="event_msg", timestamp="2026-01-01T00:00:00Z", payload=event)), file=output)
        return cli_history.read(session, None)[1]

    first = append("first", 1)[0]
    second = append("second", 200)[0]
    assert first.ordinal < second.ordinal < 0
    assert append("third", 1)[0].ordinal == second.ordinal


def test_only_interrupted_fcc_turn_can_be_ignored(tmp_path, monkeypatch):
    from free_claude_code.application.code_sessions import cli_history
    from free_claude_code.application.code_sessions.models import CodeSession

    path = tmp_path / "history.jsonl"
    session = CodeSession(id="s", model="m", cwd=str(tmp_path))
    monkeypatch.setattr(cli_history, "discover", lambda *_: [(session, path)])

    def append(kind, turn):
        with path.open("a") as output:
            print(json.dumps(dict(type="event_msg", timestamp="2026-01-01T00:00:00Z",
                                  payload=dict(type=kind, turn_id=turn))), file=output)

    append("task_started", "fcc")
    assert not cli_history.read(session, None, interrupted_turn="fcc")[2]
    assert cli_history.read(session, None)[2]
    append("task_started", "external")
    append("turn_aborted", "fcc")
    assert cli_history.read(session, None, interrupted_turn="fcc")[2]
    append("task_complete", "external")
    assert not cli_history.read(session, None)[2]
    append("task_started", None)
    assert cli_history.read(session, None, interrupted_turn="fcc")[2]
