import asyncio
import json
from types import SimpleNamespace

from free_claude_code.application.code_sessions.activity import activity_for_item
from free_claude_code.application.code_sessions.models import ItemUpdate
from free_claude_code.runtime.claude_agent import ClaudeAgentConnection


def test_activity_for_browser_tools_returns_portuguese_labels():
    nav = ItemUpdate(
        turn_id="t1",
        item_id="1",
        kind="tool_call",
        title="mcp__playwright__browser_navigate",
        text=json.dumps({"url": "https://www.pixilart.com/draw"}),
        complete=False,
    )
    assert activity_for_item(nav) == "Abrindo pixilart.com"

    click = ItemUpdate(
        turn_id="t1",
        item_id="2",
        kind="tool_call",
        title="mcp__playwright__browser_click",
        text=json.dumps({"element": "Open Image", "target": "e42"}),
        complete=False,
    )
    assert activity_for_item(click) == "Clicando em Open Image"

    takeover = ItemUpdate(
        turn_id="t1",
        item_id="3",
        kind="tool_call",
        title="mcp__playwright__browser_request_takeover",
        text=json.dumps({"reason": "Faça login"}),
        complete=False,
    )
    assert activity_for_item(takeover) == "Aguardando você assumir o controle"


def test_claude_browser_tool_call_transitions_from_incomplete_to_complete_on_result():
    async def exercise():
        events = []

        async def receive(event):
            events.append(event)

        stream = asyncio.StreamReader()
        for message in (
            {
                "type": "tool_call",
                "id": "call_nav",
                "name": "mcp__playwright__browser_navigate",
                "input": {"url": "https://pixilart.com"},
            },
            {
                "type": "tool_result",
                "id": "call_nav",
                "content": "Navigated",
            },
        ):
            stream.feed_data((json.dumps(message) + "\n").encode())
        stream.feed_eof()

        async def wait():
            return 0

        connection = ClaudeAgentConnection(None, "/tmp", receive, {}, "model")
        connection.thread_id = "thread"
        connection._process = SimpleNamespace(stdout=stream, wait=wait)
        await connection._read_response("turn")
        return [event.item for event in events if event.kind == "item"]

    items = asyncio.run(exercise())
    tool_calls = [item for item in items if item.kind == "tool_call"]
    assert len(tool_calls) == 2
    assert tool_calls[0].item_id == "call_nav"
    assert tool_calls[0].complete is False
    assert tool_calls[1].item_id == "call_nav"
    assert tool_calls[1].complete is True
    assert tool_calls[1].title == "mcp__playwright__browser_navigate"


def test_activity_and_lifecycle_for_linux_desktop_tools():
    install = ItemUpdate(
        turn_id="t1",
        item_id="d1",
        kind="tool_call",
        title="mcp__linux-desktop__desktop_install_app",
        text=json.dumps({"packages": ["gimp", "galculator"]}),
        complete=False,
    )
    assert activity_for_item(install) == "Instalando gimp, galculator"

    click = ItemUpdate(
        turn_id="t1",
        item_id="d2",
        kind="tool_call",
        title="mcp__linux-desktop__desktop_click",
        text=json.dumps({"x": 100, "y": 200, "description": "Botão 7"}),
        complete=False,
    )
    assert activity_for_item(click) == "Clicando em Botão 7"

    shot = ItemUpdate(
        turn_id="t1",
        item_id="d3",
        kind="tool_call",
        title="mcp__linux-desktop__desktop_screenshot",
        text=json.dumps({}),
        complete=False,
    )
    assert activity_for_item(shot) == "Observando o aplicativo"

    async def exercise():
        events = []

        async def receive(event):
            events.append(event)

        stream = asyncio.StreamReader()
        for message in (
            {
                "type": "tool_call",
                "id": "call_launch",
                "name": "mcp__linux-desktop__desktop_launch_app",
                "input": {"command": "galculator"},
            },
            {
                "type": "tool_result",
                "id": "call_launch",
                "content": "Launched",
            },
        ):
            stream.feed_data((json.dumps(message) + "\n").encode())
        stream.feed_eof()

        async def wait():
            return 0

        connection = ClaudeAgentConnection(None, "/tmp", receive, {}, "model")
        connection.thread_id = "thread"
        connection._process = SimpleNamespace(stdout=stream, wait=wait)
        await connection._read_response("turn")
        return [event.item for event in events if event.kind == "item"]

    items = asyncio.run(exercise())
    tool_calls = [item for item in items if item.kind == "tool_call"]
    assert len(tool_calls) == 2
    assert tool_calls[0].complete is False
    assert tool_calls[1].complete is True
    assert tool_calls[1].title == "mcp__linux-desktop__desktop_launch_app"
