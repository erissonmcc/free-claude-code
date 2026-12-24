import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from free_claude_code.application.code_sessions.models import CodeUnavailableError, CodeValidationError
from free_claude_code.runtime.claude_agent import ClaudeAgentConnection


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("config", "default"),
        ("ask", "default"),
        ("auto_review", "auto"),
        ("full_access", "bypassPermissions"),
    ],
)
def test_sdk_permission_mode_matches_the_selected_session_mode(mode, expected):
    from free_claude_code.runtime.claude_agent import _sdk_permission_mode

    assert _sdk_permission_mode(mode) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/fast olá", ("olá", True)),
        ("/fast     código\n    continuação", ("    código\n    continuação", True)),
        ("/fast\n\nAttachments:\n/tmp/image.jpg", ("/fast\n\nAttachments:\n/tmp/image.jpg", False)),
        ("/fast olá\n\nAttachments:\n/tmp/image.jpg", ("olá\n\nAttachments:\n/tmp/image.jpg", True)),
        ("/fast", ("/fast", False)),
        ("/fast   ", ("/fast   ", False)),
        ("/fastalgo", ("/fastalgo", False)),
        ("normal", ("normal", False)),
    ],
)
def test_fast_command_only_applies_to_the_current_prompt(text, expected):
    from free_claude_code.runtime.claude_agent import _fast_prompt

    assert _fast_prompt(text) == expected


@pytest.mark.parametrize("fast", [True, False])
def test_worker_passes_thinking_option_only_for_fast_turn(fast, tmp_path):
    from free_claude_code.runtime import claude_agent

    worker = Path(claude_agent.__file__).with_name("claude_agent_worker.cjs")
    script = """
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: async function* ({prompt, options}) {
      const first = await prompt[Symbol.asyncIterator]().next();
      yield {type: 'result', subtype: 'success', result: JSON.stringify({
        prompt: first.value.message.content,
        thinking: options.thinking ?? null,
        tools: options.tools,
        mcpServers: Object.keys(options.mcpServers),
        append: options.systemPrompt.append,
      })};
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    request = {"fast": fast, "prompt": "olá", "sessionId": "session"}
    worker_env = dict(os.environ)
    worker_env["HOME"] = str(tmp_path)
    worker_env.pop("PREFIX", None)
    worker_env.pop("FCC_PLAYWRIGHT_MCP", None)
    worker_env["FCC_CODEX_MCP"] = "0"
    result = subprocess.run(
        ["node", "-e", script, str(worker)],
        input=json.dumps(request) + "\n", text=True, capture_output=True, check=True, timeout=10, env=worker_env,
    )
    messages = [json.loads(line) for line in result.stdout.splitlines()]
    payload = json.loads(next(message["result"] for message in messages if message["type"] == "result"))
    assert 'mcp__progress__update' in payload['append']
    assert 'mcp__projects__create_project' in payload['append']
    assert 'TodoWrite' in payload['append']
    instructions = payload.pop("append")
    assert "For casual greetings, small talk, or trivial messages" in instructions
    assert "briefly tell the user what you intend to do" in instructions
    assert payload == {
        "prompt": "olá",
        "thinking": {"type": "disabled"} if fast else None,
        "tools": {"type": "preset", "preset": "claude_code"},
        "mcpServers": ["progress", "projects"],
    }


def test_send_message_requires_matching_worker_ack():
    async def exercise():
        writes = []
        async def drain():
            pass
        async def receive(event):
            pass
        stream = asyncio.StreamReader()
        async def wait():
            return 0
        connection = ClaudeAgentConnection(None, '/tmp', receive, {}, 'model')
        connection.thread_id = 'session'
        connection._process = SimpleNamespace(returncode=None, stdout=stream, wait=wait,
            stdin=SimpleNamespace(write=writes.append, drain=drain, is_closing=lambda: False))
        reader = asyncio.create_task(connection._read_response('turn'))
        sending = asyncio.create_task(connection.send_message('op-1', 'hello'))
        await asyncio.sleep(0)
        assert json.loads(writes[0]) == {'type': 'user_message', 'operation_id': 'op-1', 'text': 'hello'}
        assert not sending.done()
        stream.feed_data(b'{"type":"message_ack","operation_id":"other"}\n')
        await asyncio.sleep(0)
        assert not sending.done()
        stream.feed_data(b'{"type":"message_ack","operation_id":"op-1"}\n')
        await asyncio.wait_for(sending, 1)
        stream.feed_eof()
        await reader
    asyncio.run(exercise())



def test_concurrent_messages_are_correlated_and_close_releases_pending():
    async def exercise():
        writes = []
        async def drain():
            pass
        async def receive(event):
            pass
        async def wait():
            return 0
        stream = asyncio.StreamReader()
        connection = ClaudeAgentConnection(None, '/tmp', receive, {}, 'model')
        connection.thread_id = 'session'
        connection._process = SimpleNamespace(returncode=0, stdout=stream, wait=wait,
            stdin=SimpleNamespace(write=writes.append, drain=drain, is_closing=lambda: False))
        connection._process.returncode = None
        reader = asyncio.create_task(connection._read_response('turn'))
        first = asyncio.create_task(connection.send_message('first', 'one'))
        second = asyncio.create_task(connection.send_message('second', 'two'))
        await asyncio.sleep(0)
        stream.feed_data(b'{"type":"message_ack","operation_id":"second"}\n')
        await asyncio.wait_for(second, 1)
        assert not first.done()
        stream.feed_eof()
        with pytest.raises(CodeUnavailableError):
            await asyncio.wait_for(first, 1)
        await reader
        assert [json.loads(frame)['operation_id'] for frame in writes] == ['first', 'second']
    asyncio.run(exercise())



def test_close_releases_message_waiting_for_ack():
    async def exercise():
        async def drain():
            pass
        async def wait():
            return 0
        connection = ClaudeAgentConnection(None, '/tmp', None, {}, 'model')
        connection._process = SimpleNamespace(returncode=None, wait=wait,
            terminate=lambda: None, stdin=SimpleNamespace(write=lambda data: None,
            drain=drain, is_closing=lambda: False))
        sending = asyncio.create_task(connection.send_message('op', 'hello'))
        await asyncio.sleep(0)
        await connection.close()
        with pytest.raises(CodeUnavailableError):
            await asyncio.wait_for(sending, 1)
    asyncio.run(exercise())



def test_close_releases_message_blocked_in_drain():
    async def exercise():
        entered = asyncio.Event()
        async def drain():
            entered.set()
            await asyncio.Event().wait()
        async def wait():
            return 0
        connection = ClaudeAgentConnection(None, '/tmp', None, {}, 'model')
        connection._process = SimpleNamespace(returncode=None, wait=wait,
            terminate=lambda: None, stdin=SimpleNamespace(write=lambda data: None,
            drain=drain, is_closing=lambda: False))
        sending = asyncio.create_task(connection.send_message('op', 'hello'))
        await entered.wait()
        await connection.close()
        with pytest.raises(CodeUnavailableError):
            await asyncio.wait_for(sending, 0.2)
    asyncio.run(exercise())



def test_ack_is_read_while_permission_is_pending():
    async def exercise():
        events = []
        async def receive(event):
            events.append(event)
        async def drain():
            pass
        async def wait():
            return 0
        stream = asyncio.StreamReader()
        connection = ClaudeAgentConnection(None, '/tmp', receive, {}, 'model')
        connection.thread_id = 'session'
        connection._process = SimpleNamespace(returncode=None, stdout=stream, wait=wait,
            stdin=SimpleNamespace(write=lambda data: None, drain=drain, is_closing=lambda: False))
        reader = asyncio.create_task(connection._read_response('turn'))
        stream.feed_data(b'{"type":"permission","id":"p","tool":"Bash","input":{}}\n')
        sending = asyncio.create_task(connection.send_message('op', 'hello'))
        await asyncio.sleep(0)
        stream.feed_data(b'{"type":"message_ack","operation_id":"op"}\n')
        await asyncio.wait_for(sending, 1)
        stream.feed_eof()
        await reader
        assert any(event.kind == 'prompt' for event in events)
    asyncio.run(exercise())



def test_send_message_times_out_without_ack(monkeypatch):
    from free_claude_code.runtime import claude_agent
    monkeypatch.setattr(claude_agent, '_MESSAGE_ACK_TIMEOUT', 0.02, raising=False)

    async def exercise():
        writes = []
        async def drain():
            pass
        connection = ClaudeAgentConnection(None, '/tmp', None, {}, 'model')
        connection._process = SimpleNamespace(returncode=None, stdin=SimpleNamespace(
            write=writes.append, drain=drain, is_closing=lambda: False))
        with pytest.raises(TimeoutError):
            await connection.send_message('op-1', 'Olá\nsegunda linha')
        assert [json.loads(frame) for frame in writes] == [
            {'type': 'user_message', 'operation_id': 'op-1', 'text': 'Olá\nsegunda linha'}]

    asyncio.run(exercise())



def test_send_message_rejects_unavailable_worker():
    async def exercise():
        connection = ClaudeAgentConnection(None, '/tmp', None, {}, 'model')
        for process in (None, SimpleNamespace(returncode=0, stdin=None),
                        SimpleNamespace(returncode=None, stdin=None),
                        SimpleNamespace(returncode=None, stdin=SimpleNamespace(is_closing=lambda: True))):
            connection._process = process
            with pytest.raises(CodeUnavailableError):
                await connection.send_message('op-1', 'mensagem')

    asyncio.run(exercise())



def test_worker_streams_input_while_permission_pending_and_exits_with_stdin_open():
    from free_claude_code.runtime import claude_agent

    worker = Path(claude_agent.__file__).with_name('claude_agent_worker.cjs')
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return { createSdkMcpServer: config => config, tool: (name, description, inputSchema, handler) => ({name, description, inputSchema, handler}), query: async function* ({prompt, options}) {
      const it = prompt[Symbol.asyncIterator]();
      const first = await it.next();
      const decision = await options.canUseTool('Bash', {command: 'pwd'});
      const second = await it.next();
      yield {type: 'result', subtype: 'success', result: JSON.stringify({first: first.value, second: second.value, decision})};
      await it.next();
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    async def exercise():
        process = await asyncio.create_subprocess_exec('node', '-e', script, str(worker),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            process.stdin.write((json.dumps({'prompt': 'inicial', 'sessionId': 'session'}) + '\n').encode())
            await process.stdin.drain()
            permission = json.loads(await asyncio.wait_for(process.stdout.readline(), 3))
            assert permission['type'] == 'permission'
            for frame in ({'type': 'user_message', 'operation_id': 'op-1', 'text': 'nova'},
                          {'type': 'permission_response', 'id': permission['id'], 'approved': True, 'input': {'command': 'pwd'}}):
                process.stdin.write((json.dumps(frame) + '\n').encode())
            await process.stdin.drain()
            ack = json.loads(await asyncio.wait_for(process.stdout.readline(), 3))
            assert ack == {'type': 'message_ack', 'operation_id': 'op-1'}
            result = json.loads(await asyncio.wait_for(process.stdout.readline(), 3))
            assert result['type'] == 'result'
            payload = json.loads(result['result'])
            assert payload['first']['message'] == {'role': 'user', 'content': 'inicial'}
            assert payload['second']['message'] == {'role': 'user', 'content': 'nova'}
            assert payload['decision'] == {'behavior': 'allow', 'updatedInput': {'command': 'pwd'}}
            assert await asyncio.wait_for(process.wait(), 3) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    asyncio.run(exercise())



def test_worker_does_not_assume_result_consumed_queued_message():
    from free_claude_code.runtime import claude_agent

    worker = Path(claude_agent.__file__).with_name('claude_agent_worker.cjs')
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return { createSdkMcpServer: config => config, tool: (name, description, inputSchema, handler) => ({name, description, inputSchema, handler}), query: async function* ({prompt, options}) {
      const it = prompt[Symbol.asyncIterator]();
      await it.next();
      await options.canUseTool('Bash', {});
      yield {type: 'result', subtype: 'success'};
      const next = await it.next();
      yield {type: 'assistant', message: {id: 'after', content: [{type: 'text', text: next.value.message.content}]}};
      await it.next();
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    async def exercise():
        process = await asyncio.create_subprocess_exec('node', '-e', script, str(worker),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            process.stdin.write(b'{"prompt":"first","sessionId":"s"}\n')
            await process.stdin.drain()
            permission = json.loads(await asyncio.wait_for(process.stdout.readline(), 3))
            for frame in ({'type': 'user_message', 'operation_id': 'op-1', 'text': 'not yet consumed'},
                          {'type': 'permission_response', 'id': permission['id'], 'approved': True, 'input': {}}):
                process.stdin.write((json.dumps(frame) + '\n').encode())
            await process.stdin.drain()
            assert json.loads(await asyncio.wait_for(process.stdout.readline(), 3)) == {'type': 'message_ack', 'operation_id': 'op-1'}
            assert json.loads(await asyncio.wait_for(process.stdout.readline(), 3))['type'] == 'result'
            text = json.loads(await asyncio.wait_for(process.stdout.readline(), 3))
            assert text['type'] == 'text'
            assert text['text'] == 'not yet consumed'
            assert await asyncio.wait_for(process.wait(), 3) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    asyncio.run(exercise())



def test_tool_call_and_result_have_distinct_transcript_identities():
    async def exercise():
        events = []

        async def receive(event):
            events.append(event)

        stream = asyncio.StreamReader()
        for message in (
            {"type": "tool_call", "id": "call_1", "name": "Bash", "input": {"command": "ls"}},
            {"type": "tool_result", "id": "call_1", "content": "file.txt"},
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
    assert [item.kind for item in items] == ["tool_call", "tool_result"]
    assert items[0].item_id != items[1].item_id


def test_large_image_tool_result_finishes_turn():
    async def exercise():
        events = []

        async def receive(event):
            events.append(event)

        stream = asyncio.StreamReader()
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "a" * 460000}}
        for message in (
            {"type": "tool_result", "id": "call_1", "content": [image]},
            {"type": "result", "subtype": "success"},
        ):
            stream.feed_data((json.dumps(message) + "\n").encode())
        stream.feed_eof()

        async def wait():
            return 0

        connection = ClaudeAgentConnection(None, "/tmp", receive, {}, "model")
        connection.thread_id = "thread"
        connection._process = SimpleNamespace(stdout=stream, wait=wait, returncode=0)
        await connection._read_response("turn")
        return events

    events = asyncio.run(exercise())
    assert any(event.kind == "turn_completed" and event.status == "completed" for event in events)
    item = next(event.item for event in events if event.kind == "item")
    assert "a" * 1000 not in item.text
    assert item.raw == {"is_error": False, "has_image": True}


def test_worker_failure_emits_terminal_failed_turn():
    async def exercise():
        events = []

        async def receive(event):
            events.append(event)

        stream = asyncio.StreamReader()
        stream.feed_data(b'{"type":"error","message":"worker failed"}\n')
        stream.feed_eof()

        async def wait():
            return 1

        connection = ClaudeAgentConnection(None, "/tmp", receive, {}, "model")
        connection.thread_id = "thread"
        connection._process = SimpleNamespace(stdout=stream, wait=wait, returncode=1)
        await connection._read_response("turn")
        return events

    events = asyncio.run(exercise())
    assert any(event.kind == "turn_completed" and event.status == "failed" for event in events)


def test_text_snapshots_update_one_entry_before_completion():
    async def exercise():
        events = []

        async def receive(event):
            events.append(event)

        stream = asyncio.StreamReader()
        for text, complete in (("Ol", False), ("Olá", False), ("Olá!", True)):
            stream.feed_data((json.dumps({"type": "text", "id": "text:message:0", "text": text, "complete": complete}) + "\n").encode())
        stream.feed_eof()

        async def wait():
            return 0

        connection = ClaudeAgentConnection(None, "/tmp", receive, {}, "model")
        connection.thread_id = "thread"
        connection._process = SimpleNamespace(stdout=stream, wait=wait)
        await connection._read_response("turn")
        return [event.item for event in events if event.kind == "item"]

    items = asyncio.run(exercise())
    assert len({item.item_id for item in items}) == 1
    assert [item.complete for item in items] == [False, False, True]
    assert [item.text for item in items] == ["Ol", "Olá", "Olá!"]


def test_clarifying_question_requires_and_forwards_selected_answer():
    async def exercise():
        events = []
        received = asyncio.Event()
        writes = []

        async def receive(event):
            events.append(event)
            received.set()

        async def drain():
            pass

        connection = ClaudeAgentConnection(None, "/tmp", receive, {}, "model")
        connection.thread_id = "thread"
        connection._process = SimpleNamespace(stdin=SimpleNamespace(write=writes.append, drain=drain))
        question = {"question": "Qual opção?", "header": "Escolha", "multiSelect": False,
                    "options": [{"label": "Sim"}, {"label": "Não"}]}
        task = asyncio.create_task(connection._emit_permission("turn", {
            "id": "permission-1", "tool": "AskUserQuestion", "input": {"questions": [question]},
        }))
        await received.wait()
        request_id = events[0].prompt.request_id
        with pytest.raises(CodeValidationError):
            connection.prepare_answer(request_id, {"approved": True})
        answer = connection.prepare_answer(request_id, {
            "approved": True, "answers": {"Qual opção?": "Não"},
        })
        await connection.respond(request_id, answer)
        await task
        return json.loads(writes[0])

    wire = asyncio.run(exercise())
    assert wire["approved"] is True
    assert wire["input"]["answers"] == {"Qual opção?": "Não"}
    assert wire["input"]["questions"][0]["question"] == "Qual opção?"


def test_worker_forwards_sdk_authored_tool_and_subagent_summaries():
    from free_claude_code.runtime import claude_agent
    worker = Path(claude_agent.__file__).with_name("claude_agent_worker.cjs")
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: async function* ({options}) {
      yield {type: 'tool_use_summary', summary: 'Claude verificou a animação', preceding_tool_use_ids: ['tool-1']};
      yield {type: 'system', subtype: 'task_progress', summary: 'Claude refinou o layout', task_id: 'task-1', description: 'layout'};
      yield {type: 'system', subtype: 'task_progress', task_id: 'task-1', description: 'layout'};
      yield {type: 'result', subtype: 'success', result: 'ok'};
      if (!options.agentProgressSummaries) throw new Error('agentProgressSummaries must be enabled');
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    env = dict(os.environ)
    env.pop('PREFIX', None)
    env.pop('FCC_PLAYWRIGHT_MCP', None)
    result = subprocess.run(['node', '-e', script, str(worker)], input=json.dumps({
        'prompt': 'Teste', 'sessionId': 'session', 'model': 'test'
    }) + '\n', text=True, capture_output=True, timeout=10, env=env, check=True)
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    assert [(entry['phase'], entry['summary']) for entry in frames if entry['type'] == 'sdk_progress'] == [
        ('summary', 'Claude verificou a animação'), ('summary', 'Claude refinou o layout')]


def test_worker_interrupts_active_sdk_query_and_continues_in_same_work():
    """Steering interrupts the old response without closing the SDK stream."""
    from free_claude_code.runtime import claude_agent
    worker = Path(claude_agent.__file__).with_name('claude_agent_worker.cjs')
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: function({prompt}) {
      const iterator = prompt[Symbol.asyncIterator]();
      let wake;
      const interrupted = new Promise(resolve => {wake = resolve;});
      async function* stream() {
        const first = await iterator.next();
        yield {type:'assistant', message:{content:[{type:'text',text:'Começando: '+first.value.message.content}]}};
        await interrupted;
        yield {type:'result', subtype:'interrupted', result:'anterior interrompida'};
        const second = await iterator.next();
        yield {type:'assistant', message:{content:[{type:'text',text:'Nova instrução: '+second.value.message.content}]}};
        yield {type:'result', subtype:'success', result:'concluído'};
      }
      const query = stream();
      query.interrupt = async () => wake();
      return query;
    }};
  }
  return original.call(this,name,...args);
};
require(process.argv[1]);
"""
    async def exercise():
        process = await asyncio.create_subprocess_exec(
            'node', '-e', script, str(worker), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            process.stdin.write(b'{"prompt":"Crie o projeto","sessionId":"session"}\n')
            await process.stdin.drain()
            first = json.loads(await asyncio.wait_for(process.stdout.readline(), 5))
            assert first['type'] == 'text' and 'Crie o projeto' in first['text']
            process.stdin.write(b'{"type":"user_message","operation_id":"steer-1","text":"Pare e ajuste a cor"}\n')
            await process.stdin.drain()
            output=[]
            while True:
                frame=json.loads(await asyncio.wait_for(process.stdout.readline(), 5))
                output.append(frame)
                if frame['type']=='result':break
            assert [v['type'] for v in output].count('message_ack') == 1
            assert [v['type'] for v in output].count('result') == 1
            assert output[-1]['result'] == 'concluído'
            assert any(v['type']=='text' and 'Pare e ajuste a cor' in v['text'] for v in output)
            assert not any(v['type']=='interrupt_warning' for v in output)
            assert await asyncio.wait_for(process.wait(), 4) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    asyncio.run(exercise())



def test_sdk_worker_stderr_cannot_block_live_messages():
    """The SDK may emit many diagnostics: stderr must drain in parallel."""
    async def exercise():
        process = await asyncio.create_subprocess_exec(
            'node', '-e', "process.stderr.write('x'.repeat(524288));process.stdout.write('ready\\n')",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        connection = ClaudeAgentConnection(None, '/tmp', None, {}, 'model')
        reader = asyncio.create_task(connection._drain_worker_stderr(process.stderr))
        try:
            assert await asyncio.wait_for(process.stdout.readline(), 5) == b'ready\n'
            assert await asyncio.wait_for(process.wait(), 5) == 0
            await asyncio.wait_for(reader, 5)
            assert connection._stderr_bytes == 524288
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
            if not reader.done():
                reader.cancel()
    asyncio.run(exercise())



def test_worker_forwards_sdk_compaction_lifecycle():
    """Real SDK status and boundary produce start/end without duplicate labels."""
    from free_claude_code.runtime import claude_agent
    worker = Path(claude_agent.__file__).with_name('claude_agent_worker.cjs')
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: async function* () {
      yield {type:'system',subtype:'status',status:'requesting'};
      yield {type:'system',subtype:'status',status:'compacting'};
      yield {type:'system',subtype:'status',status:'compacting'};
      yield {type:'system',subtype:'compact_boundary',compact_metadata:{trigger:'auto',pre_tokens:120000}};
      yield {type:'system',subtype:'status',status:'requesting'};
      yield {type:'system',subtype:'status',status:'compacting'};
      yield {type:'system',subtype:'status',status:null};
      yield {type:'result',subtype:'success',result:'ok'};
    }};
  }
  return original.call(this,name,...args);
};
require(process.argv[1]);
"""
    result = subprocess.run(['node', '-e', script, str(worker)],
        input=json.dumps({'prompt':'Resuma','sessionId':'session','model':'test'})+'\n',
        text=True,capture_output=True,timeout=10,check=True)
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    assert [frame['compacting'] for frame in frames if frame['type']=='sdk_compaction'] == [True,False,True,False]


def test_worker_forwards_real_sdk_tool_lifecycle_not_tool_input_description():
    """The live SDK stream drives the indicator before any generated summary exists."""
    from free_claude_code.runtime import claude_agent
    worker = Path(claude_agent.__file__).with_name('claude_agent_worker.cjs')
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: async function* ({options}) {
      await options.mcpServers.progress.tools[0].handler({label: 'Inspecionando testes de Markdown em streaming'});
      if (!options.includePartialMessages) throw new Error('partial SDK streaming disabled');
      yield {type:'stream_event',event:{type:'content_block_start',content_block:{type:'tool_use',id:'tool-1',name:'Bash'}}};
      yield {type:'assistant',message:{content:[{type:'tool_use',id:'tool-1',name:'Bash',input:{
        command:'mkdir project',description:'Criar a pasta do novo projeto'}}]}};
      yield {type:'tool_progress',tool_use_id:'tool-1',tool_name:'Bash',elapsed_time_seconds:30,heartbeat:true};
      yield {type:'user',message:{content:[{type:'tool_result',tool_use_id:'tool-1',content:'done'}]}};
      yield {type:'tool_use_summary',summary:'Conferindo as alterações feitas',preceding_tool_use_ids:['tool-1']};
      yield {type:'result',subtype:'success',result:'ok'};
    }};
  }
  return original.call(this,name,...args);
};
require(process.argv[1]);
"""
    result = subprocess.run(['node','-e',script,str(worker)],input=json.dumps({
        'prompt':'Criar pasta','sessionId':'session','model':'test'})+'\n',
        text=True,capture_output=True,timeout=10,check=True)
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    states = [(frame['phase'],frame['summary'],frame.get('heartbeat'))
        for frame in frames if frame['type']=='sdk_progress']
    assert states == [('tool','Inspecionando testes de Markdown em streaming',None), ('summary','Conferindo as alterações feitas',None)]
    assert all('Criar a pasta do novo projeto' not in summary for _,summary,_ in states)
    assert [frame['type'] for frame in frames].count('tool_call') == 1
    assert [frame['type'] for frame in frames].count('tool_result') == 1


def test_sdk_worker_owns_separate_process_group_and_reaps_cli_children():
    """Stopping the SDK bridge must also stop the CLI child it started."""
    import signal
    from free_claude_code.runtime.claude_agent import _terminate_sdk_process_group

    async def exercise():
        # Spawn a disposable worker with a child that inherits its group.
        # No real Claude credentials, server or user transcript involved.
        script = """
const cp = require('node:child_process');
const child = cp.spawn('sleep', ['120'], {stdio:'ignore'});
process.stdout.write(String(child.pid) + '\\n');
setInterval(()=>{},1000);
"""
        worker = await asyncio.create_subprocess_exec(
            'node', '-e', script, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
        child_pid = 0
        try:
            child_pid = int((await asyncio.wait_for(worker.stdout.readline(), 5)).strip())
            assert os.getpgid(worker.pid) == worker.pid
            assert os.getpgid(child_pid) == worker.pid
            _terminate_sdk_process_group(worker)
            await asyncio.wait_for(worker.wait(), 5)
            await asyncio.sleep(.05)
            # Android/Linux may retain terminated children briefly as zombies.
            try:
                child_state = Path(f'/proc/{child_pid}/stat').read_text().split(') ')[1][0]
            except FileNotFoundError:
                child_state = 'gone'
            assert child_state in {'Z', 'X', 'gone'}
        finally:
            if worker.returncode is None:
                _terminate_sdk_process_group(worker)
                await worker.wait()
            if child_pid:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    asyncio.run(exercise())



def test_worker_reaper_falls_back_to_standard_termination_for_fake_process():
    from free_claude_code.runtime.claude_agent import _terminate_sdk_process_group
    called = []
    fake = SimpleNamespace(returncode=None, terminate=lambda: called.append('term'))
    _terminate_sdk_process_group(fake)
    assert called == ['term']


def test_turn_completes_even_when_detached_background_child_inherits_stdio():
    import signal
    import sys

    async def exercise():
        events = []

        async def receive(event):
            events.append(event)

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            (
                "import json, subprocess, sys; "
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                "print(json.dumps({'type': 'text', 'id': 't1', 'text': str(child.pid), 'complete': True}), flush=True); "
                "print(json.dumps({'type': 'result', 'subtype': 'success', 'result': 'ok'}), flush=True)"
            ),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        connection = ClaudeAgentConnection(object(), ".", receive, {}, "claude-sonnet-4-5")
        connection._process = proc
        connection._stderr_reader = asyncio.create_task(connection._drain_worker_stderr(proc.stderr))
        child_pid = 0
        try:
            await asyncio.wait_for(connection._read_response("turn-bg"), timeout=4.0)
            text_events = [e for e in events if e.kind == "item" and e.item is not None and e.item.kind == "text"]
            assert text_events
            child_pid = int(text_events[0].item.text.strip())
            os.kill(child_pid, 0)
            completed = [e for e in events if e.kind == "turn_completed"]
            assert len(completed) == 1
            assert completed[0].status == "completed"
            await connection.close()
            os.kill(child_pid, 0)
        finally:
            await connection.close()
            if child_pid:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    asyncio.run(exercise())


def test_worker_waits_for_active_tool_result_before_interrupting_for_steering():
    """Steering during a running tool must wait for tool_result before calling interrupt()."""
    from free_claude_code.runtime import claude_agent

    worker = Path(claude_agent.__file__).with_name('claude_agent_worker.cjs')
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: function({prompt}) {
      const iterator = prompt[Symbol.asyncIterator]();
      let toolDone = false;
      let interruptedBeforeToolResult = false;
      let wakeInterrupt;
      const interrupted = new Promise(resolve => {wakeInterrupt = resolve;});
      async function* stream() {
        await iterator.next();
        yield {type:'assistant', message:{content:[{type:'tool_use', id:'tool-1', name:'Bash', input:{command:'echo ok'}}]}};
        await new Promise(resolve => setTimeout(resolve, 120));
        toolDone = true;
        yield {type:'user', message:{content:[{type:'tool_result', tool_use_id:'tool-1', content:'ok', is_error:false}]}};
        await interrupted;
        yield {type:'result', subtype:'interrupted', result:'stopped after tool'};
        const second = await iterator.next();
        yield {type:'assistant', message:{content:[{type:'text', text: (interruptedBeforeToolResult ? 'EARLY:' : 'CLEAN:') + second.value.message.content}]}};
        yield {type:'result', subtype:'success', result:'done'};
      }
      const q = stream();
      q.interrupt = async () => {
        if (!toolDone) interruptedBeforeToolResult = true;
        wakeInterrupt();
      };
      return q;
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    async def exercise():
        process = await asyncio.create_subprocess_exec(
            'node', '-e', script, str(worker),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            process.stdin.write(b'{"prompt":"Rode o comando","sessionId":"session"}\n')
            await process.stdin.drain()
            first = json.loads(await asyncio.wait_for(process.stdout.readline(), 5))
            assert first['type'] == 'tool_call' and first['id'] == 'tool-1'
            process.stdin.write(b'{"type":"user_message","operation_id":"steer-tool","text":"Agora pare e faca outra coisa"}\n')
            await process.stdin.drain()
            output = []
            while True:
                frame = json.loads(await asyncio.wait_for(process.stdout.readline(), 5))
                output.append(frame)
                if frame['type'] == 'result':
                    break
            types = [f['type'] for f in output]
            assert 'message_ack' in types
            assert 'tool_result' in types
            assert types.index('tool_result') < types.index('text')
            assert any(f['type'] == 'text' and f['text'] == 'CLEAN:Agora pare e faca outra coisa' for f in output)
            assert await asyncio.wait_for(process.wait(), 4) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    asyncio.run(exercise())


def test_worker_steering_survives_eager_sdk_prompt_pump():
    """Real Agent SDK continuously pumps prompt() in the background; steering must not leak before interrupt result."""
    from free_claude_code.runtime import claude_agent

    worker = Path(claude_agent.__file__).with_name('claude_agent_worker.cjs')
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: function({prompt}) {
      const inbox = [];
      let wakeInbox;
      let toolDone = false;
      let leakedBeforeResult = false;
      let resultEmitted = false;
      let wakeInterrupt;
      const interrupted = new Promise(resolve => {wakeInterrupt = resolve;});
      (async () => {
        for await (const msg of prompt) {
          if (inbox.length >= 1 && !resultEmitted) leakedBeforeResult = true;
          inbox.push(msg);
          if (wakeInbox) { wakeInbox(); wakeInbox = undefined; }
        }
      })();
      const nextMsg = async () => {
        while (!inbox.length) await new Promise(resolve => { wakeInbox = resolve; });
        return inbox.shift();
      };
      async function* stream() {
        await nextMsg();
        yield {type:'assistant', message:{content:[{type:'tool_use', id:'tool-eager', name:'Bash', input:{command:'ls'}}]}};
        await new Promise(resolve => setTimeout(resolve, 120));
        toolDone = true;
        yield {type:'user', message:{content:[{type:'tool_result', tool_use_id:'tool-eager', content:'ok', is_error:false}]}};
        await interrupted;
        resultEmitted = true;
        yield {type:'result', subtype:'error_during_execution', result:''};
        const second = await nextMsg();
        yield {type:'assistant', message:{content:[{type:'text', text: (leakedBeforeResult ? 'LEAKED:' : 'SAFE:') + second.message.content}]}};
        yield {type:'result', subtype:'success', result:'ok'};
      }
      const q = stream();
      q.interrupt = async () => {
        if (!toolDone) leakedBeforeResult = true;
        wakeInterrupt();
      };
      return q;
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    async def exercise():
        process = await asyncio.create_subprocess_exec(
            'node', '-e', script, str(worker),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            process.stdin.write(b'{"prompt":"continue","sessionId":"session"}\n')
            await process.stdin.drain()
            first = json.loads(await asyncio.wait_for(process.stdout.readline(), 5))
            assert first['type'] == 'tool_call' and first['id'] == 'tool-eager'
            process.stdin.write(b'{"type":"user_message","operation_id":"steer-eager","text":"hi"}\n')
            await process.stdin.drain()
            output = []
            while True:
                frame = json.loads(await asyncio.wait_for(process.stdout.readline(), 5))
                output.append(frame)
                if frame['type'] == 'result':
                    break
            assert any(f['type'] == 'text' and f['text'] == 'SAFE:hi' for f in output)
            assert output[-1]['subtype'] == 'success'
            assert await asyncio.wait_for(process.wait(), 4) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    asyncio.run(exercise())


def test_worker_inlines_image_attachments_as_multimodal_blocks(tmp_path):
    """Image paths in Attachments: are sent directly as base64 image blocks in the user message."""
    import base64
    from free_claude_code.runtime import claude_agent

    img_bytes = b"\x89PNG\r\n\x1a\nfake-png-data"
    img_path = tmp_path / "screenshot.png"
    img_path.write_bytes(img_bytes)
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("hello")

    worker = Path(claude_agent.__file__).with_name("claude_agent_worker.cjs")
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler}), query: async function* ({prompt}) {
      const first = await prompt[Symbol.asyncIterator]().next();
      yield {type: 'result', subtype: 'success', result: JSON.stringify(first.value.message.content)};
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    prompt_text = f"Veja isso\n\nAttachments:\n{img_path}\n{txt_path}"
    result = subprocess.run(
        ["node", "-e", script, str(worker)],
        input=json.dumps({"prompt": prompt_text, "sessionId": "session"}) + "\n",
        text=True, capture_output=True, timeout=10, check=True,
    )
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    content = json.loads(frames[-1]["result"])
    assert isinstance(content, list)
    assert content[0]["type"] == "image"
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[0]["source"]["data"] == base64.b64encode(img_bytes).decode()
    assert content[1]["type"] == "text"
    assert "Veja isso" in content[1]["text"]
    assert str(txt_path) in content[1]["text"]
    assert str(img_path) not in content[1]["text"]


def test_worker_reports_provider_limit_when_sdk_ends_with_success(tmp_path):
    from free_claude_code.runtime import claude_agent

    worker = Path(claude_agent.__file__).with_name("claude_agent_worker.cjs")
    script = r"""
const Module = require('node:module');
const original = Module._load;
Module._load = function(name, ...args) {
  if (name.endsWith('@anthropic-ai/claude-agent-sdk') || name.includes('/@anthropic-ai/claude-agent-sdk/')) {
    return {createSdkMcpServer: config => config, tool: () => ({}), query: async function* ({prompt}) {
      await prompt[Symbol.asyncIterator]().next();
      yield {type: 'assistant', error: 'rate_limit', message: {model: '<synthetic>', content: [
        {type: 'text', text: 'API Error: Request rejected (429)\nCategory: usage_limit_reached\n\nUpstream error:\nraw provider data'}
      ]}};
      yield {type: 'result', subtype: 'success', result: ''};
    }};
  }
  return original.call(this, name, ...args);
};
require(process.argv[1]);
"""
    result = subprocess.run(
        ["node", "-e", script, str(worker)],
        input=json.dumps({"prompt": "oi", "sessionId": "session"}) + "\n",
        text=True, capture_output=True, timeout=10, check=True,
        env={**os.environ, "HOME": str(tmp_path), "FCC_CODEX_MCP": "0"},
    )
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    assert frames[-1] == {
        "type": "error",
        "message": "API Error: Request rejected (429)\nCategory: usage_limit_reached",
    }
    assert not any(frame["type"] == "text" for frame in frames)
