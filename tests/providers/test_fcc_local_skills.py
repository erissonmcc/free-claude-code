import json

import httpx2
import pytest

from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from free_claude_code.providers.openai_responses import local_skills, local_video
from tests.providers.test_openai_responses_transport import (
    _client, _completed_event, _completed_response, _sse, _text_delta, _transport,
)


def write_skill(root, name, body, metadata=""):
    folder = root / ".agents/skills" / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Workflow\n{metadata}---\n{body}\n",
        encoding="utf-8",
    )


def test_catalog_and_read_only_policy(tmp_path):
    write_skill(tmp_path, "project-design", "<HARD-GATE>Wait for approval.</HARD-GATE>")
    write_skill(tmp_path, "hidden-fixture", "private", "disable-model-invocation: true\n")
    write_skill(tmp_path, "fork-fixture", "fork", "context: fork\n")
    (_, defs) = local_skills.setup({"input": "Design new UI"}, tmp_path)
    assert "project-design" in defs["Skill"]["description"]
    assert "hidden-fixture" not in defs["Skill"]["description"]
    for bad in ("../project-design", "hidden-fixture", "fork-fixture"):
        assert local_skills.execute("Skill", {"skill": bad}, tmp_path)[1] == "failed"
    text = local_skills.execute("Skill", {"skill": "project-design"}, tmp_path)[0][0]["text"]
    assert "<HARD-GATE>Wait for approval.</HARD-GATE>" in text
    assert "end the turn" in text
    assert local_skills.setup({"tool_choice": "none"})[1] == {}
    assert local_skills.setup({"tools": [{"name": "Skill"}]})[1] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled,batch", [(True, False), (True, True), (False, False)])
async def test_gateway_native_skill_round(tmp_path, enabled, batch):
    write_skill(tmp_path, "local-brainstorming", "<HARD-GATE>Show the design and wait.</HARD-GATE>")
    write_skill(tmp_path, "local-memory", "Record decisions.")
    args = {"skills": ["local-memory", "local-brainstorming"]} if batch else {"skill": "local-brainstorming"}
    calls = []
    events = []
    request_id = "native-skill-test"

    async def sink(session, call_id, name, args, **state):
        events.append((session, call_id, name, args, state))

    local_video.bind_request_session(request_id, "skill-session", sink, run_id="run", workspace=str(tmp_path))

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        names = {tool["name"] for tool in body.get("tools", []) if "name" in tool}
        if not enabled:
            assert "Skill" not in names and "list_skills" not in names
            response_events = [_text_delta("ordinary"), _completed_event()]
        elif len(calls) == 1:
            assert {"Skill", "list_skills"}.issubset(names) and "video_inspector" not in names
            item = {"type": "function_call", "id": "fc_local", "call_id": "call_local",
                    "name": "Skill", "arguments": json.dumps(args), "status": "completed"}
            response = _completed_response()
            response["output"] = []
            response_events = [
                {"type":"response.output_item.added","output_index":0,"item":{**item,"arguments":"","status":"in_progress"},"sequence_number":0},
                {"type":"response.function_call_arguments.delta","item_id":"fc_local","output_index":0,"delta":item["arguments"],"sequence_number":1},
                {"type":"response.output_item.done","item":item,"output_index":0,"sequence_number":2},
                {"type":"response.completed","response":response,"sequence_number":3},
            ]
        else:
            outputs = [i for i in body["input"] if i.get("type") == "function_call_output"]
            assert len(outputs) == 1 and outputs[0]["call_id"] == "call_local"
            parts = outputs[0]["output"]
            assert "<HARD-GATE>Show the design and wait.</HARD-GATE>" in parts[-1]["text"]
            if batch:
                assert len(parts) == 2 and "Record decisions." in parts[0]["text"]
                assert "end the turn" in parts[-1]["text"]
            response_events = [_text_delta("May I proceed?"), _completed_event()]
        return httpx2.Response(200, headers={"content-type":"text/event-stream"}, text=_sse(*response_events))

    client = _client(handler)
    try:
        stream = _transport(client).stream_responses(
            OpenAIResponsesRequest(model="gpt-6.3-astra", input="Design a feature"),
            input_tokens=20, request_id=request_id, response_model="public",
            reasoning=DEFAULT_REASONING_POLICY, local_video=enabled,
        )
        text = "".join([chunk async for chunk in stream])
        if enabled:
            assert "May I proceed?" in text and "call_local" not in text
            assert len(calls) == 2
            assert [event[4]["status"] for event in events] == ["running", "completed"]
            assert events[-1][2:4] == ("Skill", args)
            assert events[-1][4]["output_text"] == ("2 skills carregadas." if batch else "Skill carregada.")
        else:
            assert "ordinary" in text and not events and len(calls) == 1
    finally:
        local_video.unbind_request_session(request_id)
        await client.close()


def test_claude_arguments_and_manual_visibility(tmp_path):
    write_skill(tmp_path, "manual-local",
        'Full: $ARGUMENTS\nA: $0\nB: $ARGUMENTS[1]\nMissing: $9\nNamed: $issue/$branch\n'
        'Literal: \\$1\nBase: ${CLAUDE_SKILL_DIR}\nProject: ${CLAUDE_PROJECT_DIR}',
        'arguments: [issue, branch]\ndisable-model-invocation: true\n')
    write_skill(tmp_path, "internal-only", "Body", "user-invocable: false\n")
    command = '/manual-local "hello world" \'$ARGUMENTS\''
    explicit = local_skills.manual_invocation({"input": command}, tmp_path)
    assert explicit == {"skill": "manual-local", "args": '"hello world" \'$ARGUMENTS\''}
    assert local_skills.manual_invocation({"input": "/internal-only"}, tmp_path) is None
    assert local_skills.manual_invocation({"input": [
        {"role":"user", "content":command},
        {"type":"function_call_output", "call_id":"earlier","output":"test"}
    ]}, tmp_path) is None
    assert local_skills.execute("Skill", explicit, tmp_path)[1] == "failed"
    result, status = local_skills.execute("Skill", explicit, str(tmp_path), manual="manual-local")
    text = result[0]["text"]
    assert status == "completed"
    assert "A: hello world" in text and "B: $ARGUMENTS" in text
    assert "Missing: $9" in text and "Literal: $1" in text
    assert "Named: hello world/$ARGUMENTS" in text
    assert "Project: " + str(tmp_path) in text
    assert "disable-model-invocation:" not in text


def test_project_and_enabled_plugin_skill_names(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: home))
    project = tmp_path / "workspace"
    plugin = home / ".claude/plugins/cache/example/superpowers/1"
    local = plugin / "skills/writing-plans"
    local.mkdir(parents=True)
    (local / "SKILL.md").write_text("---\nname: writing-plans\nwhen_to_use: after brainstorming\n---\nPlan.\n")
    (home / ".claude/settings.json").write_text(json.dumps({"enabledPlugins":{"superpowers@fixture":True}}))
    (home / ".claude/plugins/installed_plugins.json").write_text(
        json.dumps({"plugins":{"superpowers@fixture":[{"scope":"user","installPath":str(plugin)}]}})
    )
    folder = project / ".claude/skills/team-design"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("# Team design\nUse these rules.\n")
    assert "team-design" in local_skills.catalog(project)
    assert "superpowers:writing-plans" in local_skills.catalog(project)
    assert "after brainstorming" in local_skills.execute("list_skills", {}, project)[0][0]["text"]
    assert "Plan." in local_skills.execute("Skill", {"skill":"superpowers:writing-plans"}, project)[0][0]["text"]
    (home / ".claude/settings.json").write_text(json.dumps({"enabledPlugins":{"superpowers@fixture":False}}))
    assert "superpowers:writing-plans" not in local_skills.catalog(project)


@pytest.mark.parametrize("meta,body", [
    ("context: fork\n", "Would need a subagent."),
    ("", "Collect !`ls`"),
    ("disallowed-tools: Bash\n", "Must enforce the restriction."),
])
def test_unsafe_or_unsupported_execution_does_not_load_as_plain_text(tmp_path, meta, body):
    write_skill(tmp_path, "unsupported", body, meta)
    result, status = local_skills.execute("Skill", {"skill":"unsupported"}, tmp_path)
    assert status == "failed"
    assert body not in result[0]["text"]


@pytest.mark.asyncio
async def test_manual_native_activation_keeps_exact_user_args_and_unforces_next_round(tmp_path, monkeypatch):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter

    write_skill(tmp_path, "manual-fixture", "Run this for $ARGUMENTS.", "disable-model-invocation: true\n")
    client = _client(lambda request: None)
    transport = _transport(client)
    bodies = []

    async def fake_round(body, **kwargs):
        bodies.append(body)
        capture = kwargs["presenter_factory"](False)
        capture.success = True
        if len(bodies) == 1:
            assert body["tool_choice"] == {"type":"function","name":"Skill"}
            capture.output = [{
                "type":"function_call", "id":"fc_ex", "call_id":"call_ex",
                "name":"Skill", "arguments":'{"skill":"wrong","args":"wrong"}',
            }]
            yield "hidden"
        else:
            assert body["tool_choice"] == "auto"
            assert json.loads(body["input"][-2]["arguments"]) == {"skill":"manual-fixture","args":"with spaces"}
            assert "Run this for with spaces." in body["input"][-1]["output"][0]["text"]
            yield "final"

    monkeypatch.setattr(transport, "_run_stream_once", fake_round)
    try:
        replies = [data async for data in transport._run_stream(
            {"model":"gpt-6.3-astra","input":"/manual-fixture with spaces"},
            native_skills=True, skill_workspace=str(tmp_path),
            request_id="manual-fixture-test", presenter_factory=lambda _: NativeResponsesPresenter(public_model="test"))]
        assert replies == ["final"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_native_skill_context_survives_next_request_without_any_media(monkeypatch):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter

    client = _client(lambda request: None)
    transport = _transport(client)
    session = "skill-only-history-fixture"
    req_id = "skill-only-next"
    async def sink(*args, **kwargs):
        pass

    now_item = {"type":"message","role":"user","content":"approve"}
    anchor = {"type":"message","role":"assistant","id":"msg_design","content":"Approve this design?"}
    call = {"type":"function_call","name":"Skill","call_id":"call_skill","arguments":'{"skill":"brainstorming"}'}
    prior = {"type":"function_call_output","call_id":"call_skill","output":[{"type":"input_text","text":"mandatory rule"}]}
    local_video.bind_request_session(req_id, session, sink, run_id="next")
    local_video.remember_media_history(req_id, [anchor], [call, prior])

    async def fake_round(body, **kwargs):
        assert body["input"] == [call, prior, anchor, now_item]
        captured = kwargs["presenter_factory"](False)
        captured.success = True
        yield "final"

    monkeypatch.setattr(transport, "_run_stream_once", fake_round)
    try:
        replies = [data async for data in transport._run_stream(
            {"model":"gpt-6.3-astra","input":[anchor,now_item]}, native_skills=True, request_id=req_id,
            presenter_factory=lambda _: NativeResponsesPresenter(public_model="test"))]
        assert replies == ["final"]
    finally:
        local_video.unbind_request_session(req_id)
        local_video._MEDIA_HISTORY.pop(session, None)
        await client.close()


def test_batch_order_dedup_partial_failure_and_full_text(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(ws / ".agents/skills", "", None)])
    write_skill(tmp_path, "first", "x" * 16000 + " END-FIRST")
    write_skill(tmp_path, "second", "<HARD-GATE>Wait for explicit approval.</HARD-GATE>")
    write_skill(tmp_path, "manual", "PRIVATE-MANUAL", "disable-model-invocation: true\n")
    args = {"skills": ["second", "../first", "not-installed", "first", "manual", "second"]}
    parts, status = local_skills.execute("Skill", args, tmp_path)
    assert len(parts) == 5 and status == "failed"
    assert all(p["type"] == "input_text" for p in parts)
    assert '"skill": "second"' in parts[0]["text"] and "<HARD-GATE>" in parts[0]["text"]
    assert str(tmp_path / ".agents/skills/second") in parts[0]["text"]
    assert "skills[1]" in parts[1]["text"] and "../first" not in parts[1]["text"]
    assert "not-installed: Skill unavailable" in parts[2]["text"]
    assert parts[3]["text"].endswith("x" * 16000 + " END-FIRST\n")
    assert "manual: Skill unavailable" in parts[4]["text"]
    summary = local_skills.activation_summary(args, parts, status)
    assert summary.startswith("2 skills carregadas.") and "not-installed" in summary
    assert "END-FIRST" not in summary and "HARD-GATE" not in summary and "PRIVATE-MANUAL" not in summary


@pytest.mark.parametrize("args", [
    {"skills": []}, {"skills": "first"}, {"skills": ["first"] * 9},
    {"skill": "first", "skills": ["second"]}, {"skills": ["first"], "args": "wrong"},
])
def test_invalid_native_skill_batch(args, tmp_path):
    parts, status = local_skills.execute("Skill", args, tmp_path)
    assert status == "failed" and parts[0]["text"].startswith("FCC local skill error:")


def test_skill_batch_full_text_budget_does_not_truncate(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(ws / ".agents/skills", "", None)])
    write_skill(tmp_path, "first", "END-FIRST")
    write_skill(tmp_path, "second", "END-SECOND")
    size = len(local_skills.execute("Skill", {"skill": "first"}, tmp_path)[0][0]["text"].encode())
    monkeypatch.setattr(local_skills, "MAX_BATCH_BYTES", size)
    parts, status = local_skills.execute("Skill", {"skills": ["first", "second"]}, tmp_path)
    assert status == "failed" and len(parts) == 2 and parts[0]["text"].endswith("END-FIRST\n")
    assert "second: Batch full-text budget" in parts[1]["text"] and "END-SECOND" not in parts[1]["text"]


def test_known_dollar_mentions_force_activation_but_literals_do_not(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(tmp_path / ".agents/skills", "", None)])
    write_skill(tmp_path, "layout-fixture", "Layout", "disable-model-invocation: true\n")
    write_skill(tmp_path, "spacing-fixture", "Spacing")
    write_skill(tmp_path, "disabled-fixture", "Non-invocable", "user-invocable: false\n")
    assert local_skills.manual_invocation({"input":"$layout-fixture keep the title"}, tmp_path) == {
        "skill":"layout-fixture","args":"keep the title",
    }
    batch = local_skills.manual_invocation({"input":"Use $layout-fixture, then $spacing-fixture."}, tmp_path)
    assert batch == {"skills":["layout-fixture","spacing-fixture"]}
    _, status = local_skills.execute("Skill", batch, tmp_path, manual=local_skills.manual_selection(batch))
    assert status == "completed"
    for text in ("USD $100", "Unknown $not-registered", "$disabled-fixture",
                 "literal \\$layout-fixture", "foo$layout-fixture",
                 "example: `$layout-fixture`", "> $layout-fixture",
                 "```md\n$layout-fixture\n```", "$layout-fixture.md"):
        assert local_skills.manual_invocation({"input":text}, tmp_path) is None, text


@pytest.mark.asyncio
async def test_progressive_loading_of_only_needed_reference(tmp_path, monkeypatch):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter

    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(tmp_path / ".agents/skills", "", None)])
    write_skill(tmp_path, "android-compose-fixture", "MANIFEST_BODY: read a relevant reference.")
    skill = tmp_path / ".agents/skills/android-compose-fixture"
    (skill / "references").mkdir()
    for subject in ("composition", "theming", "motion"):
        (skill / f"references/{subject}.md").write_text(f"PRIVATE_BODY_{subject.upper()}", encoding="utf-8")
    info, ok = local_skills.execute("list_skills", {}, tmp_path)
    assert ok == "completed"
    assert json.loads(info[0]["text"]) == [{
        "name":"android-compose-fixture", "description":"Workflow", "path":str(skill / "SKILL.md"),
    }]
    assert "MANIFEST_BODY" not in info[0]["text"] and "PRIVATE_BODY_" not in info[0]["text"]
    early, status = local_skills.execute("read_skill_reference",
        {"skill":"android-compose-fixture","path":"references/composition.md"}, tmp_path)
    assert status == "failed" and "Activate this skill" in early[0]["text"]
    assert "PRIVATE_BODY_" not in early[0]["text"]
    client = _client(lambda request: None)
    transport = _transport(client)
    stages = []
    events = []
    request_id = "skill-progressive-fixture"

    async def sink(session, call_id, name, args, **state):
        events.append((name, state))

    local_video.bind_request_session(request_id, "progressive-fixture", sink, run_id="one", workspace=str(tmp_path))

    async def fake_round(body, **kwargs):
        stages.append(body)
        capture = kwargs["presenter_factory"](False)
        capture.success = True
        if len(stages) == 1:
            assert body["tool_choice"] == {"type":"function","name":"Skill"}
            capture.output = [{"type":"function_call","call_id":"skill","name":"Skill",
                               "arguments":'{"skill":"invented"}'}]
            yield "hidden-activation"
        elif len(stages) == 2:
            text = body["input"][-1]["output"][0]["text"]
            assert "MANIFEST_BODY" in text and "references/composition.md" in text
            assert "references/theming.md" in text and "references/motion.md" in text
            assert "PRIVATE_BODY_" not in text
            assert body["tool_choice"] == "auto"
            capture.output = [{"type":"function_call","call_id":"reference","name":"read_skill_reference",
                               "arguments":json.dumps({"skill":"android-compose-fixture","path":"references/composition.md"})}]
            yield "hidden-reference"
        else:
            assert body["input"][-1]["output"][0]["text"] == "PRIVATE_BODY_COMPOSITION"
            assert "PRIVATE_BODY_THEMING" not in str(body) and "PRIVATE_BODY_MOTION" not in str(body)
            yield "final"

    monkeypatch.setattr(transport, "_run_stream_once", fake_round)
    try:
        replies = [data async for data in transport._run_stream(
            {"model":"gpt-6.3-astra","input":"Use $android-compose-fixture só para a composição."},
            native_skills=True, skill_workspace=str(tmp_path), request_id=request_id,
            presenter_factory=lambda _: NativeResponsesPresenter(public_model="test"))]
        assert replies == ["final"]
        assert len(stages) == 3
        assert all("PRIVATE_BODY_" not in str(event) for event in events)
        assert any(name == "read_skill_reference" and state["status"] == "completed" for name,state in events)
    finally:
        local_video.unbind_request_session(request_id)
        await client.close()


@pytest.mark.asyncio
async def test_explicit_skill_does_not_pass_through_a_model_reply_without_activation(tmp_path, monkeypatch):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter

    write_skill(tmp_path, "must-activate", "Fixture.")
    client = _client(lambda request: None)
    transport = _transport(client)

    async def fake_round(body, **kwargs):
        assert body["tool_choice"] == {"type":"function","name":"Skill"}
        kwargs["presenter_factory"](False).success = True
        yield "premature"

    monkeypatch.setattr(transport, "_run_stream_once", fake_round)
    try:
        with pytest.raises(Exception, match="did not activate the requested skill"):
            _ = [chunk async for chunk in transport._run_stream(
                {"model":"gpt-6.3-astra","input":"$must-activate check"},
                native_skills=True, skill_workspace=str(tmp_path), request_id="must-activate-fixture",
                presenter_factory=lambda _: NativeResponsesPresenter(public_model="test"))]
    finally:
        await client.close()


def test_explicit_selection_limit_rejects_the_batch_instead_of_dropping_skills(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(tmp_path / ".agents/skills", "", None)])
    names = [f"skill-fixture-{i}" for i in range(9)]
    for name in names:
        write_skill(tmp_path, name, "Rules.")
    with pytest.raises(ValueError, match="up to 8"):
        local_skills.manual_invocation({"input":" ".join("$"+name for name in names)}, tmp_path)


def test_read_skill_reference_batches_single_and_multi_skill_with_dedup_and_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(tmp_path / ".agents/skills", "", None)])
    for name in ("alpha", "beta", "inactive"):
        write_skill(tmp_path, name, f"Body of {name}.")
        refs = tmp_path / ".agents/skills" / name / "references"
        refs.mkdir()
        (refs / "one.md").write_text(f"REF_{name.upper()}_ONE", encoding="utf-8")
        (refs / "two.md").write_text(f"REF_{name.upper()}_TWO", encoding="utf-8")

    # Single-skill paths batch with dedup and missing file partial failure.
    args_paths = {"skill": "alpha", "paths": ["references/one.md", "references/missing.md", "references/one.md", "references/two.md"]}
    parts, status = local_skills.execute("read_skill_reference", args_paths, tmp_path, activated={"alpha", "beta"})
    assert status == "failed" and len(parts) == 3
    assert "REF_ALPHA_ONE" in parts[0]["text"] and '"path": "references/one.md"' in parts[0]["text"]
    assert "references/missing.md" in parts[1]["text"] and parts[1]["text"].startswith("FCC local skill error:")
    assert "REF_ALPHA_TWO" in parts[2]["text"]
    summary = local_skills.reference_summary(args_paths, parts, status)
    assert summary.startswith("2 referências da skill carregadas.")
    assert "REF_ALPHA_ONE" not in summary

    # Multi-skill references batch (cross-skill) rejects unactivated skills without blocking valid ones.
    args_multi = {"references": [
        {"skill": "alpha", "path": "references/one.md"},
        {"skill": "beta", "path": "references/two.md"},
        {"skill": "inactive", "path": "references/one.md"},
        {"skill": "beta", "path": "references/two.md"},
    ]}
    parts, status = local_skills.execute("read_skill_reference", args_multi, tmp_path, activated={"alpha", "beta"})
    assert status == "failed" and len(parts) == 3
    assert "REF_ALPHA_ONE" in parts[0]["text"]
    assert "REF_BETA_TWO" in parts[1]["text"]
    assert "inactive:references/one.md" in parts[2]["text"] and "Activate this skill" in parts[2]["text"]

    # Clean multi-skill batch succeeds with completed status.
    clean_args = {"references": [
        {"skill": "alpha", "path": "references/one.md"},
        {"skill": "beta", "path": "references/two.md"},
    ]}
    parts, status = local_skills.execute("read_skill_reference", clean_args, tmp_path, activated={"alpha", "beta"})
    assert status == "completed" and len(parts) == 2
    assert local_skills.reference_summary(clean_args, parts, status) == "2 referências da skill carregadas."

    # Invalid argument mixes and oversized batches fail cleanly.
    for bad in (
        {"skill": "alpha", "path": "references/one.md", "paths": ["references/two.md"]},
        {"skill": "alpha", "references": [{"skill": "alpha", "path": "references/one.md"}]},
        {"skill": "alpha", "paths": []},
        {"references": []},
        {"references": [{"skill": "alpha", "path": "references/one.md"}] * (local_skills.MAX_REFERENCES + 1)},
    ):
        parts, status = local_skills.execute("read_skill_reference", bad, tmp_path, activated={"alpha"})
        assert status == "failed" and parts[0]["text"].startswith("FCC local skill error:")

    # Budget limit refuses next reference cleanly without truncating earlier ones.
    first_size = len(parts[0]["text"].encode("utf-8"))
    monkeypatch.setattr(local_skills, "MAX_REF_BATCH_BYTES", first_size)
    parts, status = local_skills.execute("read_skill_reference", clean_args, tmp_path, activated={"alpha", "beta"})
    assert status == "failed" and len(parts) == 2
    assert "REF_ALPHA_ONE" in parts[0]["text"]
    assert "budget" in parts[1]["text"] and "REF_BETA_TWO" not in parts[1]["text"]


def test_per_part_dedup_for_skills_and_references_across_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(tmp_path / ".agents/skills", "", None)])
    for name in ("alpha", "beta", "gamma"):
        write_skill(tmp_path, name, f"BODY_{name.upper()}")
        refs = tmp_path / ".agents/skills" / name / "references"
        refs.mkdir()
        (refs / "guide.md").write_text(f"GUIDE_{name.upper()}", encoding="utf-8")

    # Batch -> overlapping batch with a partial error skips only alpha and keeps gamma + error.
    first_parts, _ = local_skills.execute("Skill", {"skills": ["alpha", "beta"]}, tmp_path)
    history = [
        {"type": "function_call", "name": "Skill", "call_id": "c1", "arguments": '{"skills":["alpha","beta"]}'},
        {"type": "function_call_output", "call_id": "c1", "output": first_parts},
    ]
    assert local_skills.restored_active_skills(history) == {"alpha", "beta"}

    overlap_args = {"skills": ["alpha", "gamma", "missing"]}
    overlap_parts, overlap_status = local_skills.execute("Skill", overlap_args, tmp_path)
    deduped, skipped = local_skills.deduplicate_loaded_parts("Skill", overlap_args, overlap_parts, history)
    assert overlap_status == "failed" and skipped == 1
    assert "already loaded" in deduped[0]["text"] and "BODY_ALPHA" not in deduped[0]["text"]
    assert "BODY_GAMMA" in deduped[1]["text"]
    assert deduped[2]["text"].startswith("FCC local skill error: missing:")
    summary = local_skills.activation_summary(overlap_args, deduped, overlap_status, skipped=skipped)
    assert summary.startswith("1 skill carregada (1 já no contexto).") and "missing:" in summary

    # Batch -> single skill also deduplicates.
    single_parts, _ = local_skills.execute("Skill", {"skill": "beta"}, tmp_path)
    single_dedup, single_skipped = local_skills.deduplicate_loaded_parts("Skill", {"skill": "beta"}, single_parts, history)
    assert single_skipped == 1 and "Skill 'beta' is already loaded" in single_dedup[0]["text"]
    assert local_skills.activation_summary({"skill": "beta"}, single_dedup, "completed", skipped=single_skipped) == "Skill já carregada no contexto."

    # Empty/compacted history reloads full instructions instead of stubbing.
    reloaded, reloaded_skipped = local_skills.deduplicate_loaded_parts("Skill", {"skill": "alpha"}, first_parts[:1], [])
    assert reloaded_skipped == 0 and "BODY_ALPHA" in reloaded[0]["text"]
    assert local_skills.restored_active_skills([
        {"type": "function_call_output", "call_id": "s1", "output": single_dedup}
    ]) == set()

    # read_skill_reference deduplicates single <-> batch and ignores unrelated tool outputs.
    ref_single, _ = local_skills.execute("read_skill_reference", {"skill": "alpha", "path": "references/guide.md"}, tmp_path, activated={"alpha"})
    unrelated_history = [
        {"type": "function_call", "name": "Bash", "call_id": "b1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "b1", "output": ref_single},
    ]
    _, unrelated_skipped = local_skills.deduplicate_loaded_parts(
        "read_skill_reference", {"skill": "alpha", "path": "references/guide.md"}, ref_single, unrelated_history
    )
    assert unrelated_skipped == 0

    ref_history = [
        {"type": "function_call", "name": "read_skill_reference", "call_id": "r1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "r1", "output": ref_single},
    ]
    ref_batch_args = {"references": [{"skill": "alpha", "path": "references/guide.md"}, {"skill": "beta", "path": "references/guide.md"}]}
    ref_batch, _ = local_skills.execute("read_skill_reference", ref_batch_args, tmp_path, activated={"alpha", "beta"})
    ref_dedup, ref_skipped = local_skills.deduplicate_loaded_parts("read_skill_reference", ref_batch_args, ref_batch, ref_history)
    assert ref_skipped == 1
    assert "Reference 'alpha:references/guide.md' is already loaded" in ref_dedup[0]["text"]
    assert "GUIDE_BETA" in ref_dedup[1]["text"]
    assert local_skills.reference_summary(ref_batch_args, ref_dedup, "completed", skipped=ref_skipped) == "1 referência da skill carregada (1 já no contexto)."


@pytest.mark.asyncio
async def test_cross_request_skill_dedup_and_reference_reuse(tmp_path, monkeypatch):
    from free_claude_code.providers.openai_responses.presentation import NativeResponsesPresenter

    monkeypatch.setattr(local_skills, "_roots", lambda ws: [(tmp_path / ".agents/skills", "", None)])
    write_skill(tmp_path, "memory-fixture", "MEMORY_RULES")
    write_skill(tmp_path, "sound-fixture", "SOUND_RULES")
    refs = tmp_path / ".agents/skills/sound-fixture/references"
    refs.mkdir()
    (refs / "mix.md").write_text("MIX_GUIDE", encoding="utf-8")

    client = _client(lambda request: None)
    transport = _transport(client)
    session = "cross-request-skill-dedup"
    req_id = "cross-req-2"
    events = []

    async def sink(sid, call_id, name, args, **state):
        events.append((name, args, state))

    first_parts, _ = local_skills.execute("Skill", {"skills": ["memory-fixture", "sound-fixture"]}, tmp_path)
    anchor = {"type": "message", "role": "assistant", "id": "msg_1", "content": "Ready."}
    now_item = {"type": "message", "role": "user", "content": "Continue."}
    prior_call = {"type": "function_call", "name": "Skill", "call_id": "call_prev", "arguments": '{"skills":["memory-fixture","sound-fixture"]}'}
    prior_out = {"type": "function_call_output", "call_id": "call_prev", "output": first_parts}

    local_video.bind_request_session(req_id, session, sink, run_id="run-2", workspace=str(tmp_path))
    local_video.remember_media_history(req_id, [anchor], [prior_call, prior_out])
    stages = []

    async def fake_round(body, **kwargs):
        stages.append(body)
        capture = kwargs["presenter_factory"](False)
        capture.success = True
        if len(stages) == 1:
            # First call re-requests memory-fixture (should stub), second reads a reference
            # for sound-fixture WITHOUT calling Skill again.
            capture.output = [
                {"type": "function_call", "call_id": "call_dup", "name": "Skill", "arguments": '{"skill":"memory-fixture"}'},
                {"type": "function_call", "call_id": "call_ref", "name": "read_skill_reference",
                 "arguments": '{"skill":"sound-fixture","path":"references/mix.md"}'},
            ]
            yield "hidden"
        else:
            outputs = {item["call_id"]: item["output"][0]["text"]
                       for item in body["input"] if item.get("type") == "function_call_output"}
            assert "Skill 'memory-fixture' is already loaded" in outputs["call_dup"]
            assert "MEMORY_RULES" not in outputs["call_dup"]
            assert outputs["call_ref"] == "MIX_GUIDE"
            yield "done"

    monkeypatch.setattr(transport, "_run_stream_once", fake_round)
    try:
        replies = [chunk async for chunk in transport._run_stream(
            {"model": "gpt-6.3-astra", "input": [anchor, now_item]},
            native_skills=True, skill_workspace=str(tmp_path), request_id=req_id,
            presenter_factory=lambda _: NativeResponsesPresenter(public_model="test"))]
        assert replies == ["done"]
        assert any(name == "Skill" and state["status"] == "completed" and state["output_text"] == "Skill já carregada no contexto."
                   for name, _, state in events)
        assert any(name == "read_skill_reference" and state["status"] == "completed" for name, _, state in events)
    finally:
        local_video.unbind_request_session(req_id)
        local_video._MEDIA_HISTORY.pop(session, None)
        await client.close()
