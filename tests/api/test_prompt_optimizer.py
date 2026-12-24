import json

import httpx
import pytest
from fastapi import HTTPException

from free_claude_code.api import code_sessions_routes as routes


@pytest.mark.parametrize("output", [
    "<role>\nYou are a game developer.\n</role>\nImprove the game.",
    "You are a coding agent.\nFix the issue.",
    "Improve the game.\n<workflow>\nInspect the code.\n</workflow>",
    "Improve the game. <goal>Fix bugs.</goal>",
    chr(96)*3 + "\nFix the issue.\n" + chr(96)*3,
])
def test_rejects_invented_wrappers(output):
    assert routes._prompt_format_issue(output, "corrige isso sem mudar o resto")


@pytest.mark.parametrize("source,output", [
    ("agora corrige só o botão", "Now fix only the button."),
    ("continue de onde parou", "Continue from where you left off."),
    ("troque o texto do botão para 'Salvar'", "Change the button label to 'Salvar'."),
    ("preserve <role> e </role> no arquivo XML", "Preserve <role> and </role> in the XML file."),
    ("atue como revisor", "Act as a reviewer."),
])
def test_accepts_direct_messages_and_explicit_literals(source, output):
    assert routes._prompt_format_issue(output, source) is None


def test_loads_refinement_references_without_system_examples(tmp_path, monkeypatch):
    skill = tmp_path / ".fcc/skills/prompt-optimizer"
    for filename in routes._PROMPT_OPTIMIZER_REFERENCES:
        p = skill / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("reference " + filename, encoding="utf-8")
    (skill / "references/transformed-examples.md").write_text("system example body")
    monkeypatch.setattr(routes.Path, "home", lambda: tmp_path)
    text = routes._load_prompt_optimizer_skill()
    assert "### references/meta-optimization-loop.md" in text
    assert "system example body" not in text
    (skill / "SKILL.md").write_text("updated skill")
    assert "updated skill" in routes._load_prompt_optimizer_skill()


def mock_optimizer(monkeypatch, outputs):
    requests = []
    original_client = httpx.AsyncClient

    def handle(request):
        requests.append(json.loads(request.content))
        output = outputs[len(requests) - 1]
        events = [
            {"type": "response.output_text.delta", "delta": output},
            {"type": "response.completed", "response": {}},
        ]
        return httpx.Response(200, text="".join("data: " + json.dumps(e) + "\n\n" for e in events))

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(handle), **kwargs
    ))
    monkeypatch.setattr(routes, "_load_prompt_optimizer_skill", lambda mode: "installed skill test")
    return requests


@pytest.mark.asyncio
async def test_retries_malformed_prompt_and_preserves_model_settings(monkeypatch):
    requests = mock_optimizer(monkeypatch, [
        "<role>You are a game developer.</role>",
        "Now fix only the back button.",
    ])
    result = await routes.optimize_prompt(routes.OptimizePromptPayload(
        instruction="agora corrige só o botão de voltar",
        target_model="openai/gpt-6.3-astra", reasoning_effort="persistent"
    ))
    assert result == {"prompt": "Now fix only the back button."}
    assert len(requests) == 2
    assert all(r["model"] == "openai/gpt-6-luna" for r in requests)
    assert all(r["reasoning"] == {"effort": "medium"} for r in requests)
    assert "installed skill test" in requests[0]["instructions"]
    assert "CORRECTION:" in requests[1]["instructions"]


@pytest.mark.asyncio
async def test_does_not_send_bad_prompt_after_retry(monkeypatch):
    requests = mock_optimizer(monkeypatch, ["You are a developer.", "<role>Developer</role>"])
    with pytest.raises(HTTPException) as exc:
        await routes.optimize_prompt(routes.OptimizePromptPayload(instruction="continue"))
    assert exc.value.status_code == 502
    assert len(requests) == 2


def test_rejects_literal_copy_of_an_ordinary_task():
    source = "Fix the back button without changing anything else."
    assert routes._prompt_format_issue(source, source) == "the original task was copied without optimization"
    assert routes._prompt_format_issue("Fix the back button without changing unrelated screens. Reproduce the navigation problem, correct its cause, and verify the return destination.", source) is None


def test_preserves_explicit_literal_response():
    source = 'Respond only with the exact phrase: Hello there.'
    assert routes._prompt_format_issue(source, source) is None


@pytest.mark.asyncio
async def test_retries_literal_copy_with_substantive_improvement(monkeypatch):
    source = "Fix the back button without changing anything else."
    improved = "Fix the back button only. Reproduce the navigation issue, correct its cause, and verify that it returns to the correct previous screen without changing unrelated behavior."
    requests = mock_optimizer(monkeypatch, [source, improved])
    result = await routes.optimize_prompt(routes.OptimizePromptPayload(instruction=source))
    assert result == {"prompt": improved}
    assert len(requests) == 2
    assert "not a literal translation" in requests[1]["instructions"]

def test_creation_loads_creation_examples(tmp_path, monkeypatch):
    skill = tmp_path / ".fcc/skills/prompt-optimizer"
    for filename in set(routes._PROMPT_OPTIMIZER_REFERENCES + routes._PROMPT_CREATOR_REFERENCES):
        p = skill / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("reference " + filename, encoding="utf-8")
    monkeypatch.setattr(routes.Path, "home", lambda: tmp_path)
    assert "### references/transformed-examples.md" in routes._load_prompt_optimizer_skill("create")
    assert "### references/meta-optimization-loop.md" not in routes._load_prompt_optimizer_skill("create")
    assert "### references/meta-optimization-loop.md" in routes._load_prompt_optimizer_skill("optimize")
    assert "### references/transformed-examples.md" not in routes._load_prompt_optimizer_skill("optimize")


@pytest.mark.asyncio
async def test_creation_and_optimization_use_distinct_specialist_contracts(monkeypatch):
    requests = mock_optimizer(monkeypatch, [
        "Create an inventory UI. Define item selection, movement, capacity and validation based on the existing game.",
        "Fix the inventory layout. Keep the original colors.",
    ])
    source = "Fix the inventory layout. Keep the original colors."
    await routes.optimize_prompt(routes.OptimizePromptPayload(instruction="crie inventário", mode="create"))
    result = await routes.optimize_prompt(routes.OptimizePromptPayload(instruction=source, mode="optimize"))
    assert result["prompt"] == source  # Already precise prompts need not change.
    assert "specialist prompt CREATION agent" in requests[0]["instructions"]
    assert "specialist prompt OPTIMIZATION agent" in requests[1]["instructions"]
    assert "specialist prompt OPTIMIZATION agent" not in requests[0]["instructions"]
    assert "specialist prompt CREATION agent" not in requests[1]["instructions"]
    assert "Brief to turn into a new execution prompt" in requests[0]["input"][0]["content"][0]["text"]
    assert "Existing prompt to refine" in requests[1]["input"][0]["content"][0]["text"]
    assert all(r["reasoning"] == {"effort": "medium"} for r in requests)


def test_legacy_client_defaults_to_creation():
    assert routes.OptimizePromptPayload(instruction="create inventory").mode == "create"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["create", "optimize"])
async def test_workspace_is_implicit_but_user_paths_are_preserved(monkeypatch, mode):
    requests = mock_optimizer(monkeypatch, ["Fix the layout in src/menu.kt and verify the result."])
    await routes.optimize_prompt(routes.OptimizePromptPayload(
        mode=mode, instruction="corrija o layout em src/menu.kt", cwd="/home/private/project",
    ))
    request = requests[0]
    assert "/home/private/project" not in str(request)
    assert "src/menu.kt" in request["input"][0]["content"][0]["text"]
    assert "already knows its workspace" in request["instructions"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["create", "optimize"])
async def test_retry_prompt_with_added_workspace_preamble(monkeypatch, mode):
    requests = mock_optimizer(monkeypatch, [
        "Work in the current workspace. Fix the login button.",
        "Fix the login button and verify its behavior.",
    ])
    result = await routes.optimize_prompt(routes.OptimizePromptPayload(
        mode=mode, instruction="corrija o botão de login",
    ))
    assert result["prompt"].startswith("Fix the login")
    assert "remove the added workspace introduction" in requests[1]["instructions"]
    assert routes._prompt_format_issue(
        "Work in the current repository only.", "trabalhe apenas no repositório atual", mode,
    ) is None
