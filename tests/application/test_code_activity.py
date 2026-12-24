"""Progress metadata must never become answer text or private reasoning."""
from free_claude_code.application.code_sessions.activity import activity_for_item, activity_phase
from free_claude_code.application.code_sessions.models import ItemUpdate


def item(kind, title="", text="", raw=None):
    return ItemUpdate("turn", "item", kind, title=title, text=text, raw=raw or {})


def test_tool_description_produces_short_observable_progress():
    assert activity_for_item(item("tool_call", "Bash", raw={"input": {
        "command": "node --test", "description": "Animando espaços em código inline"}})) == "Animando espaços em código inline"
    assert activity_for_item(item("tool_call", "Edit", raw={"input": {
        "file_path": "/tmp/animation.ts", "description": "Refinando a animação das mensagens"}})) == "Refinando a animação das mensagens"
    assert activity_for_item(item("tool_call", "Read", raw={"input": {"file_path": "/a/file.ts"}})) == "Lendo arquivo file.ts"
    assert activity_for_item(item("tool", "commandExecution", raw={"item": {"command": "./gradlew assembleDebug"}})) == "Compilando o aplicativo"
    assert activity_for_item(item("tool", "fileChange")) == "Aplicando alterações aos arquivos"


def test_reasoning_and_assistant_message_are_not_copied():
    assert activity_for_item(item("text", text="Esta é a última mensagem da resposta")) == "Preparando resposta"
    assert activity_phase(item("text", text="Esta é a última mensagem da resposta")) == "writing"
    assert activity_for_item(item("reasoning", text="conteúdo reservado")) == "Analisando os resultados e próximos passos"
    assert activity_for_item(item("tool_result", text="password: test")) is None
    assert activity_phase(item("tool_result", text="password: test")) is None
    assert activity_for_item(item("tool_call", "Bash", raw={"input": {
        "description": "api_key=supersecret", "command": "echo token=supersecret"}})) == "Executando comando"


def test_activity_phases_follow_observed_events():
    assert activity_phase(item("tool_call", "Read")) == "tool"
    assert activity_phase(item("reasoning", text="privado")) == "analysis"
    assert activity_phase(item("tool_result", text="um resultado")) is None
    assert activity_phase(item("text", text="Resposta final")) == "writing"
    assert activity_phase(item("user", text="pedido")) is None


def test_skill_read_and_sdk_skill_tool_have_task_specific_labels():
    path = "/data/data/com.termux/files/home/.claude/skills/writing-plans/SKILL.md"
    assert activity_for_item(item("tool_call", "Read", raw={"input": {"file_path": path}})) == "Usando skill: writing-plans"
    assert activity_for_item(item("tool_call", "Read", text='{"file_path": "' + path + '"}')) == "Usando skill: writing-plans"
    assert activity_for_item(item("tool_call", "Skill", raw={"input": {"skill": "writing-plans"}})) == "Usando skill: writing-plans"
    assert activity_for_item(item("tool_call", "Read", text='{"file_path": "/regular/SKILL.md"}')) == "Lendo arquivo SKILL.md"
    assert activity_for_item(item("tool_call", "Read", raw={"item": {"arguments": {"path": path}}})) == "Usando skill: writing-plans"
