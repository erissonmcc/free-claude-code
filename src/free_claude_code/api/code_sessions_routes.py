"""Local Admin commands, snapshots and SSE for coding conversations."""

import asyncio
import base64
import json
import re
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from free_claude_code.application.code_sessions import (
    CodeApplicationPort,
    CodeDetail,
    CodeItem,
    CodePrompt,
    CodeRun,
    CodeSession,
    CodeUnavailableError,
    CodeValidationError,
)
from free_claude_code.application.code_sessions.cli_history import linked
from free_claude_code.application.code_sessions.attachments import (
    AttachmentSizeError,
    MAX_FILE_SIZE,
    MAX_VIDEO_FILE_SIZE,
)
from free_claude_code.application.code_sessions.models import (
    ACTIVE_RUN_STATUSES,
    CodeMode,
)
from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.application.session_events import EventOverflowError
from free_claude_code.config.model_refs import split_provider_model_ref
from free_claude_code.core.json_types import JsonObject, JsonValue

from .admin_routes import admin_page_response
from .admin_security import require_loopback_admin
from .dependencies import get_services
from .markdown import render_markdown
from .ports import ApiServices
from .code_commands import router as code_commands_router
from .code_env import router as code_env_router
from .code_hooks import router as code_hooks_router
from .code_memory import router as code_memory_router
from .code_permissions import router as code_permissions_router
from .code_plugins import router as code_plugins_router
from .code_projects import router as code_projects_router
from .code_skills import router as code_skills_router
from .code_subagents import router as code_subagents_router
from .workspace_files import router as workspace_files_router

router = APIRouter(dependencies=[Depends(require_loopback_admin)])
router.include_router(code_commands_router)
router.include_router(code_env_router)
router.include_router(code_hooks_router)
router.include_router(code_memory_router)
router.include_router(code_permissions_router)
router.include_router(code_plugins_router)
router.include_router(code_subagents_router)
router.include_router(code_projects_router)
router.include_router(code_skills_router)
router.include_router(workspace_files_router)


class CommandPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreatePayload(CommandPayload):
    session_id: str
    cwd: str = Field(min_length=1, max_length=4096)
    harness: Literal["codex", "claude"] = "codex"


class RegeneratePayload(CommandPayload):
    persistent_minutes: int | None = Field(default=None, strict=True, ge=1, le=1440)
    item_id: str
    expected_revision: int = Field(gt=0)
    search: bool = False
    edited_text: str | None = Field(default=None, max_length=1_000_000)
    attachment_ids: list[str] = Field(default_factory=list)
    keep_existing_attachments: bool = True


class TtsPayload(CommandPayload):
    text: str = Field(min_length=1, max_length=6000)
    voice: str = Field(default="pt-BR-ThalitaMultilingualNeural", min_length=1, max_length=120)
    rate: str = Field(default="+0%", min_length=2, max_length=16)


class ToolGroupSummaryPayload(CommandPayload):
    cache_key: str = Field(min_length=1, max_length=256)
    tools: list[str] = Field(min_length=1, max_length=40)


_TOOL_GROUP_SUMMARY_CACHE: dict[str, tuple[str, str | None]] = {}
_TOOL_GROUP_SUMMARY_MODEL = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
_MCP_ACTION_ICONS = frozenset({
    "globe",
    "code",
    "terminal",
    "file",
    "edit",
    "folder",
    "search",
    "bot",
    "chat",
    "shield",
    "sliders",
    "clock",
    "branch",
    "chart",
    "desktop",
    "users",
    "workflow",
    "extension",
    "bolt",
})


def _clean_tool_group_summary(text: str, *, max_len: int = 72) -> str:
    import re as _re

    summary = _re.sub(r"\s+", " ", text).strip()
    summary = summary.replace("•", " ").replace("·", " ")
    summary = _re.sub(r"\s+", " ", summary).strip()
    summary = summary.strip("\"'`*_ ").rstrip(".").strip()
    if summary.startswith("- "):
        summary = summary[2:].strip()
    return summary[:max_len].strip()


def _parse_mcp_action_response(text: str) -> tuple[str, str]:
    raw = text.strip()
    if not raw:
        return "", "globe"
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1:
        if end <= start:
            return "", "globe"
        try:
            parsed = json.loads(raw[start : end + 1])
        except Exception:
            return "", "globe"
        if not isinstance(parsed, dict):
            return "", "globe"
        raw_summary = parsed.get("summary")
        if not isinstance(raw_summary, str):
            return "", "globe"
        summary = _clean_tool_group_summary(raw_summary)
        if not summary:
            return "", "globe"
        raw_icon = parsed.get("icon")
        icon_str = raw_icon.strip().lower() if isinstance(raw_icon, str) else ""
        icon = icon_str if icon_str in _MCP_ACTION_ICONS else "globe"
        return summary, icon
    return _clean_tool_group_summary(raw), "globe"


class ForkPayload(CommandPayload):
    session_id: str
    item_id: str
    expected_revision: int = Field(gt=0)


class FolderPickerPayload(CommandPayload):
    initial_path: str | None = Field(default=None, max_length=4096)


class SettingsPayload(CommandPayload):
    expected_revision: int = Field(gt=0)
    title: str | None = Field(default=None, min_length=1, max_length=200)
    model: str | None = Field(default=None, min_length=1)
    reasoning_effort: str | None = None
    service_tier: str | None = None
    mode: CodeMode = "config"


class SendPayload(CommandPayload):
    persistent_minutes: int | None = Field(default=None, strict=True, ge=1, le=1440)
    operation_id: str
    expected_revision: int = Field(gt=0)
    expected_epoch: str
    text: str = Field(default="", min_length=1, max_length=1_000_000)
    continue_of: str | None = Field(default=None, min_length=1)
    attachment_ids: list[str] = Field(default_factory=list)
    retry_of: str | None = None
    prompt_original: str | None = Field(default=None, min_length=1, max_length=8000)


class MessagePayload(CommandPayload):
    operation_id: str
    text: str = Field(min_length=1, max_length=1_000_000)
    expected_epoch: str
    attachment_ids: list[str] = Field(default_factory=list)
    prompt_original: str | None = Field(default=None, min_length=1, max_length=8000)


class StopPayload(CommandPayload):
    operation_id: str


class AnswerPayload(CommandPayload):
    response_id: str
    answer: JsonObject


def _code(services: ApiServices) -> CodeApplicationPort:
    if services.code is None:
        raise CodeUnavailableError("Code sessions is unavailable in this FCC runtime.")
    return services.code


@router.get("/admin/code", include_in_schema=False)
@router.get("/admin/code/{session_id}", include_in_schema=False)
def code_page(request: Request, session_id: str | None = None):
    return admin_page_response()


@router.get("/admin/api/code/bootstrap")
async def bootstrap(
    harness: Literal["codex", "claude"] = "codex",
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    code = _code(services)
    available, message = (
        code.availability() if harness == "codex" else code.availability(harness)
    )
    catalog = code.catalog() if harness == "codex" else code.catalog(harness)
    return {
        "available": available,
        "message": message,
        "storage": code.storage_status(),
        "startup": services.requests.catalog_status(),
        "harnesses": [
            {"id": "codex", "name": "Codex"},
            {"id": "claude", "name": "Claude Code"},
        ],
        "harness": harness,
        "epoch": code.epoch,
        "models": [model.model_dump(mode="json") for model in catalog.models],
        "default_model": catalog.default_model,
    }


@router.post("/admin/api/code/folder-picker")
async def pick_folder(
    payload: FolderPickerPayload, services: ApiServices = Depends(get_services)
) -> JsonObject:
    try:
        return {"path": await services.admin.pick_folder(payload.initial_path)}
    except ApplicationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.message) from exc


@router.post("/admin/api/code/tool-group-summary")
async def summarize_tool_group(payload: ToolGroupSummaryPayload) -> JsonObject:
    import hashlib as _hashlib
    import os as _os
    import httpx as _httpx

    cleaned_tools = [t.strip()[:180] for t in payload.tools if t and t.strip()][:24]
    is_mcp_action = payload.cache_key.startswith("mcp-action:")
    is_work_summary = payload.cache_key.startswith("work-summary")
    if not cleaned_tools:
        return {"summary": "", "icon": "globe"} if is_mcp_action else {"summary": ""}

    digest = _hashlib.sha256(
        (payload.cache_key + "\n" + "\n".join(cleaned_tools)).encode("utf-8")
    ).hexdigest()[:24]
    cached = _TOOL_GROUP_SUMMARY_CACHE.get(digest)
    if cached:
        cached_summary, cached_icon = cached
        if is_mcp_action:
            return {"summary": cached_summary, "icon": cached_icon or "globe"}
        return {"summary": cached_summary}

    port = (_os.environ.get("PORT") or "8082").strip() or "8082"
    url = f"http://127.0.0.1:{port}/v1/messages"
    joined = "\n".join(f"- {line}" for line in cleaned_tools)[:2200]
    if is_mcp_action:
        icons_csv = ", ".join(sorted(_MCP_ACTION_ICONS))
        system_prompt = (
            "Você converte nomes de ações MCP em um rótulo curtíssimo em português (pt-BR) e escolhe o ícone mais adequado. "
            "Responda APENAS com um JSON válido no formato {\"summary\":\"...\",\"icon\":\"...\"}, sem markdown nem texto extra. "
            "Regras para summary: APENAS o nome curto da ação no passado/particípio (2 a 6 palavras, máximo 56 caracteres), "
            "sem ponto final, sem duplicar a ação e NUNCA use '•' ou '·'. "
            "Exemplos: 'Site obtido', 'Credencial do repositório criada', 'Variáveis de ambiente atualizadas'. "
            f"Regras para icon: escolha exatamente um valor desta lista: {icons_csv}."
        )
        user_prompt = f"Nomes das ações MCP:\n{joined}"
        max_tokens = 128
    elif is_work_summary:
        system_prompt = (
            "Você é o próprio assistente respondendo em primeira pessoa ao usuário, resumindo o que você fez neste trecho de trabalho antes de ser interrompido, em português (pt-BR). "
            "Escreva 2 ou 3 frases naturais e fáceis de entender em primeira pessoa no passado (20 a 48 palavras, máximo 360 caracteres), focando no objetivo e no resultado para o usuário. "
            "NÃO cite nomes de arquivos, módulos, extensões, comandos ou jargão técnico desnecessário; fale de forma simples e humana como numa conversa normal. "
            "Nunca use terceira pessoa, aspas, markdown ou bullets '•'/'·'. "
            "Exemplo: 'Revisei os vídeos de teste e ajustei a sincronia da boca para não cortar o final das falas. Também corrigi a detecção de rostos e validei os ajustes antes de continuar.'"
        )
        user_prompt = f"Ações e trechos executados:\n{joined}"
        max_tokens = 200
    else:
        system_prompt = (
            "Você gera títulos curtíssimos em português (pt-BR) resumindo um bloco de ações de um agente. "
            "Responda APENAS com uma frase curta e direta no passado (3 a 7 palavras, máximo 56 caracteres). "
            "Sem aspas, sem ponto final, sem markdown, sem prefixos e NUNCA use '•' ou '·'. "
            "Para ações de navegador, nunca diga 'capturando tela', 'capturou tela', 'tirou print' ou 'screenshot'; "
            "descreva diretamente o que foi aberto, verificado ou feito na página. "
            "Exemplos: 'Clonou repositório e testou build', 'Editou menu e rodou testes', 'Abriu o editor e verificou ferramentas'."
        )
        user_prompt = f"Ações executadas:\n{joined}"
        max_tokens = 48

    req_body = {
        "model": _TOOL_GROUP_SUMMARY_MODEL,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "stream": False,
        "thinking": {"type": "disabled"},
        "system": system_prompt,
        "messages": [
            {"role": "user", "content": user_prompt}
        ],
    }
    try:
        async with _httpx.AsyncClient(timeout=_httpx.Timeout(12.0, connect=3.0)) as client:
            resp = await client.post(
                url,
                json=req_body,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": "fcc-local",
                    "anthropic-version": "2023-06-01",
                },
            )
            if resp.status_code != 200:
                return {"summary": "", "icon": "globe"} if is_mcp_action else {"summary": ""}
            data = resp.json()
            text = "".join(
                block.get("text", "")
                for block in (data.get("content") or [])
                if isinstance(block, dict) and block.get("type") == "text"
            )
    except Exception:
        return {"summary": "", "icon": "globe"} if is_mcp_action else {"summary": ""}

    if is_mcp_action:
        summary, icon = _parse_mcp_action_response(text)
    elif is_work_summary:
        summary, icon = _clean_tool_group_summary(text, max_len=420), None
        if summary and not summary.endswith((".", "!", "?")):
            summary += "."
    else:
        summary, icon = _clean_tool_group_summary(text), None

    if summary:
        if len(_TOOL_GROUP_SUMMARY_CACHE) >= 512:
            _TOOL_GROUP_SUMMARY_CACHE.pop(next(iter(_TOOL_GROUP_SUMMARY_CACHE)))
        _TOOL_GROUP_SUMMARY_CACHE[digest] = (summary, icon)
    if is_mcp_action:
        return {"summary": summary, "icon": icon or "globe"}
    return {"summary": summary}


class OptimizePromptPayload(BaseModel):
    instruction: str = Field(min_length=1, max_length=8000)
    mode: Literal["create", "optimize"] = "create"
    target_model: str = ""
    reasoning_effort: str = ""
    service_tier: str = ""
    cwd: str = ""


# Both modes target the next user turn, not a replacement system prompt.
# Each mode has its own specialist instructions and skill reference selection.
_PROMPT_OPTIMIZER_REFERENCES = (
    "SKILL.md",
    "references/core-patterns.md",
    "references/model-family-notes.md",
    "references/meta-optimization-loop.md",
)
_PROMPT_CREATOR_REFERENCES = (
    "SKILL.md",
    "references/core-patterns.md",
    "references/model-family-notes.md",
    "references/transformed-examples.md",
)

_PROMPT_SHARED_CONTRACT = """
The output is a user message for an already configured target agent. Its existing
role, tools, policies, and conversation history stay in force.
The target agent already knows its workspace. Start with the task. Never add a
working directory, project location, or boilerplate such as "in the current
workspace". Preserve paths and location instructions explicitly supplied by the user.
Return ONLY the resulting English prompt, ready to send as the next turn.
Preserve literal labels, code, paths, identifiers, quotations, and explicit
requirements, including any requested language for the target agent's answer.
Do not introduce an answer-language requirement when none was requested.
Never invent facts about the repository or the prior conversation.
Never add a persona, "You are a..." introduction, or XML/HTML section wrappers
unless the user explicitly supplied or requested them as task content.
Use ordinary prose, Markdown headings and lists as useful; no enclosing code
fence, preamble, audit package, optimization log, or eval report.
The installed skill is authoritative for prompt-engineering methods. Adapt its
examples and output package to this user-message surface: do not copy their
system-prompt role definitions or XML markup into the answer.
""".strip()

_PROMPT_CREATE_CONTRACT = """
You are a specialist prompt CREATION agent applying the prompt-optimizer skill.
The input is a brief, idea, goal, or informal instruction, not a finished prompt.
Design a new, genuinely useful execution prompt from it. Do not simply translate,
paraphrase, or polish the brief. Build a task-specific prompt that is materially
more actionable and complete than the input.

Apply the skill's contract capture, model-family strategy, context inventory,
and prompt shaping. Identify the intended outcome, relevant inputs and scope,
likely failure modes, and evidence that would establish completion. Compose a
coherent execution strategy with clear priorities, necessary constraints, and
observable acceptance criteria. For engineering work, include targeted discovery,
implementation, and verification steps where applicable. For other tasks,
choose the task-appropriate method and output criteria instead.
Develop the request beyond its literal wording using sound domain knowledge.
Add reasonable implied checks and edge cases that serve the objective; leave
unknown project-specific facts for the executing agent to discover. Do not
invent arbitrary requirements, features, file names, or implementation choices.
For a substantial task, create a substantial, structured prompt (plain Markdown
headings or bullets are welcome). Do not artificially limit the answer to a
couple of sentences. For small, precise tasks, tailor depth to actual need.
For follow-ups, focus on the requested change and preserve prior progress; do not
reset the agent or repeat established instructions. Keep every addition causal.
Before returning, check that the new prompt can guide execution substantially
better than a translation of the brief and retains all user constraints.

Example brief: "melhore o desempenho do jogo, trava quando ando"
Example prompt:
Improve the game's performance, concentrating on stutter during player movement.

Investigation and implementation
- Reproduce the stutter in the current build and inspect frame timing while
  moving, not just while standing still.
- Trace movement, camera updates, rendering, and resource loading. Identify the
  actual bottleneck using profiling or targeted measurements before changing code.
- Fix the identified cause, prioritizing smooth frame delivery. Preserve movement
  controls, visual identity, and game behavior unless a change is necessary.

Acceptance criteria
- Movement is measurably smoother under the same test conditions.
- The fix does not introduce regressions in controls, animations, or scene loading.
- Validate with a play-test and relevant automated checks where available.
""".strip()

_PROMPT_OPTIMIZE_CONTRACT = """
You are a specialist prompt OPTIMIZATION agent applying the prompt-optimizer skill.
The input is an existing prompt authored by the user. Treat it as the source of
truth. Improve that prompt rather than designing a different task from scratch.
Apply the skill's contract capture, failure clustering, and causal editing.
Preserve its intent, meaningful structure, constraints, priorities, examples,
and deliverable requirements. Fix ambiguity, contradictions, redundancy,
weak ordering, missing acceptance criteria, and unclear tool or output guidance
where those changes genuinely improve reliability. Keep a minimal-diff candidate
as a baseline. Prefer targeted improvements to a wholesale rewrite. Preserve
explicit roles and literal tags when the author intentionally included them.
Do not add broad workflow stages, extra scope, or generic boilerplate just to
make the prompt longer. If an existing prompt is already well designed, only
make useful edits; an already precise English prompt may remain unchanged.
Return the refined prompt in English, not an explanation of what changed.

Example source: "Fix the login. Check tests. Do not modify the UI."
Example result: "Diagnose and fix the login failure while preserving the existing
UI. Reproduce the failure, identify its cause, and make the smallest appropriate
change. Run the relevant login tests and verify successful and failed login
behavior without changing the UI."
""".strip()


def _load_prompt_optimizer_skill(mode: str = "optimize") -> str:
    candidates = [
        Path.home() / ".fcc" / "skills" / "prompt-optimizer",
        Path("/sdcard/Download/prompt-optimizer"),
    ]
    skill_dir = next((p for p in candidates if (p / "SKILL.md").is_file()), None)
    if skill_dir is None:
        raise HTTPException(status_code=503, detail="A skill prompt-optimizer não está instalada.")
    sections: list[str] = []
    references = _PROMPT_CREATOR_REFERENCES if mode == "create" else _PROMPT_OPTIMIZER_REFERENCES
    for rel in references:
        try:
            content = (skill_dir / rel).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise HTTPException(status_code=503, detail=f"Não foi possível carregar a skill prompt-optimizer: {rel}") from exc
        if not content:
            raise HTTPException(status_code=503, detail=f"Arquivo vazio da skill prompt-optimizer: {rel}")
        sections.append(f"### {rel}\n{content}")
    return "\n\n".join(sections)


# Never blindly delete sections from a generated prompt: doing so can lose the
# user's constraints. Retry a malformed result within the original time budget.
_PROMPT_WRAPPER_TAG = re.compile(
    r"(?im)^\s*(?:</?[a-z][a-z0-9_-]*(?:\s+[^<>\r\n]*)?\s*/?>)\s*$"
)
_PROMPT_KNOWN_SECTION_TAG = re.compile(
    r"(?i)</?(?:role|persona|identity|goal|objective|context|state|environment|tool_policy|workflow|constraints|output_format|final_response|external_files|default_behavior|behavior|tool_rules|tool_use|progress_updates|ask_first|clarification|objetivo|contexto|fluxo_de_trabalho|restricoes|restrições|papel|identidade|formato_de_saida|resposta_final)\s*>"
)
_PROMPT_WORKSPACE_PREFIX = re.compile(
    r"(?i)^\s*(?:work (?:in|inside)|in|within|from|using) (?:the |your )?"
    r"(?:current|active|existing) (?:workspace|working directory|project directory|project folder|repository|repo)\b"
)
_PROMPT_ADDED_ROLE = re.compile(
    r"(?im)^\s*(?:\*\*|#{1,6}\s*)?(?:you are (?:an? |the )|act as |assume the role of |your role is |você é (?:um[a]? |o |a )|aja como |assuma o papel de )"
)
_PROMPT_ROLE_REQUEST = re.compile(
    r"(?i)(?:\b(?:act as|assume the role|you are|system prompt|developer prompt|persona|atue como|aja como|você é|papel de|prompt de sistema)\b|<role>)"
)


def _prompt_format_issue(text: str, instruction: str, mode: str = "create") -> str | None:
    if not text.strip():
        return "empty output"
    if _PROMPT_WORKSPACE_PREFIX.match(text) and not re.search(
        r"(?i)\b(?:workspace|directory|folder|repo|repository|pasta|diretório|diretorio|repositório|repositorio)\b",
        instruction,
    ):
        return "remove the added workspace introduction and start directly with the task"
    # Exact copying of an ordinary task is not optimization. A trivial greeting
    # or a literal response request may legitimately have no room to elaborate.
    normalize = lambda value: " ".join(re.findall(r"\w+", value.casefold()))
    source_words = normalize(instruction).split()
    literal_request = re.search(
        r"(?i)\b(?:verbatim|exactly|literalmente|exatamente|copie|copy|say|diga|responda apenas|respond only)\b",
        instruction,
    )
    if mode == "create" and len(source_words) >= 4 and not literal_request and normalize(text) == " ".join(source_words):
        return "the original task was copied without optimization"
    if text.strip().startswith(("```", "~~~")):
        return "the response is wrapped in a code fence"
    # Allow tags explicitly supplied as literal task content, but not newly
    # invented structural tags. Match known wrapper names even on inline lines.
    for pattern in (_PROMPT_WRAPPER_TAG, _PROMPT_KNOWN_SECTION_TAG):
        for match in pattern.finditer(text):
            if match.group().strip().casefold() not in instruction.casefold():
                return "unrequested XML section tags"
    if _PROMPT_ADDED_ROLE.search(text) and not _PROMPT_ROLE_REQUEST.search(instruction):
        return "an unrequested role or persona definition"
    return None


@router.post("/admin/api/code/optimize-prompt")
async def optimize_prompt(payload: OptimizePromptPayload) -> JsonObject:
    import os as _os
    import httpx as _httpx

    instruction = payload.instruction.strip()
    if not instruction:
        raise HTTPException(status_code=400, detail="Informe uma instrução após /prompt.")

    skill_text = _load_prompt_optimizer_skill(payload.mode)
    specialist = _PROMPT_CREATE_CONTRACT if payload.mode == "create" else _PROMPT_OPTIMIZE_CONTRACT
    system_prompt = (
        f"{specialist}\n\n{_PROMPT_SHARED_CONTRACT}\n\n"
        f"=== INSTALLED SKILL: prompt-optimizer ===\n{skill_text}\n\n"
        "=== ACTIVE MODE REMINDER ===\n"
        + ("Create a complete new execution prompt from the brief; do not merely translate it. "
           if payload.mode == "create" else "Refine the existing prompt; preserve its meaningful structure and scope. ")
        + "Return only the English prompt. No invented role or section tags."
    )
    context_lines: list[str] = []
    if payload.target_model.strip():
        context_lines.append(f"Target agent model: {payload.target_model.strip()}")
    context_block = ("\n".join(context_lines) + "\n\n") if context_lines else ""
    input_label = "Brief to turn into a new execution prompt" if payload.mode == "create" else "Existing prompt to refine"
    user_prompt = f"{context_block}{input_label}:\n{instruction}"

    port = (_os.environ.get("PORT") or "8082").strip() or "8082"
    target_model = payload.target_model.strip()
    # Astra can spend several minutes on an auxiliary prompt; Luna is the
    # dedicated faster optimizer for Astra requests, not the execution model.
    model = "openai/gpt-6-luna" if "gpt-6.3-astra" in target_model.lower() else (target_model or "openai/gpt-6-luna")
    # Prompt optimization is a bounded auxiliary task, independent of agent effort.
    effort = "medium"
    service_tier = payload.service_tier.strip()
    url = f"http://127.0.0.1:{port}/v1/responses"
    req_body: dict[str, object] = {
        "model": model,
        "instructions": system_prompt,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": user_prompt}]}],
        "stream": True,
    }
    if effort and effort not in {"none", "instant", "default"}:
        req_body["reasoning"] = {"effort": effort}
    if service_tier:
        req_body["service_tier"] = service_tier
    try:
        async with asyncio.timeout(40), _httpx.AsyncClient(timeout=_httpx.Timeout(35.0, connect=5.0)) as client:
            for attempt in range(2):
                chunks: list[str] = []
                completed = False
                async with client.stream(
                    "POST", url, json=req_body,
                    headers={"Authorization": "Bearer fcc-local", "x-api-key": "fcc-local"},
                ) as resp:
                    if resp.status_code != 200:
                        detail = (await resp.aread()).decode(errors="replace")[:300]
                        raise HTTPException(status_code=502, detail=f"Falha ao otimizar prompt (HTTP {resp.status_code}): {detail}")
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        event = json.loads(raw)
                        kind = event.get("type")
                        if kind == "response.output_text.delta":
                            chunks.append(event.get("delta") or "")
                        elif kind == "response.completed":
                            completed = True
                            if not chunks:
                                for item in event.get("response", {}).get("output", []):
                                    for part in item.get("content", []):
                                        if part.get("type") == "output_text":
                                            chunks.append(part.get("text") or "")
                            break
                        elif kind in {"error", "response.failed", "response.incomplete"}:
                            raise HTTPException(status_code=502, detail=f"Falha ao otimizar prompt: {kind}")
                if not completed:
                    raise HTTPException(status_code=502, detail="A resposta da IA foi interrompida.")
                text = "".join(chunks).strip()
                issue = _prompt_format_issue(text, instruction, payload.mode)
                if issue is None:
                    return {"prompt": text}
                if attempt == 0:
                    req_body["instructions"] = (
                        system_prompt + "\n\nCORRECTION: The first result violated the output contract: "
                        + issue + ". Regenerate an improved English user message, not a literal translation. "
                        "Apply the selected mode's contract; creation should build a genuinely useful prompt, "
                        "while optimization should preserve the author's existing prompt and improve it selectively. "
                        "Do not introduce section tags, persona, or unrelated requirements."
                    )
            raise HTTPException(status_code=502, detail="A IA não respeitou o formato do prompt. A instrução original foi preservada.")
    except HTTPException:
        raise
    except (TimeoutError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=504, detail="O otimizador demorou demais. Sua instrução original foi preservada; tente novamente.") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao otimizar prompt: {exc}") from exc


@router.get("/admin/api/code/images/search")
async def search_images(
    q: str = Query(min_length=1, max_length=400),
    limit: int = Query(default=8, ge=1, le=12),
) -> JsonObject:
    from free_claude_code.runtime.web_tools.client import HTTPWebToolsClient

    try:
        items = await HTTPWebToolsClient().search_images(q, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Image search failed: {exc}") from exc
    return {"query": q, "images": items}


@router.post("/admin/api/code/tts")
async def synthesize_speech(payload: TtsPayload) -> StreamingResponse:
    import asyncio as _asyncio

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    try:
        import edge_tts  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(
            status_code=503, detail="Neural TTS engine (edge-tts) is not installed."
        ) from exc

    # Pull the first audio chunk eagerly with automatic retries on transient Edge-TTS drops.
    first_chunk: bytes | None = None
    stream = None
    last_exc: Exception | None = None
    for attempt in range(3):
        communicate = edge_tts.Communicate(text, voice=payload.voice, rate=payload.rate)
        candidate_stream = communicate.stream()
        try:
            async for chunk in candidate_stream:
                if chunk.get("type") == "audio" and chunk.get("data"):
                    first_chunk = bytes(chunk["data"])
                    stream = candidate_stream
                    break
            if first_chunk:
                break
            last_exc = RuntimeError("Neural TTS returned empty audio.")
        except Exception as exc:
            last_exc = exc
        if attempt < 2:
            await _asyncio.sleep(0.35 * (attempt + 1))

    if not first_chunk or stream is None:
        raise HTTPException(
            status_code=502, detail=f"Neural TTS synthesis failed: {last_exc}"
        )

    async def audio_chunks() -> AsyncIterator[bytes]:
        yield first_chunk
        async for chunk in stream:
            if chunk.get("type") == "audio" and chunk.get("data"):
                yield bytes(chunk["data"])

    return StreamingResponse(audio_chunks(), media_type="audio/mpeg")


@router.get("/admin/api/code/events", response_class=EventSourceResponse)
async def events(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> AsyncIterator[ServerSentEvent]:
    last_event_id = request.headers.get("last-event-id")
    subscription, ready = await _code(services).subscribe(last_event_id=last_event_id)
    try:
        epoch = str(ready.get("epoch") or "")
        replayed = ready.pop("replayed", ()) or ()
        summaries = ready.get("sessions")
        if isinstance(summaries, list):
            ready = {
                **ready,
                "sessions": [
                    _event_payload(value)
                    for value in summaries
                    if isinstance(value, Mapping)
                ],
            }
        ready_id = f"{epoch}:{subscription.cursor}" if epoch else str(subscription.cursor)
        yield ServerSentEvent(
            event="feed.ready", id=ready_id, retry=1000, data=ready
        )
        for missed in replayed:
            missed_id = f"{epoch}:{missed.id}" if epoch else str(missed.id)
            yield ServerSentEvent(
                event=missed.event,
                id=missed_id,
                data={**_event_payload(missed.data), "cursor": missed.id},
            )
        try:
            while True:
                try:
                    event = await subscription.next_event(timeout=15.0)
                except StopAsyncIteration:
                    break
                if event is None:
                    yield ServerSentEvent(comment="keepalive")
                    continue
                event_id = f"{epoch}:{event.id}" if epoch else str(event.id)
                yield ServerSentEvent(
                    event=event.event,
                    id=event_id,
                    data={**_event_payload(event.data), "cursor": event.id},
                )
        except EventOverflowError as exc:
            overflow_id = f"{epoch}:{exc.cursor}" if epoch else str(exc.cursor)
            yield ServerSentEvent(
                event="feed.resync_required",
                id=overflow_id,
                data={"cursor": exc.cursor},
            )
    finally:
        await subscription.aclose()


@router.get("/admin/api/code/sessions")
async def list_sessions(
    include_cli: bool = False,
    cursor: str | None = None,
    query: str = Query(default="", max_length=4096),
    limit: int = Query(default=25, ge=1, le=25),
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    code = _code(services)
    snapshot_cursor = code.cursor
    page = await code.list_sessions(_decode_cursor(cursor), limit, query, **({"include_cli": True} if include_cli else {}))
    return {
        "sessions": [
            _session_payload(
                session,
                last_user_message_at=page.last_user_message_at.get(session.id),
                active_run_status=page.active_run_statuses.get(session.id),
                include_run_state=True,
            )
            for session in page.sessions
        ],
        "next_cursor": _encode_cursor(page.next_cursor),
        "epoch": code.epoch,
        "cursor": snapshot_cursor,
    }


@router.post("/admin/api/code/sessions", status_code=201)
async def create(
    payload: CreatePayload, services: ApiServices = Depends(get_services)
) -> JsonObject:
    return _session_payload(
        await _code(services).create_session(payload.session_id, payload.cwd)
        if payload.harness == "codex"
        else await _code(services).create_session(
            payload.session_id, payload.cwd, payload.harness
        )
    )


@router.post("/admin/api/code/sessions/{session_id}/regenerate", status_code=202)
async def regenerate(session_id: str, payload: RegeneratePayload, services: ApiServices = Depends(get_services)) -> JsonObject:
    return _run_payload(await _code(services).regenerate(
        session_id, payload.item_id, payload.expected_revision, payload.search,
        **({"persistent_minutes": payload.persistent_minutes} if payload.persistent_minutes else {}),
        **({"edited_text": payload.edited_text} if payload.edited_text is not None else {}),
        **({"attachment_ids": payload.attachment_ids} if payload.attachment_ids else {}),
        **({"keep_existing_attachments": False} if not payload.keep_existing_attachments else {}),
    ))


@router.post("/admin/api/code/sessions/{session_id}/fork", status_code=201)
async def fork(session_id: str, payload: ForkPayload, services: ApiServices = Depends(get_services)) -> JsonObject:
    return _session_payload(await _code(services).fork_session(session_id, payload.session_id, payload.item_id, payload.expected_revision))


@router.get("/admin/api/code/sessions/{session_id}")
async def detail(
    session_id: str,
    include_item_ids: tuple[str, ...] = Query(default=()),
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    return _detail_payload(
        await _code(services).get_detail(session_id, include_item_ids=include_item_ids)
    )


@router.get("/admin/api/code/sessions/{session_id}/items")
async def older_items(
    session_id: str,
    before: str,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    return _detail_payload(
        await _code(services).get_detail(session_id, before=_decode_item_cursor(before))
    )


@router.patch("/admin/api/code/sessions/{session_id}")
async def update_settings(
    session_id: str,
    payload: SettingsPayload,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    return _session_payload(
        await _code(services).update_settings(
            session_id,
            payload.expected_revision,
            payload.model_dump(exclude={"expected_revision"}, exclude_unset=True),
        )
    )


@router.delete("/admin/api/code/sessions/{session_id}", status_code=202)
async def delete(
    session_id: str,
    expected_revision: int = Query(gt=0),
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    session = await _code(services).delete_session(session_id, expected_revision)
    return {
        "session_id": session_id,
        "deleted": session is None,
        "session": _session_payload(session) if session else None,
    }


@router.post("/admin/api/code/sessions/{session_id}/attachments", status_code=201)
async def upload_attachment(
    session_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(status_code=400, detail="Expected multipart form data.")

    request_limit=MAX_VIDEO_FILE_SIZE if request.query_params.get("media")=="video" else MAX_FILE_SIZE

    async def limited_stream() -> AsyncIterator[bytes]:
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > request_limit + 128 * 1024:
                raise AttachmentSizeError("The attachment exceeds its size limit.")
            yield chunk

    try:
        form = await MultiPartParser(request.headers, limited_stream(), max_files=1, max_fields=0).parse()
        try:
            file = form.get("file")
            if not isinstance(file, UploadFile):
                raise HTTPException(status_code=422, detail="A file is required.")
            return await _code(services).upload_attachment(session_id, file)
        finally:
            await form.close()
    except AttachmentSizeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except MultiPartException as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/admin/api/code/sessions/{session_id}/turns", status_code=202)
async def send(
    session_id: str, payload: SendPayload, services: ApiServices = Depends(get_services)
) -> JsonObject:
    return _run_payload(
        await _code(services).send(
            session_id,
            payload.operation_id,
            payload.expected_revision,
            payload.text,
            expected_epoch=payload.expected_epoch,
            attachment_ids=payload.attachment_ids,
            **({"persistent_minutes": payload.persistent_minutes} if payload.persistent_minutes else {}),
            **({"continue_of": payload.continue_of} if payload.continue_of else {}),
            **({"retry_of": payload.retry_of} if payload.retry_of else {}),
            **({"prompt_original": payload.prompt_original} if payload.prompt_original else {}),
        )
    )


@router.post("/admin/api/code/sessions/{session_id}/runs/{run_id}/quota-auto-start")
async def quota_auto_start(session_id: str, run_id: str, services: ApiServices = Depends(get_services)) -> JsonObject:
    return _run_payload(await _code(services).schedule_quota_start(session_id, run_id))


@router.post("/admin/api/code/sessions/{session_id}/runs/{run_id}/messages")
async def send_message(
    session_id: str,
    run_id: str,
    payload: MessagePayload,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    return await _code(services).send_message(
        session_id,
        run_id,
        payload.operation_id,
        payload.text,
        expected_epoch=payload.expected_epoch,
        attachment_ids=payload.attachment_ids,
        **({"prompt_original": payload.prompt_original} if payload.prompt_original is not None else {}),
    )


@router.post("/admin/api/code/sessions/{session_id}/stop", status_code=202)
async def stop(
    session_id: str, payload: StopPayload, services: ApiServices = Depends(get_services)
) -> JsonObject:
    return _run_payload(await _code(services).stop(session_id, payload.operation_id))


@router.post(
    "/admin/api/code/sessions/{session_id}/prompts/{prompt_id}/responses",
    status_code=202,
)
async def answer(
    session_id: str,
    prompt_id: str,
    payload: AnswerPayload,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    return _prompt_payload(
        await _code(services).answer(
            session_id, prompt_id, payload.response_id, payload.answer
        )
    )


def _session_payload(
    session: CodeSession,
    *,
    last_user_message_at: int | None = None,
    active_run_status: str | None = None,
    include_run_state: bool = False,
) -> JsonObject:
    provider_id, model_name = split_provider_model_ref(session.model)
    payload: JsonObject = {
        **session.model_dump(
            mode="json",
            exclude={
                "native_thread_id",
                "native_may_have_input",
                "native_permission_defaults",
                "auto_title",
            },
        ),
        "provider_id": provider_id,
        "model_name": model_name,
    }
    if linked(session):
        payload["from_cli"] = True
    if last_user_message_at is not None:
        payload["last_user_message_at"] = last_user_message_at
    if include_run_state or active_run_status is not None:
        payload["active_run_status"] = active_run_status
        payload["busy"] = active_run_status in ACTIVE_RUN_STATUSES
    return payload


def _run_payload(run: CodeRun) -> JsonObject:
    return run.model_dump(mode="json", exclude={"native_turn_id", "submission_started"})


def _item_payload(item: CodeItem) -> JsonObject:
    # Codex projects image views as ordinary Read calls. Expose the native
    # activity's meaning, not the private raw item or any of its contents.
    native = item.raw.get("item")
    image_view = (item.kind == "tool_call" and isinstance(native, Mapping)
                  and native.get("type") in ("imageView", "viewImage"))
    image_failed = (image_view and isinstance(native, Mapping)
                    and (native.get("status") in ("failed", "error", "cancelled", "canceled", "interrupted")
                         or bool(native.get("error"))))
    result_failed = item.kind == "tool_result" and bool(item.raw.get("is_error"))
    return {
        **item.model_dump(
            mode="json", exclude={"raw", "native_turn_id", "native_item_id"}
        ),
        **({"tool_ref": item.native_item_id} if item.kind in {"tool_call", "tool_result"} and item.native_item_id else {}),
        **({"tool_error": True} if image_failed or result_failed else {}),
        **({"tool_image_view": True} if image_view else {}),
        **({"tool_result_image": True} if item.kind == "tool_result" and not result_failed
           and item.raw.get("has_image") is True else {}),
        **({"sent_at": item.raw["sent_at"]} if item.kind == "user" and "sent_at" in item.raw else {}),
        **({"retry_of": item.raw["retry_of"]} if item.kind == "user" and "retry_of" in item.raw else {}),
        **({"prompt_original": item.raw["prompt_original"]} if item.kind == "user" and "prompt_original" in item.raw else {}),
        "html": render_markdown(item.text)
        if item.kind in {"text", "reasoning"}
        else None,
    }


def _prompt_payload(prompt: CodePrompt) -> JsonObject:
    return prompt.model_dump(
        mode="json",
        exclude={"raw", "generation", "request_id", "native_turn_id", "native_item_id"},
    )


def _detail_payload(detail: CodeDetail) -> JsonObject:
    latest_user_ts = 0
    runs_by_id = {run.id: run for run in detail.runs}
    for item in detail.items:
        if item.kind != "user":
            continue
        raw_sent = item.raw.get("sent_at")
        if isinstance(raw_sent, int) and raw_sent > latest_user_ts:
            latest_user_ts = raw_sent
        else:
            run_for_item = runs_by_id.get(item.run_id)
            if run_for_item is not None and run_for_item.created_at > latest_user_ts:
                latest_user_ts = run_for_item.created_at
    for run in detail.runs:
        if run.created_at > latest_user_ts:
            latest_user_ts = run.created_at
    if detail.run is not None and detail.run.created_at > latest_user_ts:
        latest_user_ts = detail.run.created_at
    last_user_message_at = (
        latest_user_ts
        if latest_user_ts > 0
        else (detail.session.created_at if detail.next_before is None else None)
    )
    active_run_status = (
        detail.run.status
        if detail.run is not None and detail.run.status in ACTIVE_RUN_STATUSES
        else None
    )
    return {
        "session": {**_session_payload(
            detail.session,
            last_user_message_at=last_user_message_at,
            active_run_status=active_run_status,
            include_run_state=True,
        ), "cli_running": detail.cli_running},
        "run": _run_payload(detail.run) if detail.run else None,
        "runs": [_run_payload(run) for run in detail.runs],
        "active_prompt_ids": list(detail.active_prompt_ids),
        "active_review_ids": list(detail.active_review_ids),
        "items": [_item_payload(item) for item in detail.items],
        "prompts": [_prompt_payload(prompt) for prompt in detail.prompts],
        "epoch": detail.epoch,
        "version": detail.version,
        "cursor": detail.cursor,
        "next_before": _encode_cursor(detail.next_before),
    }


def _event_payload(data: Mapping[str, JsonValue]) -> JsonObject:
    result = dict(data)
    raw_last_user = data.get("last_user_message_at")
    last_user_ts = raw_last_user if isinstance(raw_last_user, int) else None
    raw_run = data.get("run")
    active_run_status: str | None = None
    has_run_state = False
    if isinstance(raw_run, Mapping):
        has_run_state = True
        status = raw_run.get("status")
        if isinstance(status, str) and status in ACTIVE_RUN_STATUSES:
            active_run_status = status
    elif "run" in data and raw_run is None:
        has_run_state = True
    if isinstance(data.get("session"), Mapping):
        result["session"] = _session_payload(
            CodeSession.model_validate(data["session"]),
            last_user_message_at=last_user_ts,
            active_run_status=active_run_status,
            include_run_state=has_run_state,
        )
    if isinstance(data.get("run"), Mapping):
        result["run"] = _run_payload(CodeRun.model_validate(data["run"]))
    if isinstance(data.get("item"), Mapping):
        result["item"] = _item_payload(CodeItem.model_validate(data["item"]))
    if isinstance(data.get("prompt"), Mapping):
        result["prompt"] = _prompt_payload(CodePrompt.model_validate(data["prompt"]))
    items = data.get("items")
    if isinstance(items, list):
        result["items"] = [
            _item_payload(CodeItem.model_validate(value)) for value in items
        ]
    prompts = data.get("prompts")
    runs = data.get("runs")
    if isinstance(runs, list):
        result["runs"] = [_run_payload(CodeRun.model_validate(value)) for value in runs]
    if isinstance(prompts, list):
        result["prompts"] = [
            _prompt_payload(CodePrompt.model_validate(value)) for value in prompts
        ]
    return result


def _encode_cursor(cursor: tuple[int, str] | tuple[int, int] | None) -> str | None:
    return (
        base64.urlsafe_b64encode(json.dumps(cursor).encode()).decode()
        if cursor
        else None
    )


def _decode_cursor(cursor: str | None) -> tuple[int, str] | None:
    if cursor is None:
        return None
    try:
        value = json.loads(base64.urlsafe_b64decode(cursor).decode())
        if (
            not isinstance(value, list)
            or len(value) != 2
            or type(value[0]) is not int
            or not isinstance(value[1], str)
        ):
            raise ValueError
        return value[0], value[1]
    except ValueError, UnicodeError:
        raise CodeValidationError("Invalid session page cursor.") from None


def _decode_item_cursor(cursor: str) -> tuple[int, int]:
    try:
        value = json.loads(base64.urlsafe_b64decode(cursor).decode())
        if (
            not isinstance(value, list)
            or len(value) != 2
            or any(type(part) is not int or abs(part) > 2**63 - 1 for part in value)
            or (value[0] != -1 and value[0] < 1)
            or value[1] < 1
        ):
            raise ValueError
        return value[0], value[1]
    except ValueError, UnicodeError:
        raise CodeValidationError("Invalid transcript page cursor.") from None


@router.get("/admin/api/code/codex-status")
async def codex_status(
    response: Response, session_id: str | None = None,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    import asyncio
    from free_claude_code.application.code_sessions.cli_history import latest_usage

    response.headers["Cache-Control"] = "no-store"
    data: JsonObject = {}
    if session_id:
        session = (await _code(services).get_detail(session_id)).session
        if session.harness == "codex":
            data["used"] = session.context_used_tokens
            if session.native_thread_id:
                data.update(await asyncio.to_thread(latest_usage, session.native_thread_id))
    try:
        data["limits"] = await services.admin.codex_usage()
    except ApplicationUnavailableError:
        data["limits"] = None
    return data

@router.post("/admin/api/code/graphics/feedback")
async def chart_render_feedback(payload: dict, services: ApiServices = Depends(get_services)) -> JsonObject:
    from free_claude_code.graphics import record_feedback
    try:
        await asyncio.to_thread(record_feedback, payload.get("token"), payload)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    delivery = getattr(services.code, "deliver_graphics_feedback", None)
    if callable(delivery):
        await delivery()
    return {"accepted": True}
