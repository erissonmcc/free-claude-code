"""Codex-specific model policy and native catalog serialization."""

import copy
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from free_claude_code.application.model_catalog import (
    CatalogModel,
    context_window_for_client,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.harnesses.model_policy import (
    DEFAULT_REASONING_LEVEL,
    SUPPORTED_REASONING_LEVELS,
    reasoning_levels,
)

CODEX_BASE_INSTRUCTIONS = (
    "You are Codex, a coding agent. Help the user understand, modify, test, "
    "and review code in their workspace. Follow the user's instructions, use "
    "tools when needed, and communicate concise progress and verification. "
    "For multi-step tasks or whenever the user asks for steps or a checklist, "
    "use the update_plan tool to maintain live step progress in the UI."
)


# Native Codex catalog fields for Astra 6.3, extracted from the official client
# (persistent turn budget, instructions, async/clock tools, unified_exec, and
# code_mode_only). Top-level FCC gateway tools (Skill, video_*, compose_message)
# are injected into body["tools"] independently of additional_tools.
_ASTRA_63_NATIVE: JsonObject = json.loads(
    (Path(__file__).parent / "data" / "codex_astra_63_native.json").read_text("utf-8")
)
_UNSUPPORTED_NATIVE_TOOLS = frozenset({"literature_search_query"})


def _model_instructions(slug: str) -> str:
    return CODEX_BASE_INSTRUCTIONS


@dataclass(frozen=True, slots=True)
class CodexModel:
    model: CatalogModel
    priority: int
    reasoning_levels: tuple[str, ...]
    default_reasoning_level: str | None


def project_codex_models(models: Sequence[CatalogModel]) -> tuple[CodexModel, ...]:
    return tuple(
        CodexModel(
            model=model,
            priority=priority,
            reasoning_levels=reasoning_levels(model),
            default_reasoning_level=(
                DEFAULT_REASONING_LEVEL
                if model.supports_reasoning is not False
                else None
            ),
        )
        for priority, model in enumerate(models)
    )


def build_codex_model_catalog(models: Sequence[CatalogModel]) -> JsonObject:
    """Serialize already ordered application records for Codex."""
    return {
        "models": [codex_model_entry(model) for model in project_codex_models(models)]
    }


def codex_model_entry(model: CodexModel) -> JsonObject:
    candidate = model.model
    supports_reasoning = bool(model.reasoning_levels)
    input_modalities = candidate.input_modalities
    if input_modalities is None or ModelInputModality.TEXT not in input_modalities:
        input_modalities = frozenset({ModelInputModality.TEXT})
    context_window = candidate.codex_context_window or context_window_for_client(candidate)
    supports_fast = candidate.wire_slug.startswith("openai/")
    entry: JsonObject = {
        "slug": candidate.wire_slug,
        "display_name": candidate.display_name,
        "description": "Free Claude Code provider model",
        "supported_reasoning_levels": [
            {"effort": effort, "description": SUPPORTED_REASONING_LEVELS[effort]}
            for effort in model.reasoning_levels
        ],
        "shell_type": "shell_command",
        "visibility": "list",
        "supported_in_api": True,
        "priority": model.priority,
        "additional_speed_tiers": ["fast"] if supports_fast else [],
        "service_tiers": (
            [{"id": "priority", "name": "Fast", "description": "Fast processing"}]
            if supports_fast
            else []
        ),
        "base_instructions": _model_instructions(candidate.wire_slug),
        "supports_reasoning_summaries": supports_reasoning,
        "support_verbosity": True,
        "default_verbosity": "low",
        "apply_patch_tool_type": "freeform",
        "web_search_tool_type": "text_and_image",
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "supports_parallel_tool_calls": True,
        "supports_image_detail_original": True,
        "context_window": context_window,
        "max_context_window": context_window,
        "effective_context_window_percent": 95,
        "experimental_supported_tools": [],
        "input_modalities": [
            modality.value
            for modality in ModelInputModality
            if modality in input_modalities
        ],
        "supports_search_tool": True,
        "use_responses_lite": "persistent" in model.reasoning_levels,
    }
    if "persistent" in model.reasoning_levels:
        native = copy.deepcopy(_ASTRA_63_NATIVE)
        if candidate.persistent_minutes is not None:
            minutes = candidate.persistent_minutes
            if not 1 <= minutes <= 1440:
                raise ValueError("Persistent duration must be 1 to 1440 minutes.")
            budget = native["model_messages"]["persistent_turn_budget"]
            budget["budget_seconds"] = minutes * 60
            budget["refresh_interval_seconds"] = minutes * 30
            duration = f"{minutes // 60}-hour" if minutes % 60 == 0 else f"{minutes}-minute"
            budget["instructions"] = budget["instructions"].replace("24-hour", duration)
        entry.update(native)
        disable_code_mode = os.environ.get("FCC_CODEX_DISABLE_CODE_MODE", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        excluded = _UNSUPPORTED_NATIVE_TOOLS
        if disable_code_mode:
            excluded = excluded | {"multi_agent_v2_in_code_mode"}
        else:
            entry["shell_type"] = "unified_exec"
            entry["tool_mode"] = "code_mode_only"
            entry["multi_agent_version"] = "v2"
            entry["multi_agent_reasoning_effort"] = "xhigh"
        entry["experimental_supported_tools"] = [
            tool
            for tool in entry["experimental_supported_tools"]
            if tool not in excluded
        ]
    if supports_reasoning:
        entry["default_reasoning_level"] = model.default_reasoning_level
        entry["default_reasoning_summary"] = "auto"
    return entry
