"""Public, short progress labels from observable execution events.

Never reads assistant message content or raw reasoning text. Only explicit
metadata supplied for tools and their observable start/finish is used.
"""

import json
import re
from pathlib import PurePath
from typing import Any
from urllib.parse import urlparse

from .models import ItemUpdate

_TOOL_LABELS = {
    "Read": "Lendo arquivo", "FileRead": "Lendo arquivo", "Write": "Criando arquivo",
    "FileWrite": "Criando arquivo", "Edit": "Ajustando arquivo", "FileEdit": "Ajustando arquivo",
    "MultiEdit": "Refinando arquivos", "Grep": "Investigando o código",
    "Glob": "Procurando arquivos", "LS": "Listando arquivos", "WebSearch": "Pesquisando na internet",
    "WebFetch": "Consultando página", "Task": "Executando tarefa",
    "TaskOutput": "Acompanhando tarefa", "BashOutput": "Verificando processo em execução",
    "Bash": "Executando comando", "Agent": "Executando agente",
}
_PHONE_TOOL_NAMES = {
    "read_file": "Read", "write_file": "Write", "edit_file": "Edit",
    "search_files": "Grep", "run_command": "Bash", "list_directory": "LS",
    "find_files": "Glob",
}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _description(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = re.sub(r"\s+", " ", value).strip(" .…•-\n\r\t")
    if (not 8 <= len(value) <= 120 or "http://" in value.lower()
            or "https://" in value.lower()
            or re.search(r"(?i)(api[_-]?key|password|secret|token)\s*[:=]", value)):
        return ""
    return value


def _filename(value: Any) -> str:
    if not isinstance(value, str) or not 1 <= len(value) < 220:
        return ""
    name = PurePath(value.replace("\\", "/")).name
    return name if re.fullmatch(r"[\w. -]{1,65}", name) else ""


def _tool_input(update: ItemUpdate) -> dict[str, Any]:
    raw = _dict(update.raw)
    value = raw.get("input")
    if not isinstance(value, dict):
        value = _dict(raw.get("item")).get("arguments")
    if isinstance(value, dict) and value:
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
    try:
        return _dict(json.loads(update.text)) if len(update.text) < 20000 else {}
    except (ValueError, TypeError):
        return {}


def skill_name(tool: str, values: dict[str, Any]) -> str:
    """Public name from a Skill invocation or an actual SKILL.md path."""
    selected = values.get("skill") if tool == "Skill" else None
    if isinstance(selected, str) and re.fullmatch(r"[a-zA-Z0-9][\w.-]{0,64}", selected):
        return selected
    if tool not in {"Read", "FileRead"}:
        return ""
    location = values.get("file_path") or values.get("path")
    if not isinstance(location, str):
        return ""
    parts = location.replace(chr(92), "/").split("/")
    if len(parts) < 3 or parts[-1].lower() != "skill.md":
        return ""
    try:
        skill_folder = len(parts) - 3 - parts[-3::-1].index("skills")
        name = parts[skill_folder + 1]
    except ValueError:
        return ""
    return name if re.fullmatch(r"[a-zA-Z0-9][\w.-]{0,64}", name) else ""


def activity_for_item(update: ItemUpdate) -> str | None:
    """Return a user-facing activity label, or None for ordinary assistant text."""
    if update.kind == "reasoning":
        return "Analisando os resultados e próximos passos"
    if update.kind == "tool_result":
        # A result is not a new task. Preserve the previous informative label
        # until the SDK reports another actual activity or response phase.
        return None
    if update.kind == "text":
        # This only indicates the observable generation of a chat message.
        # Do not use the actual assistant message as the progress label.
        return "Preparando resposta"
    if update.kind not in {"tool_call", "tool"}:
        return None
    tool = update.title.split("__")[-1] if update.title else ""
    tool = _PHONE_TOOL_NAMES.get(tool, tool)
    values = _tool_input(update)
    skill = skill_name(tool, values)
    if skill:
        return f"Usando skill: {skill}"
    if tool.startswith("desktop_"):
        return _desktop_activity_label(tool, values)
    description = _description(values.get("description") or values.get("activeForm"))
    if description:
        return description
    raw_item = _dict(_dict(update.raw).get("item"))
    if tool in {"Bash", "commandExecution", "Command"}:
        command = str(values.get("command") or raw_item.get("command") or "")[:500]
        if re.search(r"\b(?:pytest|node --test|jest|vitest|npm test|tsc)\b", command):
            return "Executando testes e verificações"
        if re.search(r"\b(?:gradle|gradlew|build-debug|assembleDebug)\b", command):
            return "Compilando o aplicativo"
        if re.search(r"\b(?:git diff|git status)\b", command):
            return "Verificando alterações do código"
        if re.search(r"\b(?:rg|grep|find)\b", command):
            return "Investigando arquivos do projeto"
        return "Executando comando"
    if tool == "fileChange" or tool == "File changes":
        return "Aplicando alterações aos arquivos"
    if tool.startswith("browser_"):
        return _browser_activity_label(tool, values)
    file_name = _filename(values.get("file_path") or values.get("path"))
    action = _TOOL_LABELS.get(tool, "Executando ferramenta")
    if file_name and tool in {"Read", "FileRead", "Write", "FileWrite", "Edit", "FileEdit", "MultiEdit"}:
        return f"{action} {file_name}"
    return action


def _browser_activity_label(tool: str, values: dict[str, Any]) -> str:
    if tool == "browser_navigate":
        raw_url = str(values.get("url") or "").strip()
        host = (urlparse(raw_url).hostname or "").removeprefix("www.") if raw_url else ""
        return f"Abrindo {host}" if host else "Abrindo página"
    if tool == "browser_navigate_back":
        return "Voltando à página anterior"
    if tool in {"browser_click", "browser_mouse_click_xy"}:
        el = re.sub(r"\s+", " ", str(values.get("element") or "")).strip()
        return f"Clicando em {el[:40]}" if el else "Clicando na página"
    if tool in {"browser_hover", "browser_mouse_move_xy"}:
        el = re.sub(r"\s+", " ", str(values.get("element") or "")).strip()
        return f"Apontando para {el[:40]}" if el else "Movendo o cursor"
    if tool in {"browser_drag", "browser_mouse_drag_xy"}:
        return "Arrastando elemento"
    if tool in {"browser_type", "browser_fill_form"}:
        return "Preenchendo formulário"
    if tool == "browser_press_key":
        key = str(values.get("key") or "").strip()
        return f"Pressionando {key[:20]}" if key else "Pressionando tecla"
    if tool == "browser_select_option":
        return "Selecionando opção"
    if tool == "browser_mouse_wheel":
        return "Rolando a página"
    if tool == "browser_take_screenshot":
        return "Observando a página"
    if tool in {"browser_snapshot", "browser_find"}:
        return "Inspecionando a página"
    if tool == "browser_tabs":
        return "Gerenciando abas"
    if tool == "browser_request_takeover":
        return "Aguardando você assumir o controle"
    return "Usando o navegador"


def _desktop_activity_label(tool: str, values: dict[str, Any]) -> str:
    if tool == "desktop_install_app":
        raw_pkgs = values.get("packages")
        if isinstance(raw_pkgs, list):
            pkgs = [str(p).strip() for p in raw_pkgs if str(p).strip()]
            if pkgs:
                preview = ", ".join(pkgs[:3]) + (f" +{len(pkgs) - 3}" if len(pkgs) > 3 else "")
                return f"Instalando {preview}"
        return "Instalando aplicativo Linux"
    if tool == "desktop_run_command":
        return "Executando no Linux ARM"
    if tool == "desktop_launch_app":
        cmd = str(values.get("command") or "").strip().split()
        app = next((tok.rsplit("/", 1)[-1] for tok in cmd if tok != "env" and "=" not in tok), "")
        return f"Abrindo {app[:32]}" if app else "Abrindo aplicativo"
    if tool == "desktop_list_windows":
        return "Verificando janelas"
    if tool == "desktop_focus_window":
        target = str(values.get("titleContains") or "").strip()
        return f"Focando {target[:32]}" if target else "Focando janela"
    if tool == "desktop_close_window":
        target = str(values.get("titleContains") or "").strip()
        return f"Fechando {target[:32]}" if target else "Fechando janela"
    if tool == "desktop_click":
        desc = re.sub(r"\s+", " ", str(values.get("description") or "")).strip()
        return f"Clicando em {desc[:40]}" if desc else "Clicando no aplicativo"
    if tool == "desktop_move":
        return "Movendo o cursor"
    if tool == "desktop_drag":
        return "Arrastando na tela"
    if tool == "desktop_scroll":
        return "Rolando na tela"
    if tool == "desktop_type":
        return "Digitando no aplicativo"
    if tool == "desktop_press_key":
        key = str(values.get("key") or "").strip()
        return f"Pressionando {key[:20]}" if key else "Pressionando tecla"
    if tool == "desktop_screenshot":
        return "Observando o aplicativo"
    if tool == "desktop_request_takeover":
        return "Aguardando você assumir o controle"
    return "Usando aplicativo Linux"


def activity_phase(update: ItemUpdate) -> str | None:
    """A stable phase for the UI. The frontend can age out transient phases."""
    if update.kind in {"tool_call", "tool"}:
        return "tool"
    return {
        "reasoning": "analysis",
        "text": "writing",
    }.get(update.kind)
