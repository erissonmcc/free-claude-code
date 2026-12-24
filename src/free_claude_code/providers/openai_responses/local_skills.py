"""Read-only, gateway-owned skill functions for locally authenticated FCC Codex."""
import json
import re
import shlex
import threading
from pathlib import Path
from urllib.parse import unquote

import yaml

from . import skill_resources

SKILL = "Skill"
LIST = "list_skills"
REFERENCE = "read_skill_reference"
NAMES = frozenset((SKILL, LIST, REFERENCE))
SEGMENT = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}"
NAME = re.compile(rf"{SEGMENT}(?::{SEGMENT})?")
_PREAMBLE = re.compile(r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|$)", re.S | re.M)
_ARG = re.compile(r"(\\)?\$(?:ARGUMENTS\[(\d+)\]|ARGUMENTS(?![\w\[])|(\d+)|([A-Za-z_]\w*))")

MAX_BYTES = 64 * 1024
MAX_SKILLS = 8
MAX_BATCH_BYTES = 2 * MAX_BYTES
MAX_REFERENCES = 16
MAX_REF_BATCH_BYTES = 4 * MAX_BYTES
RULE = (
    "Discover skills using the registered names and descriptions. When a skill applies and is not already "
    "loaded in the current context, call Skill before doing the corresponding work, rather than cat/Bash or an MCP. "
    "Do not call Skill, read_skill_reference, or list_skills again for skills, references, or catalogs already "
    "available in the current context; reload only after compaction or in a fresh subagent context that actually needs them. "
    "Load multiple applicable skills together in one Skill call with skills, in the order needed. "
    "After activation, use read_skill_reference only for files relevant to the task and not yet read in context; "
    "when reading multiple references, batch them in one call with references (across activated skills) or skill + paths. "
    "For composition, read composition.md if indicated; skip theming and motion if not needed. "
    "Follow every mandatory step of every loaded skill. "
    "If the skill requires user approval, show the required proposal, ask explicitly and end the turn; "
    "do not edit, implement or delegate gated work until a later user message explicitly approves "
    "that proposal. General task approval does not count. Higher-priority rules still apply."
)
_ALREADY_LOADED_SKILL = "Skill '{name}' is already loaded in this context. Continue following its instructions."
_ALREADY_LOADED_REF = "Reference '{label}' is already loaded in this context. Continue using it."
_CACHE_LOCK = threading.Lock()
_DIR_CACHE: dict[Path, tuple[int, tuple[Path, ...]]] = {}
_SKILL_CACHE: dict[tuple[Path, str], tuple[int, int, str, dict, str]] = {}
_DIR_CACHE_MAX = 64
_SKILL_CACHE_MAX = 512


def _json(path):
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
        return values if isinstance(values, dict) else {}
    except (OSError, ValueError):
        return {}


def _plugins(home, workspace):
    claude = home / ".claude"
    enabled = _json(claude / "settings.json").get("enabledPlugins", {})
    installed = _json(claude / "plugins/installed_plugins.json").get("plugins", {})
    cache = (claude / "plugins/cache").resolve()
    if not isinstance(enabled, dict) or not isinstance(installed, dict):
        return
    for key, entries in installed.items():
        name = key.split("@", 1)[0]
        if enabled.get(key) is not True or not re.fullmatch(SEGMENT, name):
            continue
        for record in entries if isinstance(entries, list) else []:
            if not isinstance(record, dict):
                continue
            try:
                scope = record.get("scope")
                if scope in {"project", "local"}:
                    project = decode_workspace(record.get("projectPath"))
                    if not project or not workspace or not Path(workspace).resolve().is_relative_to(project):
                        continue
                elif scope != "user":
                    continue
                plugin = Path(record["installPath"]).resolve(strict=True)
                if plugin.is_relative_to(cache) and plugin.is_dir():
                    yield plugin / "skills", name, plugin
            except (KeyError, OSError, TypeError, ValueError, RuntimeError):
                continue


def _roots(workspace):
    home = Path.home()
    if workspace:
        cwd = Path(workspace).resolve()
        for directory in (cwd, *cwd.parents):
            yield directory / ".agents/skills", "", None
            yield directory / ".claude/skills", "", None
            if directory == home or (directory / ".git").exists():
                break
    for root in (".agents/skills", ".claude/skills", ".codex-fcc/skills", ".codex-fcc/skills/.system", ".codex/skills"):
        yield home / root, "", None
    yield from _plugins(home, workspace)


def _read(path):
    with path.open("rb") as file:
        raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Skill exceeds the full-text budget.")
    return raw.decode("utf-8")


def _metadata(raw):
    match = _PREAMBLE.match(raw)
    if not match:
        return {}, raw
    try:
        data = yaml.safe_load(match[1]) if len(match[1]) <= 8192 else {}
    except yaml.YAMLError:
        return {}, raw
    return data if isinstance(data, dict) else {}, raw[match.end():]


def _flag(meta, key):
    return str(meta.get(key, False)).lower() in {"true", "yes", "on", "1"}


def manual_names(manual):
    if isinstance(manual, str):
        return frozenset((manual,))
    return frozenset(manual or ())


def manual_selection(invocation):
    return invocation.get("skill") or tuple(invocation.get("skills", ()))


def _cached_children(root):
    root_mtime = root.stat().st_mtime_ns
    with _CACHE_LOCK:
        entry = _DIR_CACHE.get(root)
        if entry is not None and entry[0] == root_mtime:
            return entry[1]
    children = tuple(sorted(root.iterdir()))
    with _CACHE_LOCK:
        if root not in _DIR_CACHE and len(_DIR_CACHE) >= _DIR_CACHE_MAX:
            _DIR_CACHE.pop(next(iter(_DIR_CACHE)))
        _DIR_CACHE[root] = (root_mtime, children)
    return children


def _cached_skill_entry(manifest, st, folder_name):
    cache_key = (manifest, folder_name)
    sig = (st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        entry = _SKILL_CACHE.get(cache_key)
        if entry is not None and entry[0] == sig[0] and entry[1] == sig[1]:
            return entry[2], dict(entry[3]), entry[4]
    with manifest.open("rb") as file:
        preview = file.read(12288).decode("utf-8", errors="replace")
    meta, body = _metadata(preview)
    body = body[:2048]
    title = meta.get("name", folder_name)
    if not isinstance(title, str) or not re.fullmatch(SEGMENT, title):
        title = folder_name
    with _CACHE_LOCK:
        if cache_key not in _SKILL_CACHE and len(_SKILL_CACHE) >= _SKILL_CACHE_MAX:
            _SKILL_CACHE.pop(next(iter(_SKILL_CACHE)))
        _SKILL_CACHE[cache_key] = (sig[0], sig[1], title, dict(meta), body)
    return title, dict(meta), body


def catalog(workspace=None, *, manual=None, user_selectable=False):
    seen = set()
    skills = {}
    roots = list(_roots(workspace))
    allowed_roots = set()
    for root, _, _ in roots:
        try:
            allowed_roots.add(root.resolve())
        except (OSError, RuntimeError):
            continue
    for root, namespace, plugin in roots:
        try:
            root = root.resolve()
            if (root, namespace) in seen or not root.is_dir():
                continue
            seen.add((root, namespace))
            children = _cached_children(root)
        except (OSError, RuntimeError):
            continue
        for folder in children:
            try:
                if folder.name == "synced":
                    continue
                manifest = (folder / "SKILL.md").resolve(strict=True)
                allowed = (root,) if plugin else allowed_roots
                if not any(manifest.is_relative_to(parent) for parent in allowed) or not manifest.is_file():
                    continue
                st = manifest.stat()
                if st.st_size > MAX_BYTES:
                    continue
                title, meta, body = _cached_skill_entry(manifest, st, folder.name)
                skill = f"{namespace}:{title}" if namespace else title
                if not NAME.fullmatch(skill):
                    continue
                if namespace:
                    command = f"{namespace}:{folder.name}"
                    if NAME.fullmatch(command):
                        skills.setdefault(command, (manifest, meta, plugin, body))
                skills.setdefault(skill, (manifest, meta, plugin, body))
            except (OSError, ValueError, RuntimeError):
                continue
    if user_selectable:
        return {name: row for name, row in sorted(skills.items())
                if str(row[1].get("user-invocable", True)).lower() not in {"false","no","off","0"}}
    selected = manual_names(manual)
    return {name: row for name, row in sorted(skills.items())
            if (not _flag(row[1], "disable-model-invocation") or name in selected)
            and (name not in selected or str(row[1].get("user-invocable", True)).lower() not in {"false","no","off","0"})}


def _description(meta, body):
    main = meta.get("description", "")
    return " ".join(str(part).strip() for part in (main, meta.get("when_to_use")) if part)[:1536]


def manual_invocation(body, workspace):
    entries = body.get("input")
    if isinstance(entries, str):
        text = entries
    elif isinstance(entries, list) and entries and isinstance(entries[-1], dict) and entries[-1].get("role") == "user":
        content = entries[-1].get("content")
        text = content if isinstance(content, str) else "\n".join(
            part["text"] for part in (content or []) if isinstance(part, dict)
            and part.get("type") == "input_text" and isinstance(part.get("text"), str))
    else:
        return None
    if text.startswith("/"):
        first, *parts = text.split(maxsplit=1)
        name = first[1:]
        if NAME.fullmatch(name) and name in catalog(workspace, manual=name):
            return {"skill": name, "args": parts[0] if parts else ""}
        return None

    # Koda inserts $name at the start or after whitespace. Ignore code,
    # Markdown quotes and escaped or unregistered names.
    code = r"(?ms)^[ \t]*(?:BACK{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*(?:BACK{3,}|~{3,})[^\n]*|\Z)|BACK+[^BACK\n]*BACK+"
    clean = re.sub(code.replace("BACK", chr(96)), lambda m: " " * len(m[0]), text)
    clean = re.sub(r"(?m)^[ \t]*>[^\n]*", lambda m: " " * len(m[0]), clean)
    pattern = re.compile(rf"(?<!\S)\$({SEGMENT}(?::{SEGMENT})?)(?![\w@_:-]|\.[\w.])")
    matches = list(pattern.finditer(clean))
    if not matches:
        return None
    requested = list(dict.fromkeys(match[1].rstrip(".") for match in matches))
    available = catalog(workspace, manual=requested)
    names = [name for name in requested if name in available]
    if len(names) > MAX_SKILLS:
        raise ValueError(f"FCC accepts up to {MAX_SKILLS} explicitly selected skills per message. Send fewer skills.")
    if not names:
        return None
    if len(names) == 1:
        selected = next(match for match in matches if match[1].rstrip(".") == names[0])
        args = text[selected.end():].strip() if not text[:selected.start()].strip() else ""
        return {"skill": names[0], "args": args}
    return {"skills": names}


def _render(body, meta, args, *, path, plugin, workspace, session_id, effort):
    try:
        indexed = shlex.split(args)
    except ValueError:
        indexed = args.split()
    declared = meta.get("arguments") or []
    declared = declared.split() if isinstance(declared, str) else declared
    declared = {name: index for index, name in enumerate(declared)
                if isinstance(name, str)} if isinstance(declared, list) else {}
    filled = False

    def substitute(match):
        nonlocal filled
        escape, long_index, short_index, named = match.groups()
        if named is not None and named not in declared:
            return match[0]
        if escape:
            return match[0][1:]
        if named is not None:
            filled = True
            index = declared[named]
            return indexed[index] if index < len(indexed) else ""
        ordinal = long_index or short_index
        if ordinal is None:
            filled = True
            return args
        # Avoid pathological integer strings in an untrusted document.
        if len(ordinal) <= 6 and int(ordinal) < len(indexed):
            filled = True
            return indexed[int(ordinal)]
        return match[0]

    body = _ARG.sub(substitute, body)
    if args and not filled:
        body += "\n\nARGUMENTS: " + args
    values = {"CLAUDE_SKILL_DIR": str(path.parent), "CLAUDE_PROJECT_DIR": workspace,
              "CLAUDE_SESSION_ID": session_id, "CLAUDE_EFFORT": effort,
              "CLAUDE_PLUGIN_ROOT": str(plugin) if plugin else None}
    return re.sub(r"\$\{(CLAUDE_[A-Z_]+)\}", lambda m: values.get(m[1]) or m[0], body)


def decode_workspace(value):
    if not isinstance(value, str) or not value or len(value) > 4096:
        return None
    try:
        path = Path(unquote(value, errors="strict"))
        return str(path.resolve(strict=True)) if path.is_absolute() and path.is_dir() else None
    except (OSError, ValueError, RuntimeError):
        return None


def setup(body, workspace=None, *, manual=None):
    if body.get("tool_choice") not in (None, "auto"):
        return body, {}
    tools = body.get("tools") or []
    if any(isinstance(tool, dict) and tool.get("name") in NAMES for tool in tools):
        return body, {}
    available = catalog(workspace, manual=manual_selection(manual) if manual else None)
    # Announce descriptions proactively, not just filenames; full bodies stay out of model context.
    advertised = "\n".join(f"{name}: {_description(meta, preview)[:150]}"
                           for name, (_, meta, _, preview) in available.items())
    advertised = advertised.replace("<", "&lt;").replace(">", "&gt;")
    if len(advertised) > 10000:
        advertised = advertised[:10000].rsplit("\n", 1)[0] + "\nUse list_skills for the rest."

    definitions = {
        SKILL: {
            "type": "function", "name": SKILL,
            "description": RULE + " Pass either skill (with optional args) or skills (an array of names). "
            "Each activation loads its complete instructions only if not already present in context. "
            "Use list_skills only if a needed skill is missing from the list below. Automatically discovered skills:\n" + (advertised or "(none)")
            + (f". Required explicit invocation for this turn: {json.dumps(manual, ensure_ascii=False)}" if manual else ""),
            "parameters": {"type": "object", "properties": {
                "skill": {"type": "string", "description": "Exact published name, not a path."},
                "skills": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                           "maxItems": MAX_SKILLS, "description": "Exact published names, in activation order. Use instead of skill and args."},
                "args": {"type": "string", "description": "Optional arguments for a single skill, treated as data."},
            }, "additionalProperties": False},
            "strict": False,
        },
        REFERENCE: {
            "type": "function", "name": REFERENCE,
            "description": "Read one or more needed text references from loaded skill packages in a single call. "
            "Use the relative path(s) shown in Skill or linked by SKILL.md. When you need multiple references, "
            "load them together in one call using references (across one or more activated skills) or skill + paths "
            "(for one skill) instead of calling read_skill_reference one by one. Do not load unrelated references or execute files.",
            "parameters": {"type": "object", "properties": {
                "skill": {"type": "string", "description": "Published name of the skill (used with path or paths)."},
                "path": {"type": "string", "description": "One path relative to the skill folder, e.g. references/composition.md."},
                "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                          "maxItems": MAX_REFERENCES, "description": "Multiple paths relative to the skill folder, in read order."},
                "references": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_REFERENCES,
                    "description": "Batch of {skill, path} objects across one or more activated skills. Use instead of skill/path/paths.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "skill": {"type": "string", "description": "Published name of the skill."},
                            "path": {"type": "string", "description": "Path relative to the skill folder."},
                        },
                        "required": ["skill", "path"],
                        "additionalProperties": False,
                    },
                },
            }, "additionalProperties": False},
            "strict": False,
        },
        LIST: {
            "type": "function", "name": LIST,
            "description": "Discover local skills by name, description and SKILL.md path. Does not load skill instructions.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            "strict": False,
        },
    }
    return {**body, "tools": [*tools, *definitions.values()]}, definitions


def execute(name, arguments, workspace, *, manual=None, activated=(), session_id=None, effort=None):
    def output(text, status):
        return [{"type": "input_text", "text": text}], status

    def error(message):
        return output("FCC local skill error: " + message, "failed")

    if not isinstance(arguments, dict):
        return error("Expected an argument object.")
    if name == LIST:
        if arguments:
            return error("list_skills takes no arguments.")
        skills = catalog(workspace)
        info = [{"name": skill, "description": _description(meta, body), "path": str(manifest)}
                for skill, (manifest, meta, _, body) in skills.items()]
        return output(json.dumps(info, ensure_ascii=False), "completed")
    if name == REFERENCE:
        keys = set(arguments)
        if keys == {"skill", "path"}:
            skill, path = arguments.get("skill"), arguments.get("path")
            if not isinstance(skill, str) or not NAME.fullmatch(skill) or not isinstance(path, str):
                return error("Specify the published skill name and one relative reference path.")
            if skill not in activated:
                return error("Activate this skill with Skill before reading its references in this context.")
            candidate = catalog(workspace, manual=manual).get(skill)
            if candidate is None:
                return error("Skill unavailable to this invocation.")
            try:
                # Use the selected catalog package, never a caller-supplied base path.
                manifest = candidate[0]
                meta, body = _metadata(_read(manifest))
                _check_activation(skill, meta, body, manual)
                reference = skill_resources.read_resource(manifest, path)
            except (OSError, ValueError):
                return error("Reference unavailable or outside the skill's readable text resources.")
            return output(reference, "completed")
        if keys == {"skill", "paths"}:
            skill, paths = arguments.get("skill"), arguments.get("paths")
            if not isinstance(skill, str) or not NAME.fullmatch(skill) or not isinstance(paths, list) or not 1 <= len(paths) <= MAX_REFERENCES:
                return error(f"Specify a published skill name and a list of 1 to {MAX_REFERENCES} relative paths.")
            requests = [(skill, path) for path in paths]
        elif keys == {"references"}:
            entries = arguments.get("references")
            if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_REFERENCES:
                return error(f"Use a list of 1 to {MAX_REFERENCES} {{skill, path}} reference objects.")
            requests = []
            for entry in entries:
                if not isinstance(entry, dict) or set(entry) != {"skill", "path"}:
                    requests.append((None, None))
                else:
                    requests.append((entry.get("skill"), entry.get("path")))
        else:
            return error("Specify skill with path, skill with paths, or references (not a mix).")

        available = catalog(workspace, manual=manual)
        validated_manifests = {}
        parts = []
        seen = set()
        used_bytes = 0
        failed = False
        for index, (skill, path) in enumerate(requests):
            if not isinstance(skill, str) or not NAME.fullmatch(skill) or not isinstance(path, str):
                label = f"references[{index}]"
                reason = "Specify the published skill name and one relative reference path."
            else:
                pair = (skill, path)
                if pair in seen:
                    continue
                seen.add(pair)
                label = f"{skill}:{path}"
                if skill not in activated:
                    reason = "Activate this skill with Skill before reading its references in this context."
                else:
                    try:
                        if skill not in validated_manifests:
                            candidate = available.get(skill)
                            if candidate is None:
                                raise ValueError("Skill unavailable to this invocation.")
                            manifest = candidate[0]
                            meta, body = _metadata(_read(manifest))
                            _check_activation(skill, meta, body, manual)
                            validated_manifests[skill] = manifest
                        reference = skill_resources.read_resource(validated_manifests[skill], path)
                        header = json.dumps({"skill": skill, "path": path}, ensure_ascii=False)
                        text = f"Reference: {header}\n\n{reference}"
                        size = len(text.encode("utf-8"))
                        if used_bytes + size > MAX_REF_BATCH_BYTES:
                            raise ValueError("Batch full-text budget reached. Read this reference in a separate call.")
                        parts.append({"type": "input_text", "text": text})
                        used_bytes += size
                        continue
                    except (OSError, ValueError) as exc:
                        reason = str(exc) if "budget" in str(exc) or "unavailable" in str(exc) else (
                            "Reference unavailable or outside the skill's readable text resources."
                        )
            parts.append({"type": "input_text", "text": f"FCC local skill error: {label}: {reason}"})
            failed = True
        return parts, "failed" if failed else "completed"
    if name != SKILL:
        return error("Invalid skill arguments.")
    if "skills" in arguments:
        if set(arguments) != {"skills"} or isinstance(manual, str):
            return error("Use either skills or skill with optional args, not both.")
        names = arguments["skills"]
        if not isinstance(names, list) or not 1 <= len(names) <= MAX_SKILLS:
            return error(f"Use a list of 1 to {MAX_SKILLS} published skill names.")
        is_batch = True
        args = ""
    else:
        if set(arguments) - {"skill", "args"}:
            return error("Invalid skill arguments.")
        names = [arguments.get("skill")]
        args = arguments.get("args", "")
        if not isinstance(args, str):
            return error("Skill args must be a string.")
        is_batch = False

    available = catalog(workspace, manual=manual)
    parts = []
    seen = set()
    used_bytes = 0
    failed = False
    for index, skill in enumerate(names):
        if not isinstance(skill, str) or not NAME.fullmatch(skill):
            label = f"skills[{index}]" if is_batch else "skill"
            reason = "Specify a skill by name, not by file path."
        else:
            if skill in seen:
                continue
            seen.add(skill)
            label = skill
            try:
                text = _activate(skill, args, available, manual, workspace, session_id, effort)
                size = len(text.encode("utf-8"))
                if is_batch and used_bytes + size > MAX_BATCH_BYTES:
                    raise ValueError("Batch full-text budget reached. Load this skill in a separate call.")
                parts.append({"type": "input_text", "text": text})
                used_bytes += size
                continue
            except ValueError as exc:
                reason = str(exc)
        parts.append({"type": "input_text", "text": f"FCC local skill error: {label}: {reason}"})
        failed = True
    return parts, "failed" if failed else "completed"


def _activation_name(text):
    line = next((line for line in text.splitlines() if line.startswith("Activation: ")), "")
    if not line:
        return None
    try:
        name = json.loads(line.removeprefix("Activation: ")).get("skill")
    except (ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and NAME.fullmatch(name) else None


def _reference_label(text):
    if not text.startswith("Reference: {"):
        return None
    header, sep, _ = text.partition("\n\n")
    if not sep:
        return None
    try:
        meta = json.loads(header.removeprefix("Reference: "))
    except (ValueError, AttributeError):
        return None
    skill, path = meta.get("skill"), meta.get("path")
    return f"{skill}:{path}" if isinstance(skill, str) and isinstance(path, str) else None


def _reference_body(text):
    if not text.startswith("Reference: {"):
        return text
    _, sep, body = text.partition("\n\n")
    return body if sep else text


def _is_already_loaded_stub(text):
    return (
        (text.startswith("Skill '") and text.endswith("' is already loaded in this context. Continue following its instructions."))
        or (text.startswith("Reference '") and text.endswith("' is already loaded in this context. Continue using it."))
        or text == "This skill is already loaded in context. Continue following its instructions."
    )


def activated_names(parts):
    # Called only with server-generated activation results, never supplied tool text.
    names = set()
    for part in parts:
        text = part.get("text", "") if isinstance(part, dict) else ""
        if text.startswith("FCC local skill error:"):
            continue
        name = _activation_name(text)
        if name:
            names.add(name)
    return names


def restored_active_skills(history):
    """Return skill names whose full activation text is still present in history."""
    names = set()
    if not isinstance(history, list):
        return names
    for item in history:
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        parts = item.get("output")
        if isinstance(parts, list):
            names.update(activated_names(parts))
    return names


def _history_skill_texts(history, kind):
    call_ids = {
        item.get("call_id")
        for item in history
        if isinstance(item, dict) and item.get("type") == "function_call"
        and item.get("name") == kind and isinstance(item.get("call_id"), str)
    }
    texts = set()
    for item in history:
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        matches_call = bool(call_ids) and item.get("call_id") in call_ids
        if kind == REFERENCE and not matches_call:
            continue
        output = item.get("output")
        if not isinstance(output, list):
            continue
        for part in output:
            if not isinstance(part, dict) or part.get("type") != "input_text":
                continue
            text = part.get("text", "")
            if not text or text.startswith("FCC local skill error:") or _is_already_loaded_stub(text):
                continue
            if matches_call or (kind == SKILL and _activation_name(text) is not None):
                texts.add(text)
    return texts


def deduplicate_loaded_parts(kind, arguments, parts, history):
    """Replace skill or reference parts already present in history with a short notice."""
    if kind not in (SKILL, REFERENCE) or not isinstance(history, list):
        return parts, 0
    existing = _history_skill_texts(history, kind)
    if not existing:
        return parts, 0
    existing_bodies = {_reference_body(item) for item in existing} if kind == REFERENCE else ()
    result = []
    skipped = 0
    for part in parts:
        if not isinstance(part, dict) or part.get("type") != "input_text":
            result.append(part)
            continue
        text = part.get("text", "")
        if not text or text.startswith("FCC local skill error:"):
            result.append(part)
            continue
        matched = (
            (_reference_body(text) in existing_bodies)
            if kind == REFERENCE else (text in existing)
        )
        if matched:
            skipped += 1
            if kind == SKILL:
                name = _activation_name(text) or (
                    arguments.get("skill") if isinstance(arguments, dict) and isinstance(arguments.get("skill"), str) else None
                ) or "selected"
                stub = _ALREADY_LOADED_SKILL.format(name=name)
            else:
                label = _reference_label(text)
                if not label and isinstance(arguments, dict) and isinstance(arguments.get("skill"), str) and isinstance(arguments.get("path"), str):
                    label = f"{arguments['skill']}:{arguments['path']}"
                stub = _ALREADY_LOADED_REF.format(label=label or "selected")
            result.append({"type": "input_text", "text": stub})
        else:
            result.append(part)
    return result, skipped


def activation_summary(arguments, parts, status, *, skipped=0):
    """Event text only: keep complete instructions in the model's tool output."""
    if isinstance(arguments, dict) and isinstance(arguments.get("skills"), list):
        errors = [p["text"] for p in parts if p["text"].startswith("FCC local skill error:")]
        loaded = len(parts) - len(errors) - skipped
        if skipped and loaded == 0:
            summary = "1 skill já carregada no contexto." if skipped == 1 else f"{skipped} skills já carregadas no contexto."
        elif skipped:
            loaded_label = "1 skill carregada" if loaded == 1 else f"{loaded} skills carregadas"
            summary = f"{loaded_label} ({skipped} já no contexto)."
        else:
            summary = "1 skill carregada." if loaded == 1 else f"{loaded} skills carregadas."
        return "\n".join([summary, *errors])
    if status == "completed" and skipped:
        return "Skill já carregada no contexto."
    return "Skill carregada." if status == "completed" else "\n".join(p["text"] for p in parts)


def reference_summary(arguments, parts, status, *, skipped=0):
    """Event text only: keep reference contents out of activity summaries."""
    if isinstance(arguments, dict) and (isinstance(arguments.get("paths"), list) or isinstance(arguments.get("references"), list)):
        errors = [p["text"] for p in parts if p["text"].startswith("FCC local skill error:")]
        loaded = len(parts) - len(errors) - skipped
        if skipped and loaded == 0:
            summary = (
                "1 referência da skill já carregada no contexto."
                if skipped == 1
                else f"{skipped} referências da skill já carregadas no contexto."
            )
        elif skipped:
            loaded_label = (
                "1 referência da skill carregada"
                if loaded == 1
                else f"{loaded} referências da skill carregadas"
            )
            summary = f"{loaded_label} ({skipped} já no contexto)."
        else:
            summary = (
                "1 referência da skill carregada."
                if loaded == 1
                else f"{loaded} referências da skill carregadas."
            )
        return "\n".join([summary, *errors])
    if status == "completed" and skipped:
        return "Referência da skill já carregada no contexto."
    return "Referência da skill carregada." if status == "completed" else "Não foi possível carregar a referência."


def _check_activation(skill, meta, body, manual):
    selected = manual_names(manual)
    if (_flag(meta, "disable-model-invocation") and skill not in selected) or (
        skill in selected and str(meta.get("user-invocable", True)).lower() in {"false","no","off","0"}
    ):
        raise ValueError("Skill invocation is not permitted.")
    if meta.get("context") == "fork":
        raise ValueError("This skill requires a forked Claude Code agent; FCC cannot run it inline.")
    if re.search(r"(?m)(?<!\S)!`[^`\n]+`|^[ \t]*````!", body):
        raise ValueError("This skill requires Claude Code shell injection, which the FCC gateway does not run.")
    if meta.get("disallowed-tools") or meta.get("hooks"):
        raise ValueError("This skill requires Claude Code tool restrictions or hooks that FCC cannot enforce.")


def _activate(skill, args, available, manual, workspace, session_id, effort):
    candidate = available.get(skill)
    if candidate is None:
        raise ValueError("Skill unavailable to this invocation. See list_skills.")
    path, _, plugin, _ = candidate
    try:
        meta, body = _metadata(_read(path))
    except (OSError, ValueError):
        raise ValueError("Could not safely load the complete skill.")
    _check_activation(skill, meta, body, manual)
    body = _render(body, meta, args, path=path, plugin=plugin, workspace=workspace,
                   session_id=session_id, effort=effort)
    if len(body.encode()) > MAX_BYTES:
        raise ValueError("Rendered skill would exceed the full-text budget.")
    activation = json.dumps({"skill": skill, "base_directory": str(path.parent)}, ensure_ascii=False)
    restrictions = (" Skill tool grants do not override FCC permissions." if meta.get("allowed-tools") else "")
    try:
        refs = skill_resources.resource_paths(path)
    except ValueError:
        refs = []  # A large/unavailable inventory must not discard the activated manifest.
    available_refs = "\n".join(f"- {ref}" for ref in refs) or "(none indexed)"
    return (f"{RULE}{restrictions}\nActivation: {activation}\n"
            "Available text references (paths only; read just what is needed):\n"
            f"{available_refs}\n\n{body}")
