"""Shared Koda tool representation for app-server events and CLI rollouts."""

import json

from free_claude_code.core.json_types import JsonObject, JsonValue


def object_value(value: object) -> JsonObject:
    return dict(value) if isinstance(value, dict) else {}


def array_value(value: object) -> list[JsonValue]:
    return list(value) if isinstance(value, list | tuple) else []


def string_value(value: object) -> str:
    return value if isinstance(value, str) else ""


def pretty(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def project_tool(raw: JsonObject, stream_output: str = "") -> tuple[str, str, str]:
    native_kind = string_value(raw.get("type"))
    if native_kind == "commandExecution":
        title = "Bash"
        cmd = string_value(raw.get("command"))
        cwd_val = string_value(raw.get("cwd"))
        payload_obj: JsonObject = {"command": cmd}
        if cwd_val:
            payload_obj["cwd"] = cwd_val
        text = json.dumps(payload_obj, ensure_ascii=False)
        output = string_value(raw.get("aggregatedOutput")) or stream_output
        detail = "\n".join(
            value
            for value in [
                output,
                f"Exit code: {raw['exitCode']}"
                if raw.get("exitCode") is not None
                else "",
            ]
            if value
        )
    elif native_kind == "fileChange":
        title = "Edit"
        raw_changes = array_value(raw.get("changes"))
        changes = []
        first_path = ""
        for value in raw_changes:
            change = object_value(value)
            p = string_value(change.get("path"))
            if p and not first_path:
                first_path = p
            changes.append(
                "\n".join(
                    [
                        p,
                        string_value(change.get("diff")),
                    ]
                )
            )
        text = json.dumps(
            {"file_path": first_path, "changes": raw_changes},
            ensure_ascii=False,
        )
        detail = "\n\n".join(changes) or stream_output
    elif native_kind == "mcpToolCall":
        server = string_value(raw.get("server"))
        tool_name = string_value(raw.get("tool"))
        title = f"mcp__{server}__{tool_name}" if server and tool_name else (tool_name or server or "mcpToolCall")
        args_val = raw.get("arguments")
        text = json.dumps(args_val if isinstance(args_val, dict) else {"arguments": args_val}, ensure_ascii=False)
        detail = "\n\n".join(
            value
            for value in [
                pretty(raw.get("result")) if raw.get("result") is not None else "",
                pretty(raw.get("error")) if raw.get("error") else "",
                stream_output,
            ]
            if value
        )
    elif native_kind == "webSearch":
        action = object_value(raw.get("action"))
        action_type = string_value(action.get("type")).lower()
        query = string_value(raw.get("query")) or string_value(action.get("query"))
        queries = [
            string_value(q) for q in array_value(action.get("queries")) if string_value(q)
        ]
        url = string_value(action.get("url")) or string_value(raw.get("url"))
        if action_type in {"open_page", "openpage"} or (url and not query and not queries):
            title = "WebFetch"
            payload_obj = {"url": url or query}
        else:
            title = "WebSearch"
            payload_obj = {"query": query or (queries[0] if queries else "")}
            if url:
                payload_obj["url"] = url
            if action_type in {"find_in_page", "findinpage"}:
                pattern = string_value(action.get("pattern"))
                if pattern:
                    payload_obj["prompt"] = f"Buscar na página: {pattern}"
            elif len(queries) > 1:
                payload_obj["prompt"] = "Consultas: " + " · ".join(queries)
        text = json.dumps(payload_obj, ensure_ascii=False)
        detail = (
            pretty(raw.get("results"))
            if raw.get("results") is not None
            else stream_output
        )
    elif native_kind in {"imageView", "viewImage"}:
        title = "Read"
        path_val = string_value(raw.get("path")) or string_value(raw.get("imagePath"))
        text = json.dumps({"file_path": path_val}, ensure_ascii=False)
        detail = stream_output
    else:
        title = native_kind or "Tool"
        text = pretty(raw)
        detail = stream_output
    return title, text, detail
