"""Read local Codex CLI history without opening another writer on a live thread."""

import json
import os
import shlex
import sqlite3
import uuid
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock

from urllib.parse import unquote

from .codex_tools import project_tool
from .models import CodeCatalog, CodeItem, CodeRun, CodeSession, CodeUnavailableError


def session_id(thread: str) -> str:
    # FCC requires UUIDv4-shaped keys. Keep the original ID for thread/resume.
    return str(uuid.UUID(bytes=uuid.uuid5(uuid.NAMESPACE_URL, "codex-cli:" + thread).bytes, version=4))


def linked(session: CodeSession) -> bool:
    return bool(session.native_thread_id and session.id == session_id(session.native_thread_id))


def discover(catalog: CodeCatalog, thread: str | None = None) -> list[tuple[CodeSession, Path]]:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    db = home / "state_5.sqlite"
    if not db.is_file():
        return []
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.3)) as conn:
            rows = conn.execute(
                "SELECT id, rollout_path, cwd, title, model, model_provider, created_at, updated_at "
                "FROM threads WHERE archived=0 AND source='cli' AND (? IS NULL OR id=?) "
                "ORDER BY updated_at DESC LIMIT 25", (thread, thread)
            ).fetchall()
    except sqlite3.Error:
        return []
    result = []
    models = {m.id for m in catalog.models}
    root = (home / "sessions").resolve()
    for tid, filename, cwd, title, model, provider, created, updated in rows:
        path = Path(filename).resolve()
        if not path.is_relative_to(root) or not path.is_file() or not Path(cwd).is_dir():
            continue
        if model not in models and f"{provider}/{model}" in models:
            model = f"{provider}/{model}"
        result.append((CodeSession(
            id=session_id(tid), native_thread_id=tid, native_may_have_input=True,
            cwd=cwd, title="CLI · " + (" ".join((title or "").split())[:110] or Path(cwd).name),
            auto_title=False, model=model if model in models else catalog.default_model,
            created_at=created * 1000, updated_at=updated * 1000,
        ), path))
    return result


@dataclass
class _Log:
    offset: int = 0
    active_turn: str | None = None
    turns: set[str] = field(default_factory=set)
    items: deque[CodeItem] = field(default_factory=lambda: deque(maxlen=200))
    offsets: list[int] = field(default_factory=list)
    times: dict[str, int] = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)


@lru_cache(maxsize=4)
def _log(path: Path, inode: int, cutoff: int) -> _Log:
    return _Log()


def read(session: CodeSession, catalog: CodeCatalog, cutoff: int = 0, *, interrupted_turn: str | None = None):
    return read_page(session, catalog, cutoff, interrupted_turn=interrupted_turn)[:4]


def read_page(session: CodeSession, catalog: CodeCatalog, cutoff: int = 0, end: int | None = None, *, interrupted_turn: str | None = None):
    """Index item offsets once. An exclusive index stays stable as new events arrive."""
    found = discover(catalog, session.native_thread_id)
    if not found:
        raise CodeUnavailableError("Histórico do Codex CLI indisponível no Termux.")
    path = found[0][1]
    try:
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            log = _log(path, stat.st_ino, cutoff)
            with log.lock:
                if log.offset > stat.st_size:
                    raise CodeUnavailableError("O histórico do CLI foi truncado.")
                stream.seek(log.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    offset = log.offset
                    log.offset += len(line)
                    if b'"event_msg"' not in line:
                        continue
                    try:
                        event = json.loads(line)
                        if event["type"] != "event_msg":
                            continue
                        timestamp = int(datetime.fromisoformat(event["timestamp"]).timestamp() * 1000)
                        if cutoff and timestamp >= cutoff:
                            continue
                        _event(log, session.id, event["payload"], timestamp, offset)
                    except (KeyError, ValueError, TypeError, AttributeError):
                        continue
                if end is None:
                    items = tuple(log.items)
                    start = len(log.offsets) - len(items)
                else:
                    if not 0 < end <= len(log.offsets):
                        raise CodeUnavailableError("O histórico mudou. Reabra a conversa.")
                    start = max(0, end - log.items.maxlen)
                    page = _Log()
                    for offset in log.offsets[start:end]:
                        stream.seek(offset)
                        event = json.loads(stream.readline())
                        timestamp = int(datetime.fromisoformat(event["timestamp"]).timestamp() * 1000)
                        _event(page, session.id, event["payload"], timestamp, offset)
                    items = tuple(page.items)
                # Keep imported turns before FCC runs and stable across sliding pages.
                visible = {item.run_id for item in items}
                runs = tuple(CodeRun(
                    id=key, session_id=session.id, text="", model=session.model,
                    ordinal=idx - 2**31, created_at=log.times[key], status="completed",
                ) for idx, key in enumerate(log.times) if key in visible)
                # FCC may have crashed before Codex wrote the terminal event.
                running = log.active_turn is not None and not (interrupted_turn and log.active_turn == interrupted_turn)
                return items, runs, running, frozenset(log.turns), start
    except OSError as exc:
        raise CodeUnavailableError("Não foi possível ler a conversa do CLI.") from exc


def _event(log: _Log, sid: str, payload: dict, timestamp: int, offset: int) -> None:
    kind = payload["type"]
    turn = payload.get("turn_id")
    if kind == "task_started":
        log.active_turn = turn or ''
        if turn:
            log.turns.add(turn)
    elif kind in {"task_complete", "turn_aborted", "task_aborted"}:
        if not turn or not log.active_turn or turn == log.active_turn:
            log.active_turn = None
    elif kind == "item_completed" and turn:
        item = payload["item"]
        name = item["type"]
        title = detail = ""
        if name in {"UserMessage", "AgentMessage"}:
            category = "user" if name == "UserMessage" else "text"
            text = "\n".join(part["text"] for part in item["content"] if part.get("text"))
            if not text:
                return
        elif name in {"CommandExecution", "McpToolCall", "FileChange", "WebSearch",
                      "DynamicToolCall", "ImageView", "ViewImage"}:
            category = "tool_call"
            title, text, detail = _tool(item)
            detail = detail[:64000]
        else:
            return
        log.turns.add(turn)
        key = "cli-" + turn
        log.times.setdefault(key, timestamp)
        log.items.append(CodeItem(
            id=f"cli-{offset}", session_id=sid, run_id=key, sequence=offset,
            kind=category, text=text if category == "tool_call" else text[:64000],
            title=title, detail=detail, complete=True,
            raw={"item": {"type": name[0].lower() + name[1:],
                          "error": bool(item.get("error")),
                          "status": item.get("status") if isinstance(item.get("status"), str) else None}}
                if name in ("ImageView", "ViewImage") else {},
        ))
        log.offsets.append(offset)


def _path(value: str) -> str:
    return unquote(value[7:]) if value.startswith("file://") else value


def _tool(item: dict) -> tuple[str, str, str]:
    name = item["type"]
    raw = dict(item, type=name[0].lower() + name[1:])
    if name == "CommandExecution":
        command = item.get("command", "")
        if isinstance(command, list):
            if (len(command) == 3 and Path(command[0]).name in {"bash", "sh", "zsh", "fish"}
                    and command[1] in {"-lc", "-c"}):
                command = command[2]
            else:
                command = shlex.join(command)
        raw.update(command=command, cwd=_path(item.get("cwd") or ""),
                   aggregatedOutput=item.get("aggregated_output"), exitCode=item.get("exit_code"))
    elif name == "FileChange" and isinstance(item.get("changes"), dict):
        raw["changes"] = [
            {"path": _path(path), "kind": {"type": change.get("type")},
             "diff": change.get("unified_diff") or change.get("content") or ""}
            for path, change in item["changes"].items()
        ]
    elif name in {"ImageView", "ViewImage"}:
        raw["path"] = _path(item.get("path") or "")
    elif name == "DynamicToolCall":
        raw.update(type="mcpToolCall", result=item.get("result", item.get("content_items")))
    return project_tool(raw, item.get("stderr") or item.get("stdout") or "")


def latest_usage(thread: str) -> dict:
    """Read only the current context counters from a trusted Codex rollout."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        db = home / "state_5.sqlite"
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.3)) as conn:
            row = conn.execute("SELECT rollout_path, reasoning_effort FROM threads WHERE id=?", (thread,)).fetchone()
        if not row:
            return {}
        path = Path(row[0]).resolve()
        if not path.is_relative_to((home / "sessions").resolve()):
            return {}
        with path.open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4_194_304))
            lines = stream.read().splitlines()
        for line in reversed(lines):
            if b'"token_count"' not in line[:180]:
                continue
            try:
                record = json.loads(line)
                payload = record["payload"]
                if record["type"] != "event_msg" or payload["type"] != "token_count":
                    continue
                info = payload["info"]
                used = info["last_token_usage"]["total_tokens"]
                window = info["model_context_window"]
                if type(used) is int and type(window) is int and window > 0 and used >= 0:
                    return {"used": used, "window": window, "effort": row[1]}
            except (ValueError, KeyError, TypeError):
                continue
    except (sqlite3.Error, OSError):
        pass
    return {}
