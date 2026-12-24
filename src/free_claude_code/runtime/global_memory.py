"""Global memory engine for Koda (shared by FCC and AGY servers).

Design invariants:
- The prompt digest is always capped to a strict token budget (default 600, range 200-1500).
- Agents never receive a read-all operation; they only see the capped digest and can
  query specific entries via bounded search + single-entry get.
- Automatic background capture filters secrets, code dumps, and duplicates.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

DEFAULT_DIGEST_TOKEN_LIMIT = 600
MIN_DIGEST_TOKEN_LIMIT = 200
MAX_DIGEST_TOKEN_LIMIT = 1500
MAX_ENTRY_TITLE_CHARS = 120
MAX_ENTRY_CONTENT_CHARS = 4000
MAX_DIGEST_LINE_CHARS = 150
MAX_SEARCH_LIMIT = 20

VALID_SOURCES = frozenset({"agent", "user", "auto"})

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE),
    re.compile(
        r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password|senha|cookie|private[_-]?key)\s*[:=]\s*['\"]?[^\s'\"]{6,}",
        re.IGNORECASE,
    ),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
)

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_SPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Durable user preferences / profile / standing instructions (PT-BR & EN).
_DURABLE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Preferência de resposta",
        re.compile(
            r"\b(?:prefiro|sempre responda|responda sempre|quero que você sempre|fale comigo em|pode falar em|use sempre|nunca use|evite usar|always respond|always use|never use|i prefer|please always)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Perfil e contexto",
        re.compile(
            r"\b(?:meu nome é|me chamo|trabalho com|meu estilo|meu objetivo principal|estou usando|uso (?:android|termux|linux|windows|macos|kotlin|python|typescript)|my name is|i work with|i'm using|i use (?:android|termux|linux|windows|macos|kotlin|python|typescript))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Convenção pessoal",
        re.compile(
            r"\b(?:não gosto de|gosto de|odeio quando|lembre(?:-se)? (?:de|que)|guarda na memória|salve na memória|remember that|save to memory|don't like when|i like when)\b",
            re.IGNORECASE,
        ),
    ),
)

_TRANSIENT_NOISE_RE = re.compile(
    r"\b(?:traceback|exception:|nullpointerexception|git diff|stack trace|http/\d|status code \d{3}|linha \d+|line \d+|error:)\b",
    re.IGNORECASE,
)

_seen_auto_hashes: dict[str, str] = {}
_seen_auto_lock = threading.Lock()
_auto_thread_lock = threading.Lock()


class GlobalMemoryError(ValueError):
    """Base error for invalid global memory requests."""


class GlobalMemoryConflictError(GlobalMemoryError):
    """Raised when an edit fails optimistic concurrency check."""


class GlobalMemoryNotFoundError(GlobalMemoryError):
    """Raised when an entry ID does not exist."""


@dataclass(frozen=True)
class GlobalMemoryEntry:
    id: str
    title: str
    content: str
    summary: str
    source: str
    pinned: bool
    created_at: str
    updated_at: str

    def revision(self) -> str:
        raw = f"{self.title}\0{self.content}\0{int(self.pinned)}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def approx_tokens(self) -> int:
        return estimate_tokens(f"{self.title}\n{self.content}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "summary": self.summary,
            "source": self.source,
            "pinned": self.pinned,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }

    def to_index_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "summary": self.summary,
            "source": self.source,
            "pinned": self.pinned,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "approxTokens": self.approx_tokens(),
            "revision": self.revision(),
        }


@dataclass(frozen=True)
class GlobalMemorySettings:
    auto_capture_enabled: bool = True
    digest_token_limit: int = DEFAULT_DIGEST_TOKEN_LIMIT
    last_auto_run_at: str | None = None
    last_auto_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "autoCaptureEnabled": self.auto_capture_enabled,
            "digestTokenLimit": self.digest_token_limit,
            "lastAutoRunAt": self.last_auto_run_at,
            "lastAutoStatus": self.last_auto_status,
        }


def global_memory_root(root: Path | None = None) -> Path:
    if root is not None:
        return root
    override = os.environ.get("KODA_GLOBAL_MEMORY_ROOT", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".koda" / "global-memory"


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean_text(text: str, max_len: int) -> str:
    cleaned = (text or "").replace("\x00", "").strip()
    return cleaned[:max_len]


def _make_summary(content: str, max_chars: int = MAX_DIGEST_LINE_CHARS) -> str:
    flat = _SPACE_RE.sub(" ", (content or "").strip())
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 1].rstrip() + "…"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@contextmanager
def _store_lock(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".global.lock"
    with open(lock_path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_settings_unlocked(root: Path) -> GlobalMemorySettings:
    path = root / "settings.json"
    if not path.is_file():
        return GlobalMemorySettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return GlobalMemorySettings()
    except (OSError, ValueError):
        return GlobalMemorySettings()
    limit = raw.get("digestTokenLimit", DEFAULT_DIGEST_TOKEN_LIMIT)
    try:
        limit_int = max(MIN_DIGEST_TOKEN_LIMIT, min(MAX_DIGEST_TOKEN_LIMIT, int(limit)))
    except (TypeError, ValueError):
        limit_int = DEFAULT_DIGEST_TOKEN_LIMIT
    auto_enabled = raw.get("autoCaptureEnabled", True)
    last_run = raw.get("lastAutoRunAt")
    last_status = raw.get("lastAutoStatus")
    return GlobalMemorySettings(
        auto_capture_enabled=bool(auto_enabled),
        digest_token_limit=limit_int,
        last_auto_run_at=last_run if isinstance(last_run, str) else None,
        last_auto_status=last_status if isinstance(last_status, str) else None,
    )


def _write_settings_unlocked(root: Path, settings: GlobalMemorySettings) -> None:
    _atomic_write_text(
        root / "settings.json",
        json.dumps(settings.to_dict(), ensure_ascii=False, indent=2) + "\n",
    )


def _read_entries_unlocked(root: Path) -> list[GlobalMemoryEntry]:
    path = root / "entries.json"
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    entries: list[GlobalMemoryEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("id") or "").strip()
        title = _clean_text(str(item.get("title") or ""), MAX_ENTRY_TITLE_CHARS)
        content = _clean_text(str(item.get("content") or ""), MAX_ENTRY_CONTENT_CHARS)
        if not eid or not title or not content:
            continue
        source = str(item.get("source") or "user")
        if source not in VALID_SOURCES:
            source = "user"
        created_at = str(item.get("createdAt") or _now_iso())
        updated_at = str(item.get("updatedAt") or created_at)
        summary = _make_summary(str(item.get("summary") or content))
        entries.append(
            GlobalMemoryEntry(
                id=eid,
                title=title,
                content=content,
                summary=summary,
                source=source,
                pinned=bool(item.get("pinned", False)),
                created_at=created_at,
                updated_at=updated_at,
            )
        )
    return entries


def _write_entries_unlocked(root: Path, entries: list[GlobalMemoryEntry]) -> None:
    payload = [entry.to_dict() for entry in entries]
    _atomic_write_text(
        root / "entries.json",
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )


def _source_rank(source: str) -> int:
    return {"user": 0, "agent": 1, "auto": 2}.get(source, 3)


def _format_digest_unlocked(
    entries: list[GlobalMemoryEntry],
    max_tokens: int,
) -> str:
    budget = max(MIN_DIGEST_TOKEN_LIMIT, min(MAX_DIGEST_TOKEN_LIMIT, int(max_tokens)))
    if not entries:
        return ""
    header = "Memória global do usuário (resumo limitado; use global_memory_search e global_memory_get para detalhes):"
    footer = (
        f"\n(+{{omitted}} memória(s) omitida(s) pelo limite de {budget} tokens; "
        "busque por termo com global_memory_search)."
    )
    max_chars = budget * 4

    ordered = sorted(entries, key=lambda e: e.updated_at, reverse=True)
    ordered.sort(key=lambda e: (0 if e.pinned else 1, _source_rank(e.source)))

    lines: list[str] = [header]
    used_chars = len(header)
    omitted = 0

    for idx, entry in enumerate(ordered):
        remaining = len(ordered) - idx - 1
        reserve_footer = len(footer.format(omitted=remaining + 1)) if remaining >= 0 else 0
        marker = "★ " if entry.pinned else ""
        snippet = _make_summary(entry.summary or entry.content, 110)
        line = f"- {marker}[{entry.id}] {entry.title}: {snippet}"
        if len(line) > MAX_DIGEST_LINE_CHARS:
            line = line[: MAX_DIGEST_LINE_CHARS - 1].rstrip() + "…"
        candidate_len = used_chars + 1 + len(line)
        if candidate_len + reserve_footer > max_chars:
            omitted = len(ordered) - idx
            break
        lines.append(line)
        used_chars = candidate_len

    if len(lines) == 1:
        # At least include a heavily trimmed top entry if possible.
        top = ordered[0]
        avail = max(40, max_chars - used_chars - 24)
        trimmed = f"- [{top.id}] {top.title}: {top.summary}"[:avail].rstrip()
        lines.append(trimmed)
        omitted = max(0, len(ordered) - 1)

    if omitted > 0:
        suffix = footer.format(omitted=omitted)
        if used_chars + len(suffix) <= max_chars:
            lines.append(suffix.lstrip("\n"))

    result = "\n".join(lines)
    if estimate_tokens(result) > budget:
        result = result[: budget * 4].rstrip()
    return result


def _write_digest_unlocked(root: Path, entries: list[GlobalMemoryEntry], settings: GlobalMemorySettings) -> str:
    digest = _format_digest_unlocked(entries, settings.digest_token_limit)
    _atomic_write_text(root / "digest.md", digest + ("\n" if digest else ""))
    return digest


def load_global_memory(root: Path | None = None) -> dict[str, Any]:
    target = global_memory_root(root)
    with _store_lock(target):
        settings = _read_settings_unlocked(target)
        entries = _read_entries_unlocked(target)
        digest = _format_digest_unlocked(entries, settings.digest_token_limit)
    ordered = sorted(
        entries,
        key=lambda e: e.updated_at,
        reverse=True,
    )
    ordered.sort(key=lambda e: 0 if e.pinned else 1)
    return {
        "autoCaptureEnabled": settings.auto_capture_enabled,
        "digestTokenLimit": settings.digest_token_limit,
        "digest": digest,
        "digestTokens": estimate_tokens(digest),
        "lastAutoRunAt": settings.last_auto_run_at,
        "lastAutoStatus": settings.last_auto_status,
        "entries": [entry.to_index_dict() for entry in ordered],
    }


def build_global_digest(max_tokens: int | None = None, root: Path | None = None) -> str:
    target = global_memory_root(root)
    if not (target / "entries.json").is_file():
        return ""
    with _store_lock(target):
        settings = _read_settings_unlocked(target)
        entries = _read_entries_unlocked(target)
    budget = settings.digest_token_limit if max_tokens is None else max_tokens
    return _format_digest_unlocked(entries, budget)


def get_global_entry(entry_id: str, root: Path | None = None) -> GlobalMemoryEntry | None:
    eid = (entry_id or "").strip()
    if not eid:
        return None
    target = global_memory_root(root)
    with _store_lock(target):
        for entry in _read_entries_unlocked(target):
            if entry.id == eid:
                return entry
    return None


def search_global_memory(
    query: str,
    limit: int = 10,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Bounded search over global memory. Empty query returns empty list to prevent read-all."""
    clean_query = _SPACE_RE.sub(" ", (query or "").strip())
    if not clean_query:
        return []
    safe_limit = max(1, min(MAX_SEARCH_LIMIT, int(limit)))
    terms = [t.lower() for t in clean_query.split(" ") if t]
    if not terms:
        return []

    target = global_memory_root(root)
    with _store_lock(target):
        entries = _read_entries_unlocked(target)

    scored: list[tuple[int, str, GlobalMemoryEntry]] = []
    for entry in entries:
        title_l = entry.title.lower()
        summary_l = entry.summary.lower()
        content_l = entry.content.lower()
        score = 0
        for term in terms:
            if term in title_l:
                score += 6
            if term in summary_l:
                score += 3
            if term in content_l:
                score += 1
        if score > 0:
            if entry.pinned:
                score += 2
            scored.append((score, entry.updated_at, entry))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    results: list[dict[str, Any]] = []
    for _, _, entry in scored[:safe_limit]:
        results.append(
            {
                "id": entry.id,
                "title": entry.title,
                "snippet": _make_summary(entry.content, 200),
                "source": entry.source,
                "pinned": entry.pinned,
                "approxTokens": entry.approx_tokens(),
            }
        )
    return results


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def save_global_entry(
    title: str,
    content: str,
    *,
    source: str = "agent",
    pinned: bool | None = None,
    entry_id: str | None = None,
    expected_revision: str | None = None,
    root: Path | None = None,
) -> GlobalMemoryEntry:
    clean_title = _clean_text(title, MAX_ENTRY_TITLE_CHARS)
    clean_content = _clean_text(content, MAX_ENTRY_CONTENT_CHARS)
    if not clean_title:
        raise GlobalMemoryError("Informe um título para a memória.")
    if not clean_content:
        raise GlobalMemoryError("Informe o conteúdo da memória.")
    if source not in VALID_SOURCES:
        raise GlobalMemoryError(f"Origem inválida: {source}")
    if source in {"auto", "agent"} and (contains_secret(clean_title) or contains_secret(clean_content)):
        raise GlobalMemoryError("Conteúdo com aparência de segredo não pode ser salvo na memória global.")

    target = global_memory_root(root)
    now = _now_iso()
    with _store_lock(target):
        settings = _read_settings_unlocked(target)
        entries = _read_entries_unlocked(target)

        match_idx: int | None = None
        if entry_id:
            clean_id = entry_id.strip()
            for idx, existing in enumerate(entries):
                if existing.id == clean_id:
                    match_idx = idx
                    break
            if match_idx is None:
                raise GlobalMemoryNotFoundError("Memória não encontrada.")
        else:
            norm_title = _normalize_key(clean_title)
            norm_content = _normalize_key(clean_content)
            for idx, existing in enumerate(entries):
                if _normalize_key(existing.title) == norm_title or _normalize_key(existing.content) == norm_content:
                    match_idx = idx
                    break

        if match_idx is not None:
            existing = entries[match_idx]
            if expected_revision and existing.revision() != expected_revision:
                raise GlobalMemoryConflictError("Esta memória foi alterada em paralelo. Recarregue antes de salvar.")
            next_pinned = existing.pinned if pinned is None else bool(pinned)
            updated = GlobalMemoryEntry(
                id=existing.id,
                title=clean_title,
                content=clean_content,
                summary=_make_summary(clean_content),
                source=source if existing.source == "auto" or source == "user" else existing.source,
                pinned=next_pinned,
                created_at=existing.created_at,
                updated_at=now,
            )
            entries[match_idx] = updated
            result = updated
        else:
            new_id = f"gm-{uuid.uuid4().hex[:8]}"
            result = GlobalMemoryEntry(
                id=new_id,
                title=clean_title,
                content=clean_content,
                summary=_make_summary(clean_content),
                source=source,
                pinned=bool(pinned) if pinned is not None else False,
                created_at=now,
                updated_at=now,
            )
            entries.append(result)

        _write_entries_unlocked(target, entries)
        _write_digest_unlocked(target, entries, settings)
    return result


def delete_global_entry(entry_id: str, root: Path | None = None) -> bool:
    eid = (entry_id or "").strip()
    if not eid:
        return False
    target = global_memory_root(root)
    with _store_lock(target):
        settings = _read_settings_unlocked(target)
        entries = _read_entries_unlocked(target)
        kept = [entry for entry in entries if entry.id != eid]
        if len(kept) == len(entries):
            return False
        _write_entries_unlocked(target, kept)
        _write_digest_unlocked(target, kept, settings)
    return True


def update_global_settings(
    *,
    auto_capture_enabled: bool | None = None,
    digest_token_limit: int | None = None,
    last_auto_run_at: str | None = None,
    last_auto_status: str | None = None,
    root: Path | None = None,
) -> GlobalMemorySettings:
    target = global_memory_root(root)
    with _store_lock(target):
        current = _read_settings_unlocked(target)
        next_limit = current.digest_token_limit
        if digest_token_limit is not None:
            if digest_token_limit < MIN_DIGEST_TOKEN_LIMIT or digest_token_limit > MAX_DIGEST_TOKEN_LIMIT:
                raise GlobalMemoryError(
                    f"O limite de tokens deve ficar entre {MIN_DIGEST_TOKEN_LIMIT} e {MAX_DIGEST_TOKEN_LIMIT}."
                )
            next_limit = int(digest_token_limit)
        updated = GlobalMemorySettings(
            auto_capture_enabled=current.auto_capture_enabled if auto_capture_enabled is None else bool(auto_capture_enabled),
            digest_token_limit=next_limit,
            last_auto_run_at=current.last_auto_run_at if last_auto_run_at is None else last_auto_run_at,
            last_auto_status=current.last_auto_status if last_auto_status is None else last_auto_status,
        )
        _write_settings_unlocked(target, updated)
        entries = _read_entries_unlocked(target)
        _write_digest_unlocked(target, entries, updated)
    return updated


def extract_durable_memories(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Fast deterministic extractor for durable user preferences/facts (no LLM quota cost)."""
    candidates: list[tuple[str, str]] = []
    seen_keys: set[str] = set()

    for msg in messages:
        role = str(msg.get("role") or "").lower()
        if role != "user":
            continue
        raw = str(msg.get("content") or "")
        without_code = _CODE_FENCE_RE.sub(" ", raw)
        if contains_secret(without_code):
            continue
        for segment in _SENTENCE_SPLIT_RE.split(without_code):
            sentence = _SPACE_RE.sub(" ", segment).strip(" \t-•*")
            if len(sentence) < 16 or len(sentence) > 280:
                continue
            if _TRANSIENT_NOISE_RE.search(sentence) or contains_secret(sentence):
                continue
            for label, pattern in _DURABLE_RULES:
                if pattern.search(sentence):
                    norm = _normalize_key(sentence)
                    if norm and norm not in seen_keys:
                        seen_keys.add(norm)
                        short = sentence[:64].rstrip(" ,.;:")
                        title = f"{label}: {short}"
                        candidates.append((title[:MAX_ENTRY_TITLE_CHARS], sentence))
                    break
            if len(candidates) >= 5:
                return candidates
    return candidates


def run_auto_capture(
    session_id: str,
    messages: list[dict[str, Any]],
    *,
    extractor: Callable[[list[dict[str, Any]]], list[tuple[str, str]]] | None = None,
    root: Path | None = None,
) -> int:
    """Synchronous capture worker body (callable directly in tests or from background thread)."""
    target = global_memory_root(root)
    with _store_lock(target):
        settings = _read_settings_unlocked(target)
    if not settings.auto_capture_enabled:
        return 0

    user_texts = [
        str(m.get("content") or "")
        for m in messages
        if str(m.get("role") or "").lower() == "user"
    ]
    if not user_texts:
        return 0
    fingerprint = hashlib.sha256("\n\0".join(user_texts[-12:]).encode("utf-8")).hexdigest()[:16]
    with _seen_auto_lock:
        if _seen_auto_hashes.get(session_id) == fingerprint:
            return 0
        _seen_auto_hashes[session_id] = fingerprint

    try:
        fn = extractor or extract_durable_memories
        extracted = fn(messages[-12:])
        saved = 0
        for title, content in extracted:
            if contains_secret(title) or contains_secret(content):
                continue
            try:
                save_global_entry(title, content, source="auto", root=target)
                saved += 1
            except GlobalMemoryError:
                continue
        status = f"ok: {saved} item(ns) salvo(s)" if saved else "ok: nada novo"
        update_global_settings(last_auto_run_at=_now_iso(), last_auto_status=status, root=target)
        return saved
    except Exception as exc:
        update_global_settings(
            last_auto_run_at=_now_iso(),
            last_auto_status=f"erro: {type(exc).__name__}",
            root=target,
        )
        return 0


def schedule_conversation_digest(
    session_id: str,
    messages: list[dict[str, Any]],
    *,
    root: Path | None = None,
) -> None:
    """Schedule non-blocking background capture for durable user memories."""
    if not session_id or not messages:
        return

    def _worker() -> None:
        with _auto_thread_lock:
            run_auto_capture(session_id, messages, root=root)

    thread = threading.Thread(target=_worker, name=f"koda-global-memory-{session_id[:8]}", daemon=True)
    thread.start()
