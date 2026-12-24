"""Present Koda visuals locally without exposing a phantom function to the Codex CLI."""
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from free_claude_code import graphics
from .local_video import CapturePresenter
from . import work_preview

NAME = "compose_message"
PREVIEW = "preview_miniapp"
# Only hashes enter this cache, isolated by trusted session/run/launcher generation;
# no HTML, screen captures, logs or authorization secrets persist in this registry.
_APPROVED = OrderedDict()
_MAX_RUNS = 128


def digest(html):
    return hashlib.sha256(html.encode("utf-8")).hexdigest()


def approved(scope):
    entry = _APPROVED.get(scope)
    if entry and time.monotonic() - entry[0] <= 6 * 3600:
        return entry[1]
    _APPROVED.pop(scope, None)
    return ()


def record_preview(scope, args, parts):
    if not isinstance(scope, tuple) or len(scope) != 3 or not all(scope) or not isinstance(args, dict) or not isinstance(args.get("html"), str):
        return False
    try:
        result = json.loads(parts[0]["text"])
    except (ValueError, TypeError, IndexError, KeyError):
        return False
    sha = digest(args["html"])
    if not (isinstance(result, dict) and result.get("ok") is True and result.get("digest") == sha and
            any(isinstance(p, dict) and p.get("type") == "input_image" and p.get("image_url") for p in parts)):
        return False
    hashes = list(approved(scope))
    _APPROVED.pop(scope, None)
    _APPROVED[scope] = (time.monotonic(), tuple(dict.fromkeys([*hashes, sha]))[-32:])
    while len(_APPROVED) > _MAX_RUNS:
        _APPROVED.popitem(last=False)
    return True


def verify_miniapps(raw, scope):
    args = json.loads(raw)
    if not isinstance(args, dict) or not isinstance(args.get("parts"), list):
        raise ValueError("Provide an ordered parts array.")
    for part in args["parts"]:
        if isinstance(part, dict) and "miniapp" in part:
            html = part["miniapp"]
            if not isinstance(html,str) or digest(html) not in approved(scope):
                raise ValueError("First call preview_miniapp with the exact final HTML, inspect its screenshot and diagnostics, fix problems and preview again. No version has been published.")


_GUIDANCE = graphics.INSTANT_VISUAL_GUIDANCE.replace(
    "flow for Instant", "flow for this Koda Work conversation"
).replace(
    "To edit an existing HTML miniapp, use read_miniapp for its supplied version handle, then edit_miniapp with exact replacements and one new ID. "
    "The new immutable version is shown automatically; do not emit source or a revision fence unless asked to show source itself.",
    "For a new variant, compose a new visual; do not claim unavailable editing tools."
) + (
    "\nIn Work/effort mode, draft privately. Do not output interim UI, HTML, screenshots or draft source to the chat. "
    "For HTML, first call preview_miniapp with the exact HTML, use appropriate interaction checks, then inspect its screenshot and results. "
    "Fix any problems privately and preview again. Never claim a test succeeded if the private browser was unavailable or failed. "
    "Only after review call compose_message once with the approved unmodified HTML. For native tags and charts check the actual component contract "
    "and privately test the layout/behavior where possible. No preview tool is needed for plain prose or a literal-code request."
)


def setup(body):
    tools = body.get("tools") or []
    # Do not shadow or intercept a caller-owned tool of the same name.
    if body.get("tool_choice") not in (None, "auto") or any(
        isinstance(t, dict) and t.get("name") in {NAME, PREVIEW} for t in tools
    ):
        return body, False
    return {**body, "instructions": (body.get("instructions") or "") + "\n\n" + _GUIDANCE,
            "tools": [*tools, work_preview.TOOL, {"type": "function", "name": NAME, "strict": False,
                "description": "Render the final inline Koda chat response directly, including ordered text, interactive visuals or a playable miniapp. Not for plain-text or source-code requests.",
                "parameters": graphics.COMPOSE_MESSAGE_SCHEMA}]}, True


def is_visual(item):
    return isinstance(item, dict) and item.get("type") == "function_call" and item.get("name") == NAME


def without_rehearsals(history):
    ids = {i.get("call_id") for i in history if isinstance(i,dict) and i.get("type")=="function_call" and i.get("name")==PREVIEW}
    return [i for i in history if not (isinstance(i,dict) and i.get("type") in {"function_call", "function_call_output"} and i.get("call_id") in ids)]


def is_private(item):
    return isinstance(item, dict) and item.get("type") == "function_call" and item.get("name") in {NAME, PREVIEW}


@dataclass
class _Preview:
    chunks: list[str] = field(default_factory=list)
    size: int = 0


class _PublicStream:
    """Forward all normal tool, text, reasoning, usage and lifecycle events unchanged in meaning."""
    def __init__(self, inner):
        self.inner = inner
        self.hidden = set()
        self.ids = set()
        self.client_indices = set()
        self.client_ids = set()
        self.seq = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def feed(self, kind, payload):
        idx = payload.get("output_index")
        item = payload.get("item")
        if is_private(item):
            if idx is not None:
                self.hidden.add(idx)
            if item.get("id"):
                self.ids.add(item["id"])
            return ()
        if idx in self.hidden or payload.get("item_id") in self.ids:
            return ()
        if isinstance(item,dict) and item.get("type")=="function_call":
            if idx is not None:
                self.client_indices.add(idx)
            if item.get("id"):
                self.client_ids.add(item["id"])
        if kind.startswith("response.function_call_arguments.") and (
            idx not in self.client_indices and payload.get("item_id") not in self.client_ids
        ):
            # A malformed anonymous delta could be a private HTML draft. Ordinary
            # named client completions still carry their full canonical arguments.
            return ()
        response = payload.get("response")
        if isinstance(response, dict) and isinstance(response.get("output"), list):
            payload = {**payload, "response": {**response, "output": [i for i in response["output"] if not is_private(i)]}}
        if isinstance(idx, int) and self.hidden:
            payload = {**payload, "output_index": idx - sum(i < idx for i in self.hidden)}
        if isinstance(payload.get("sequence_number"), int):
            payload = {**payload, "sequence_number": self.seq}
            self.seq += 1
        return self.inner.feed(kind, payload)


class VisualCapture(CapturePresenter):
    def __init__(self, inner, sink):
        super().__init__(_PublicStream(inner), True)
        self.sink = sink
        self.previews = {}
        self.items = {}
        self.indices = {}

    def feed(self, kind, payload):
        self._buffer_private_arguments(kind, payload)
        return super().feed(kind, payload)

    def _buffer_private_arguments(self, kind, payload):
        item = payload.get("item")
        if is_visual(item) and item.get("call_id"):
            cid = item["call_id"]
            self.previews.setdefault(cid, _Preview())
            if item.get("id"):
                self.items[item["id"]] = cid
            if isinstance(payload.get("output_index"), int):
                self.indices[payload["output_index"]] = cid
            # Some native streams supply an initial argument prefix in item.added.
            delta = item.get("arguments") if kind == "response.output_item.added" else None
        elif kind == "response.function_call_arguments.delta":
            cid = self.items.get(payload.get("item_id")) or self.indices.get(payload.get("output_index"))
            delta = payload.get("delta")
        else:
            return
        if not cid or not isinstance(delta, str) or not delta:
            return
        preview = self.previews[cid]
        preview.size += len(delta)
        if preview.size > graphics.COMPOSE_ARGUMENT_LIMIT:
            preview.chunks.clear()
            return
        preview.chunks.append(delta)

    async def finish(self, call, scope):
        cid = call.get("call_id")
        if not isinstance(cid, str) or not cid:
            raise ValueError("Missing visual call identifier.")
        p = self.previews.setdefault(cid, _Preview())
        raw = call.get("arguments") or "".join(p.chunks)
        if not isinstance(raw, str) or len(raw) > graphics.COMPOSE_ARGUMENT_LIMIT or p.size > graphics.COMPOSE_ARGUMENT_LIMIT:
            raise ValueError("Visual arguments exceed the source limit.")
        verify_miniapps(raw, scope)
        # The application does the final strict validation before committing its projection.
        # Stable across delivery retries in this generation; different after regeneration.
        # This is only an idempotency key, never an Android render grant.
        receipt_key = "vc_" + digest(json.dumps([*scope,cid], separators=(",",":"), ensure_ascii=True))
        await self.sink(receipt_key, raw, status="completed")
