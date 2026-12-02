"""Loopback screen-share state store, atomic disk cache, and HTTP endpoints."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import OpenAIResponsesRequest

from .admin_security import require_loopback_admin

MAX_FRAME_BYTES = 4 * 1024 * 1024
JPEG_MAGIC = b"\xff\xd8"
DEFAULT_STALE_TIMEOUT_MS = 35_000
ALLOWED_HARNESSES = frozenset({"claude", "codex", "antigravity"})
FCC_MAIN_AGENT_MARKER = "[fcc:main-agent]"
_SESSION_PROXY_PATH_RE = re.compile(r"^/s/[^/]+(/v1(?:/.*)?)$")

ScreenShareHarness = Literal["claude", "codex", "antigravity"]


def normalize_session_proxy_path(path: str) -> str:
    """Strip `/s/<session_id>` prefix from session-scoped `/v1/...` proxy paths."""
    match = _SESSION_PROXY_PATH_RE.match(path)
    return match.group(1) if match else path


class InvalidScreenShareFrameError(ValueError):
    """Raised when a submitted screen-share frame or its metadata is invalid."""


class ScreenSharePayloadTooLargeError(ValueError):
    """Raised when a submitted screen-share frame exceeds MAX_FRAME_BYTES."""


@dataclass(frozen=True, slots=True)
class ScreenShareSnapshot:
    active: bool
    harness: str | None
    session_id: str | None
    revision: int
    last_injected_revision: int
    frame_count: int
    timestamps: str
    width: int
    height: int
    storyboard_b64: str
    updated_at_ms: int
    last_heartbeat_ms: int


def build_caption(snapshot: ScreenShareSnapshot) -> str:
    return (
        f"[Compartilhamento de tela ao vivo — atualização automática (rev {snapshot.revision})]\n"
        f"Esta imagem única contém {snapshot.frame_count} capturas cronológicas recentes da tela real "
        f"do celular do usuário ({snapshot.timestamps}), da esquerda para a direita / cima para baixo. "
        'O último quadro marcado como "AGORA" é o estado atual da tela. '
        "Use isso como feedback visual em tempo real para o seu trabalho atual."
    )


def _has_opt_out_header(headers: Mapping[str, str] | None) -> bool:
    if not headers:
        return False
    for key, value in headers.items():
        if key.lower() == "x-fcc-no-screen-share":
            return value.strip().lower() in {"1", "true", "yes"}
    return False


def _system_has_main_agent_marker(system: object) -> bool:
    if isinstance(system, str):
        return FCC_MAIN_AGENT_MARKER in system
    if isinstance(system, list):
        for block in system:
            if isinstance(block, Mapping):
                text = block.get("text")
                if isinstance(text, str) and FCC_MAIN_AGENT_MARKER in text:
                    return True
    return False


def is_eligible_claude_request(
    raw: Mapping[str, Any],
    headers: Mapping[str, str] | None,
    fcc_session_id: str | None,
) -> bool:
    if not fcc_session_id or not fcc_session_id.strip():
        return False
    if _has_opt_out_header(headers):
        return False
    tools = raw.get("tools")
    if not isinstance(tools, list) or not tools:
        return False
    if "messages" in raw:
        messages = raw.get("messages")
        if not isinstance(messages, list) or not messages:
            return False
    return _system_has_main_agent_marker(raw.get("system"))


def inject_claude_storyboard(
    raw: JsonObject, snapshot: ScreenShareSnapshot
) -> JsonObject:
    caption_block: JsonObject = {
        "type": "text",
        "text": build_caption(snapshot),
    }
    image_block: JsonObject = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": snapshot.storyboard_b64,
        },
    }
    messages = raw.get("messages")
    if not isinstance(messages, list) or not messages:
        return dict(raw)

    copied_messages = list(messages)
    last_message = copied_messages[-1]
    if isinstance(last_message, Mapping) and last_message.get("role") == "user":
        content = last_message.get("content")
        if isinstance(content, list):
            new_content: list[Any] = [*content, caption_block, image_block]
        elif isinstance(content, str):
            new_content = (
                [{"type": "text", "text": content}, caption_block, image_block]
                if content
                else [caption_block, image_block]
            )
        else:
            new_content = [caption_block, image_block]
        copied_messages[-1] = {**last_message, "content": new_content}
    else:
        copied_messages.append(
            {
                "role": "user",
                "content": [caption_block, image_block],
            }
        )
    return {**raw, "messages": copied_messages}


def is_eligible_codex_request(
    request_data: OpenAIResponsesRequest,
    headers: Mapping[str, str] | None,
    fcc_session_id: str | None,
) -> bool:
    if not fcc_session_id or not fcc_session_id.strip():
        return False
    if _has_opt_out_header(headers):
        return False
    if not isinstance(request_data.tools, list) or not request_data.tools:
        return False
    if request_data.stream is False:
        return False
    if not request_data.model or not request_data.model.strip():
        return False
    return request_data.input not in (None, "", [])


def inject_codex_storyboard(
    request_data: OpenAIResponsesRequest, snapshot: ScreenShareSnapshot
) -> OpenAIResponsesRequest:
    injected_message: JsonObject = {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": build_caption(snapshot)},
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{snapshot.storyboard_b64}",
            },
        ],
    }
    raw_input = request_data.input
    if isinstance(raw_input, list):
        new_input: list[Any] = [*raw_input, injected_message]
    elif isinstance(raw_input, str):
        new_input = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": raw_input}],
            },
            injected_message,
        ]
    else:
        new_input = [injected_message]
    return request_data.model_copy(update={"input": new_input})


class ScreenShareStore:
    """Thread- and async-safe store with atomic disk persistence for screen sharing."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        stale_timeout_ms: int = DEFAULT_STALE_TIMEOUT_MS,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.cache_dir = (
            cache_dir
            if cache_dir is not None
            else Path.home() / ".cache" / "fcc-screen-share"
        )
        self.stale_timeout_ms = stale_timeout_ms
        self._now_ms = (
            now_ms if now_ms is not None else (lambda: int(time.time() * 1000))
        )
        self._claim_lock = asyncio.Lock()
        self._state_lock = threading.RLock()

        self._active = False
        self._harness: str | None = None
        self._session_id: str | None = None
        self._revision = 0
        self._last_injected_revision = 0
        self._frame_count = 0
        self._timestamps = ""
        self._width = 0
        self._height = 0
        self._storyboard_b64 = ""
        self._updated_at_ms = 0
        self._last_heartbeat_ms = 0

    def _status_dict_locked(self) -> dict[str, object]:
        return {
            "active": self._active,
            "harness": self._harness,
            "session_id": self._session_id,
            "revision": self._revision,
            "last_injected_revision": self._last_injected_revision,
            "frame_count": self._frame_count,
            "timestamps": self._timestamps,
            "width": self._width,
            "height": self._height,
            "updated_at_ms": self._updated_at_ms,
            "last_heartbeat_ms": self._last_heartbeat_ms,
        }

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.cache_dir,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(data)
                tmp_file.flush()
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _write_state_locked(self) -> None:
        payload = json.dumps(
            self._status_dict_locked(), ensure_ascii=False, indent=2
        ).encode("utf-8")
        self._atomic_write_bytes(self.cache_dir / "state.json", payload)

    def _remove_latest_jpg_locked(self) -> None:
        (self.cache_dir / "latest.jpg").unlink(missing_ok=True)

    def _clear_frame_buffer_locked(self) -> None:
        self._frame_count = 0
        self._timestamps = ""
        self._width = 0
        self._height = 0
        self._storyboard_b64 = ""

    def _expire_if_stale_locked(self, now: int) -> bool:
        if (
            self._active
            and (now - self._last_heartbeat_ms) > self.stale_timeout_ms
        ):
            self._active = False
            self._clear_frame_buffer_locked()
            self._updated_at_ms = now
            self._remove_latest_jpg_locked()
            self._write_state_locked()
            return True
        return False

    def start(
        self, harness: str, session_id: str | None = None
    ) -> dict[str, object]:
        clean_harness = harness.strip()
        clean_session = (
            session_id.strip() if session_id and session_id.strip() else None
        )
        with self._state_lock:
            now = self._now_ms()
            self._expire_if_stale_locked(now)
            preserve_pending = (
                self._active
                and self._harness == clean_harness
                and self._session_id is None
                and clean_session is not None
            )
            if not preserve_pending:
                self._revision = 0
                self._clear_frame_buffer_locked()
                self._remove_latest_jpg_locked()
            self._active = True
            self._harness = clean_harness
            self._session_id = clean_session
            self._last_injected_revision = 0
            self._updated_at_ms = now
            self._last_heartbeat_ms = now
            self._write_state_locked()
            return {"ok": True, **self._status_dict_locked()}

    def update_frame(
        self,
        *,
        harness: str,
        session_id: str | None,
        revision: int,
        frame_count: int,
        timestamps: str,
        width: int,
        height: int,
        jpeg_bytes: bytes,
    ) -> dict[str, object]:
        if len(jpeg_bytes) > MAX_FRAME_BYTES:
            raise ScreenSharePayloadTooLargeError(
                "Screen share frame exceeds 4 MB limit."
            )
        if len(jpeg_bytes) < 2 or not jpeg_bytes.startswith(JPEG_MAGIC):
            raise InvalidScreenShareFrameError("Invalid JPEG frame payload.")
        if revision < 1 or frame_count < 1 or width < 0 or height < 0:
            raise InvalidScreenShareFrameError(
                "Invalid screen share frame metadata."
            )

        clean_harness = harness.strip()
        clean_session = (
            session_id.strip() if session_id and session_id.strip() else None
        )
        with self._state_lock:
            now = self._now_ms()
            self._expire_if_stale_locked(now)
            if not self._active or self._harness != clean_harness:
                return {
                    "ok": False,
                    "revision": self._revision,
                    "last_injected_revision": self._last_injected_revision,
                }
            if (
                self._session_id is not None
                and clean_session is not None
                and self._session_id != clean_session
            ):
                return {
                    "ok": False,
                    "revision": self._revision,
                    "last_injected_revision": self._last_injected_revision,
                }
            if revision < self._revision:
                return {
                    "ok": False,
                    "revision": self._revision,
                    "last_injected_revision": self._last_injected_revision,
                }
            if self._session_id is None and clean_session is not None:
                self._session_id = clean_session
            self._revision = revision
            self._frame_count = frame_count
            self._timestamps = timestamps
            self._width = width
            self._height = height
            self._storyboard_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            self._updated_at_ms = now
            self._last_heartbeat_ms = now
            self._atomic_write_bytes(self.cache_dir / "latest.jpg", jpeg_bytes)
            self._write_state_locked()
            return {
                "ok": True,
                "revision": self._revision,
                "last_injected_revision": self._last_injected_revision,
            }

    def heartbeat(self, harness: str | None = None) -> dict[str, object]:
        clean_harness = (
            harness.strip() if harness and harness.strip() else None
        )
        with self._state_lock:
            now = self._now_ms()
            self._expire_if_stale_locked(now)
            if not self._active or (
                clean_harness is not None and self._harness != clean_harness
            ):
                return {"ok": False, **self._status_dict_locked()}
            self._last_heartbeat_ms = now
            self._write_state_locked()
            return {"ok": True, **self._status_dict_locked()}

    def stop(self, harness: str | None = None) -> dict[str, object]:
        clean_harness = (
            harness.strip() if harness and harness.strip() else None
        )
        with self._state_lock:
            now = self._now_ms()
            if (
                clean_harness is not None
                and self._active
                and self._harness is not None
                and self._harness != clean_harness
            ):
                return {"ok": False, **self._status_dict_locked()}
            self._active = False
            self._clear_frame_buffer_locked()
            self._revision = 0
            self._last_injected_revision = 0
            self._updated_at_ms = now
            self._remove_latest_jpg_locked()
            self._write_state_locked()
            return {"ok": True, **self._status_dict_locked()}

    def status(self) -> dict[str, object]:
        with self._state_lock:
            self._expire_if_stale_locked(self._now_ms())
            return self._status_dict_locked()

    async def claim_for_injection(
        self, *, harness: str, session_id: str | None
    ) -> ScreenShareSnapshot | None:
        clean_harness = harness.strip()
        clean_session = (
            session_id.strip() if session_id and session_id.strip() else None
        )
        async with self._claim_lock:
            with self._state_lock:
                now = self._now_ms()
                self._expire_if_stale_locked(now)
                if not self._active:
                    return None
                if self._harness != clean_harness:
                    return None
                if self._session_id and self._session_id != clean_session:
                    return None
                if (
                    not self._storyboard_b64
                    or self._revision <= self._last_injected_revision
                ):
                    return None
                self._last_injected_revision = self._revision
                self._write_state_locked()
                return ScreenShareSnapshot(
                    active=self._active,
                    harness=self._harness,
                    session_id=self._session_id,
                    revision=self._revision,
                    last_injected_revision=self._last_injected_revision,
                    frame_count=self._frame_count,
                    timestamps=self._timestamps,
                    width=self._width,
                    height=self._height,
                    storyboard_b64=self._storyboard_b64,
                    updated_at_ms=self._updated_at_ms,
                    last_heartbeat_ms=self._last_heartbeat_ms,
                )


SCREEN_SHARE_STORE = ScreenShareStore()

router = APIRouter(dependencies=[Depends(require_loopback_admin)])


class StartScreenSharePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    harness: ScreenShareHarness
    session_id: str | None = Field(default=None, max_length=256)


class HarnessControlPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    harness: ScreenShareHarness | None = None


def _parse_int_header(
    request: Request,
    name: str,
    *,
    required: bool = False,
    default: int = 0,
    minimum: int = 0,
) -> int:
    raw = request.headers.get(name)
    if raw is None or not raw.strip():
        if required:
            raise HTTPException(
                status_code=400, detail=f"Missing required header: {name}"
            )
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid integer header: {name}"
        ) from exc
    if value < minimum:
        raise HTTPException(
            status_code=400, detail=f"Header {name} must be >= {minimum}"
        )
    return value


@router.post("/admin/api/code/screen-share/start")
async def start_screen_share(
    payload: StartScreenSharePayload,
) -> dict[str, object]:
    return SCREEN_SHARE_STORE.start(payload.harness, payload.session_id)


@router.post("/admin/api/code/screen-share/frame")
async def upload_screen_share_frame(request: Request) -> dict[str, object]:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_FRAME_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Screen share frame exceeds 4 MB limit.",
                )
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_FRAME_BYTES:
            raise HTTPException(
                status_code=413, detail="Screen share frame exceeds 4 MB limit."
            )
        chunks.append(chunk)
    jpeg_bytes = b"".join(chunks)

    if len(jpeg_bytes) < 2 or not jpeg_bytes.startswith(JPEG_MAGIC):
        raise HTTPException(
            status_code=400, detail="Invalid JPEG frame payload."
        )

    harness = (request.headers.get("x-screen-share-harness") or "").strip()
    if harness not in ALLOWED_HARNESSES:
        raise HTTPException(
            status_code=400, detail="Invalid or missing X-Screen-Share-Harness."
        )
    session_id = (
        request.headers.get("x-screen-share-session-id") or ""
    ).strip() or None
    revision = _parse_int_header(
        request, "X-Screen-Share-Revision", required=True, minimum=1
    )
    frame_count = _parse_int_header(
        request, "X-Screen-Share-Frame-Count", default=1, minimum=1
    )
    width = _parse_int_header(
        request, "X-Screen-Share-Width", default=0, minimum=0
    )
    height = _parse_int_header(
        request, "X-Screen-Share-Height", default=0, minimum=0
    )
    timestamps = (
        request.headers.get("x-screen-share-timestamps") or ""
    ).strip()

    try:
        return SCREEN_SHARE_STORE.update_frame(
            harness=harness,
            session_id=session_id,
            revision=revision,
            frame_count=frame_count,
            timestamps=timestamps,
            width=width,
            height=height,
            jpeg_bytes=jpeg_bytes,
        )
    except ScreenSharePayloadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidScreenShareFrameError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/admin/api/code/screen-share/heartbeat")
async def heartbeat_screen_share(
    payload: HarnessControlPayload | None = Body(default=None),
) -> dict[str, object]:
    return SCREEN_SHARE_STORE.heartbeat(payload.harness if payload else None)


@router.post("/admin/api/code/screen-share/stop")
async def stop_screen_share(
    payload: HarnessControlPayload | None = Body(default=None),
) -> dict[str, object]:
    return SCREEN_SHARE_STORE.stop(payload.harness if payload else None)


@router.get("/admin/api/code/screen-share/status")
async def status_screen_share() -> dict[str, object]:
    return SCREEN_SHARE_STORE.status()
