"""Per-request opt-in for streaming inert Koda previews through the proxy."""

from contextlib import contextmanager
from contextvars import ContextVar
from secrets import token_urlsafe

HEADER = "x-fcc-visual-preview"
VISUAL_TOOLS = frozenset({"generate_ui", "compose_message"})
_outstanding: dict[str,tuple[str,...]] = {}
visual_preview_enabled: ContextVar[bool] = ContextVar("visual_preview_enabled", default=False)


@contextmanager
def issue_visual_preview(*, uploaded_videos: tuple[str,...] = ()):
    """The Instant worker and local API run in the same process."""
    nonce = token_urlsafe(24)
    _outstanding[nonce]=uploaded_videos
    try:
        yield nonce
    finally:
        _outstanding.pop(nonce,None)


@contextmanager
def allow_visual_preview(nonce: str | None):
    uploads = _outstanding.pop(nonce,None) if nonce is not None else None
    bound = visual_preview_enabled.set(uploads is not None)
    try:
        yield uploads
    finally:
        visual_preview_enabled.reset(bound)
