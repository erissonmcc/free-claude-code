"""Normalize legacy session-scoped inference URLs."""

import re

_SESSION_PROXY_PATH_RE = re.compile(r"^/s/[^/]+(/v1(?:/.*)?)$")


def normalize_session_proxy_path(path: str) -> str:
    """Strip `/s/<session_id>` prefix from session-scoped `/v1/...` proxy paths."""
    match = _SESSION_PROXY_PATH_RE.match(path)
    return match.group(1) if match else path
