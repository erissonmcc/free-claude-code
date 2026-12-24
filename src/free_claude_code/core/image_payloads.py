"""Safe text views and token estimates for inline image payloads.

Inline image bytes must never be tokenized as ordinary text or copied into
context-summary prompts. The original provider request is left untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def redact_inline_images(value: Any) -> tuple[Any, int]:
    """Return a summary-safe copy plus approximate visual tokens for images."""
    if isinstance(value, str):
        if value.startswith("data:audio/"):
            prefix, separator, payload = value.partition(",")
            if separator and ";base64" in prefix.lower():
                # Local video WAV is mono 16 kHz/16-bit; ~42,667 base64 chars/s.
                # Estimate context audio at ~10 tokens/s, not text-base64 tokens.
                return (f"[inline audio ({prefix[5:].split(';', 1)[0]}; {len(payload)} base64 characters)]",
                        max(10, len(payload) // 4266))
        if value.startswith("data:image/"):
            prefix, separator, payload = value.partition(",")
            if separator and ";base64" in prefix.lower():
                return (
                    f"[inline image ({prefix[5:].split(';', 1)[0]}; "
                    f"{len(payload)} base64 characters)]",
                    max(85, len(payload) // 3000),
                )
        return value, 0

    if isinstance(value, Mapping):
        image_source = (
            value.get("type") == "base64"
            and isinstance(value.get("media_type"), str)
            and value["media_type"].startswith("image/")
            and isinstance(value.get("data"), str)
        )
        sanitized: dict[str, Any] = {}
        image_tokens = 0
        for key, item in value.items():
            if image_source and key == "data":
                sanitized[key] = f"[inline image; {len(item)} base64 characters]"
                image_tokens += max(85, len(item) // 3000)
            else:
                clean, cost = redact_inline_images(item)
                sanitized[key] = clean
                image_tokens += cost
        return sanitized, image_tokens

    if isinstance(value, (list, tuple)):
        results = [redact_inline_images(item) for item in value]
        clean = [item for item, _ in results]
        return (tuple(clean) if isinstance(value, tuple) else clean), sum(
            cost for _, cost in results
        )

    return value, 0
