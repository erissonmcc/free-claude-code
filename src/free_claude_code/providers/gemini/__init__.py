"""Google AI Studio Gemini (OpenAI-compat) adapter."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .client import GeminiProvider

__all__ = ["GeminiProvider"]


def __getattr__(name: str):
    if name == "GeminiProvider":
        from .client import GeminiProvider

        globals()[name] = GeminiProvider
        return GeminiProvider
    raise AttributeError(name)
