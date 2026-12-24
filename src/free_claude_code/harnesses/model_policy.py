"""Shared effort choices for FCC-generated native client catalogs."""

from free_claude_code.application.model_catalog import CatalogModel

SUPPORTED_REASONING_LEVELS = {
    "none": "Turn reasoning off",
    "low": "Fast responses with lighter reasoning",
    "medium": "Balances speed and reasoning depth for everyday tasks",
    "high": "Greater reasoning depth for complex problems",
    "xhigh": "Extra high reasoning depth for complex problems",
    "persistent": "Keep working on long-running tasks",
    "max": "Maximum reasoning effort",
    "ultra": "For demanding work using multiple agents",
}
_ASTRA_ONLY_LEVELS = frozenset({"ultra", "persistent"})
DEFAULT_REASONING_LEVEL = "medium"


def reasoning_levels(model: CatalogModel) -> tuple[str, ...]:
    if model.supports_reasoning is False:
        return ()
    if model.is_astra_63:
        return tuple(SUPPORTED_REASONING_LEVELS)
    return tuple(
        level for level in SUPPORTED_REASONING_LEVELS if level not in _ASTRA_ONLY_LEVELS
    )
