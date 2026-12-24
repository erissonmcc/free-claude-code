"""Ordered FCC database history. Published migrations are immutable.

Add the next numbered module and append its upgrade function here. The runner
owns transactions and user_version. Migrations use explicit execute statements,
never executescript, and must not import mutable domain models or serializers.
"""

import sqlite3
from collections.abc import Callable

from . import (
    v0001_code_schema,
    v0002_code_permissions,
    v0003_code_context_usage,
    v0004_messaging_schema,
    v0005_active_code_prompts,
    v0006_claude_harness,
    v0007_run_usage,
    v0008_token_usage,
    v0009_cache_baseline,
    v0010_cache_endpoint_scope,
    v0011_vertex_cached_contents,
    v0012_screen_continuation,
    v0013_code_service_tier,
    v0014_active_work,
    v0015_code_items_user_index,
)

MIGRATIONS: tuple[tuple[int, Callable[[sqlite3.Connection], None]], ...] = (
    (1, v0001_code_schema.upgrade),
    (2, v0002_code_permissions.upgrade),
    (3, v0003_code_context_usage.upgrade),
    (4, v0004_messaging_schema.upgrade),
    (5, v0005_active_code_prompts.upgrade),
    (6, v0006_claude_harness.upgrade),
    (7, v0007_run_usage.upgrade),
    (8, v0008_token_usage.upgrade),
    (9, v0009_cache_baseline.upgrade),
    (10, v0010_cache_endpoint_scope.upgrade),
    (11, v0011_vertex_cached_contents.upgrade),
    (12, v0012_screen_continuation.upgrade),
    (13, v0013_code_service_tier.upgrade),
    (14, v0014_active_work.upgrade),
    (15, v0015_code_items_user_index.upgrade),
)
