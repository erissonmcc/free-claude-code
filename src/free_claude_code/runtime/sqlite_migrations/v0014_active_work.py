"""Persist the effective-work clock independently of transient error metadata."""

import sqlite3


def upgrade(connection: sqlite3.Connection) -> None:
    connection.execute(
        "ALTER TABLE code_runs ADD COLUMN active_work_ms INTEGER CHECK(active_work_ms >= 0)"
    )
    connection.execute(
        "ALTER TABLE code_runs ADD COLUMN active_work_started_at INTEGER CHECK(active_work_started_at >= 0)"
    )
