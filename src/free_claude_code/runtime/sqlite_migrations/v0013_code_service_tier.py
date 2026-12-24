"""Persist optional service_tier (e.g. Fast / priority mode) on code_sessions."""

import sqlite3


def upgrade(connection: sqlite3.Connection) -> None:
    connection.execute("ALTER TABLE code_sessions ADD COLUMN service_tier TEXT")
