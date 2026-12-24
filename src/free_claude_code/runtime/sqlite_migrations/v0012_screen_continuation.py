"""Keep the first native turn of a live screen continuation."""

import sqlite3


def upgrade(connection: sqlite3.Connection) -> None:
    connection.execute("ALTER TABLE code_runs ADD COLUMN previous_native_turn_id TEXT")
