"""Partial covering index so session listing avoids scanning huge code_items blobs."""

import sqlite3


def upgrade(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE INDEX IF NOT EXISTS code_items_user_sent_at "
        "ON code_items(session_id, run_id, CAST(json_extract(raw, '$.sent_at') AS INTEGER)) "
        "WHERE kind = 'user'"
    )
