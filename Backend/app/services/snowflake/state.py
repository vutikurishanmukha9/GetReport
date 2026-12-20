"""Durable Snowflake import state and user-owned connection settings."""

import hashlib
import hmac
import json

from app.db import get_db_connection


def _fingerprint(session_id: str) -> str:
    return hashlib.sha256(session_id.encode()).hexdigest()


def matches_session(imported: dict, session_id: str | None) -> bool:
    return bool(session_id and hmac.compare_digest(imported["session_fingerprint"], _fingerprint(session_id)))


def create_import(task_id: str, session_id: str) -> None:
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO snowflake_imports (task_id, session_fingerprint) VALUES (?, ?)",
            (task_id, _fingerprint(session_id)),
        )
        conn.commit()


def get_import(task_id: str) -> dict | None:
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT query_id, phase, cancel_requested, session_fingerprint FROM snowflake_imports WHERE task_id = ?",
            (task_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def set_import_phase(task_id: str, phase: str, query_id: str | None = None) -> bool:
    with get_db_connection() as conn:
        result = conn.execute(
            """
            UPDATE snowflake_imports
            SET phase = ?, query_id = COALESCE(?, query_id)
            WHERE task_id = ?
              AND phase NOT IN ('completed', 'cancelled', 'failed')
              AND (? != 'finalizing' OR cancel_requested = 0)
            """,
            (phase, query_id, task_id, phase),
        )
        updated = result.rowcount == 1
        conn.commit()
    return updated


def request_cancel(task_id: str) -> bool:
    with get_db_connection() as conn:
        result = conn.execute(
            """
            UPDATE snowflake_imports SET cancel_requested = 1
            WHERE task_id = ? AND phase IN ('queued', 'running', 'downloading')
            """,
            (task_id,),
        )
        updated = result.rowcount == 1
        conn.commit()
    return updated


def list_profiles(owner_id: str) -> list[dict]:
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT name, settings_json FROM snowflake_profiles WHERE owner_id = ? ORDER BY name LIMIT 50",
            (owner_id,),
        ).fetchall()
    return [{"name": row["name"], **json.loads(row["settings_json"])} for row in rows]


def save_profile(owner_id: str, name: str, settings: dict) -> None:
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO snowflake_profiles (owner_id, name, settings_json) VALUES (?, ?, ?)
            ON CONFLICT (owner_id, name) DO UPDATE SET settings_json = excluded.settings_json
            """,
            (owner_id, name, json.dumps(settings)),
        )
        conn.commit()


def delete_profile(owner_id: str, name: str) -> None:
    with get_db_connection() as conn:
        conn.execute("DELETE FROM snowflake_profiles WHERE owner_id = ? AND name = ?", (owner_id, name))
        conn.commit()
