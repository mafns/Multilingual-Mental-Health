import os
import json
import sqlite3
import logging
from datetime import datetime
from typing import Dict, Any, Optional, MutableMapping, Iterator

log = logging.getLogger("intake.session_store")

DB_DIR = "storage"
DB_PATH = os.path.join(DB_DIR, "sessions.db")

# Keys stored in their own columns. Any other key in a session dict is kept in the
# `extra` JSON column, so fields added by new features persist without a schema change.
_COLUMN_KEYS = {
    "session_id", "language", "region", "history", "turn_records",
    "immediate_safety_risk", "cumulative_duration_s", "current_state",
    "state_retries", "recording_consent", "ai_consent", "created_at", "updated_at",
}


class SQLiteSessionStore(MutableMapping[str, Dict[str, Any]]):
    """
    SQLite-backed session storage replacing the in-memory SERVER_SESSIONS dictionary.
    Supports standard dict syntax (store[session_id], session_id in store, store.get(), etc.)
    and persists history, turn records, consent flags, and state across backend restarts.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    language TEXT NOT NULL,
                    region TEXT NOT NULL DEFAULT 'US',
                    history TEXT NOT NULL,
                    turn_records TEXT NOT NULL,
                    immediate_safety_risk INTEGER NOT NULL DEFAULT 0,
                    cumulative_duration_s REAL NOT NULL DEFAULT 0.0,
                    current_state TEXT NOT NULL DEFAULT 'q1_affect',
                    state_retries INTEGER NOT NULL DEFAULT 0,
                    recording_consent INTEGER NOT NULL DEFAULT 1,
                    ai_consent INTEGER NOT NULL DEFAULT 1,
                    extra TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Databases created before state_retries existed need the column added.
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)")}
            if "state_retries" not in columns:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN state_retries INTEGER NOT NULL DEFAULT 0"
                )
            if "extra" not in columns:
                conn.execute("ALTER TABLE sessions ADD COLUMN extra TEXT NOT NULL DEFAULT '{}'")
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        extra = json.loads(row["extra"] or "{}")
        return {
            **extra,
            "session_id": row["session_id"],
            "language": row["language"],
            "region": row["region"],
            "history": json.loads(row["history"]),
            "turn_records": json.loads(row["turn_records"]),
            "immediate_safety_risk": bool(row["immediate_safety_risk"]),
            "cumulative_duration_s": float(row["cumulative_duration_s"]),
            "current_state": row["current_state"],
            "state_retries": int(row["state_retries"]),
            "recording_consent": bool(row["recording_consent"]),
            "ai_consent": bool(row["ai_consent"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def __getitem__(self, session_id: str) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            )
            row = cursor.fetchone()
            if not row:
                raise KeyError(f"Session {session_id} not found.")
            return self._row_to_dict(row)

    def __setitem__(self, session_id: str, value: Dict[str, Any]) -> None:
        now = datetime.utcnow().isoformat()
        history_json = json.dumps(value.get("history", []), ensure_ascii=False)
        turn_records_json = json.dumps(value.get("turn_records", []), ensure_ascii=False)
        language = value.get("language", "en")
        region = value.get("region", "US")
        immediate_safety_risk = 1 if value.get("immediate_safety_risk") else 0
        cumulative_duration_s = float(value.get("cumulative_duration_s", 0.0))
        current_state = value.get("current_state", "q1_affect")
        state_retries = int(value.get("state_retries", 0))
        recording_consent = 1 if value.get("recording_consent", True) else 0
        ai_consent = 1 if value.get("ai_consent", True) else 0
        extra_json = json.dumps(
            {k: v for k, v in value.items() if k not in _COLUMN_KEYS}, ensure_ascii=False
        )

        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT created_at FROM sessions WHERE session_id = ?", (session_id,)
            )
            row = cursor.fetchone()
            created_at = row["created_at"] if row else now

            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, language, region, history, turn_records,
                    immediate_safety_risk, cumulative_duration_s, current_state,
                    state_retries, recording_consent, ai_consent, extra, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    language = excluded.language,
                    region = excluded.region,
                    history = excluded.history,
                    turn_records = excluded.turn_records,
                    immediate_safety_risk = excluded.immediate_safety_risk,
                    cumulative_duration_s = excluded.cumulative_duration_s,
                    current_state = excluded.current_state,
                    state_retries = excluded.state_retries,
                    recording_consent = excluded.recording_consent,
                    ai_consent = excluded.ai_consent,
                    extra = excluded.extra,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    language,
                    region,
                    history_json,
                    turn_records_json,
                    immediate_safety_risk,
                    cumulative_duration_s,
                    current_state,
                    state_retries,
                    recording_consent,
                    ai_consent,
                    extra_json,
                    created_at,
                    now,
                ),
            )
            conn.commit()

    def __delitem__(self, session_id: str) -> None:
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            if cursor.rowcount == 0:
                raise KeyError(f"Session {session_id} not found.")
            conn.commit()

    def __iter__(self) -> Iterator[str]:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT session_id FROM sessions")
            for row in cursor.fetchall():
                yield row["session_id"]

    def __len__(self) -> int:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM sessions")
            return cursor.fetchone()[0]

    def get(self, session_id: str, default: Any = None) -> Optional[Dict[str, Any]]:
        try:
            return self[session_id]
        except KeyError:
            return default