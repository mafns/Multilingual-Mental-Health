import os
import json
import sqlite3
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, MutableMapping, Iterator

from app.data_crypto import encrypt_text, decrypt_text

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


def utc_now_iso() -> str:
    """Naive UTC ISO timestamp, matching rows written before timestamps were timezone-aware."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def _seal(value: Any) -> str:
    """JSON-encodes and encrypts a value for a patient-data column."""
    return encrypt_text(json.dumps(value, ensure_ascii=False))


def _open(stored: Optional[str], default: Any) -> Any:
    """Decrypts a patient-data column. Rows written before encryption hold plain JSON, which is
    still read, and is encrypted the next time the row is written."""
    if not stored:
        return default
    if stored[0] in "[{":
        return json.loads(stored)
    return json.loads(decrypt_text(stored))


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
            # One evaluator summary per session: finalizing again replaces it instead of adding a copy.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    session_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    finalized_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Every review is kept, so later corrections leave an audit trail.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    flag_id TEXT NOT NULL,
                    record TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS reviews_by_session ON reviews(session_id)")
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        extra = _open(row["extra"], {})
        return {
            **extra,
            "session_id": row["session_id"],
            "language": row["language"],
            "region": row["region"],
            "history": _open(row["history"], []),
            "turn_records": _open(row["turn_records"], []),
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
        now = utc_now_iso()
        history_json = _seal(value.get("history", []))
        turn_records_json = _seal(value.get("turn_records", []))
        language = value.get("language", "en")
        region = value.get("region", "US")
        immediate_safety_risk = 1 if value.get("immediate_safety_risk") else 0
        cumulative_duration_s = float(value.get("cumulative_duration_s", 0.0))
        current_state = value.get("current_state", "q1_affect")
        state_retries = int(value.get("state_retries", 0))
        recording_consent = 1 if value.get("recording_consent", True) else 0
        ai_consent = 1 if value.get("ai_consent", True) else 0
        extra_json = _seal({k: v for k, v in value.items() if k not in _COLUMN_KEYS})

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

    # --- Evaluator summaries -------------------------------------------------------------

    def save_summary(self, session_id: str, summary: Dict[str, Any]) -> None:
        """Stores the session's summary, replacing any earlier one for the same session."""
        now = utc_now_iso()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO summaries (session_id, summary, finalized_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
                """,
                (session_id, _seal(summary), now, now),
            )
            conn.commit()

    def get_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM summaries WHERE session_id = ?", (session_id,)
            ).fetchone()
        return self._summary_row(row) if row else None

    def list_summaries(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM summaries ORDER BY finalized_at").fetchall()
        return [self._summary_row(r) for r in rows]

    @staticmethod
    def _summary_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            **_open(row["summary"], {}),
            "finalized_at": row["finalized_at"],
            "summary_updated_at": row["updated_at"],
        }

    # --- Clinician reviews ---------------------------------------------------------------

    def add_review(self, session_id: str, flag_id: str, record: Dict[str, Any]) -> None:
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO reviews (session_id, flag_id, record, created_at) VALUES (?, ?, ?, ?)",
                (session_id, flag_id, _seal(record), record.get("timestamp") or utc_now_iso()),
            )
            conn.commit()

    def list_reviews(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Reviews oldest first, for one session or all of them."""
        query = "SELECT record FROM reviews"
        params: tuple = ()
        if session_id is not None:
            query += " WHERE session_id = ?"
            params = (session_id,)
        with self._get_connection() as conn:
            rows = conn.execute(query + " ORDER BY id", params).fetchall()
        return [_open(r["record"], {}) for r in rows]

    # --- Retention and deletion ----------------------------------------------------------

    def delete_session_data(self, session_id: str) -> bool:
        """Removes the session's state, summary and reviews. Returns True if anything existed."""
        with self._get_connection() as conn:
            removed = 0
            for table in ("sessions", "summaries", "reviews"):
                removed += conn.execute(
                    f"DELETE FROM {table} WHERE session_id = ?", (session_id,)
                ).rowcount
            conn.commit()
        return removed > 0

    def session_ids_inactive_since(self, cutoff_iso: str) -> List[str]:
        """Sessions whose last activity (a turn, a finalize or a review) is older than the cutoff."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT session_id, MAX(ts) AS last_activity FROM (
                    SELECT session_id, updated_at AS ts FROM sessions
                    UNION ALL SELECT session_id, updated_at FROM summaries
                    UNION ALL SELECT session_id, created_at FROM reviews
                ) GROUP BY session_id HAVING last_activity < ?
                """,
                (cutoff_iso,),
            ).fetchall()
        return [r["session_id"] for r in rows]

    def all_session_ids(self) -> List[str]:
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions UNION SELECT session_id FROM summaries "
                "UNION SELECT session_id FROM reviews"
            ).fetchall()
        return [r["session_id"] for r in rows]
