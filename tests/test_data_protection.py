"""Encryption at rest, one summary per session, clinician reviews, retention and deletion."""
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.fernet import Fernet

from app import data_crypto
from app.retention import delete_session, import_legacy_logs, purge_expired
from app.session_store import SQLiteSessionStore

SECRET = "I have not slept properly since the accident"


@pytest.fixture
def store(tmp_path):
    return SQLiteSessionStore(str(tmp_path / "sessions.db"))


def _raw_db_text(path):
    with sqlite3.connect(path) as conn:
        rows = []
        for table in ("sessions", "summaries", "reviews"):
            rows += [repr(tuple(r)) for r in conn.execute(f"SELECT * FROM {table}")]
    return "\n".join(rows)


def test_transcripts_summaries_and_reviews_are_encrypted_on_disk(store, tmp_path):
    store["SES-ENC0000001"] = {
        "language": "en",
        "history": [{"role": "user", "content": SECRET}],
        "turn_records": [{"text": SECRET}],
        "safety_events": [{"quote": SECRET}],
    }
    store.save_summary("SES-ENC0000001", {"session_id": "SES-ENC0000001", "transcript": SECRET})
    store.add_review("SES-ENC0000001", "F1", {"session_id": "SES-ENC0000001", "clinician_notes": SECRET})

    assert SECRET not in _raw_db_text(store.db_path)
    assert store["SES-ENC0000001"]["history"][0]["content"] == SECRET
    assert store["SES-ENC0000001"]["safety_events"][0]["quote"] == SECRET
    assert store.get_summary("SES-ENC0000001")["transcript"] == SECRET
    assert store.list_reviews("SES-ENC0000001")[0]["clinician_notes"] == SECRET


def test_rows_written_before_encryption_are_still_read(store):
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, language, history, turn_records, extra, created_at, updated_at) "
            "VALUES (?, 'en', ?, '[]', '{\"cumulative_frames\": 10}', '2026-01-01', '2026-01-01')",
            ("SES-LEGACY00001", json.dumps([{"role": "user", "content": "old"}])),
        )
    state = store["SES-LEGACY00001"]
    assert state["history"][0]["content"] == "old"
    assert state["cumulative_frames"] == 10

    store["SES-LEGACY00001"] = state
    assert '"old"' not in _raw_db_text(store.db_path)


def test_rotated_keys_still_decrypt_old_data(store, monkeypatch):
    store.save_summary("SES-ROTATE00001", {"session_id": "SES-ROTATE00001", "transcript": SECRET})
    old_key = os.environ["DATA_ENCRYPTION_KEY"]
    new_key = Fernet.generate_key().decode()
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", f"{new_key},{old_key}")
    data_crypto.reset_keys()
    try:
        assert store.get_summary("SES-ROTATE00001")["transcript"] == SECRET
        monkeypatch.setenv("DATA_ENCRYPTION_KEY", new_key)
        data_crypto.reset_keys()
        with pytest.raises(data_crypto.InvalidToken):
            store.get_summary("SES-ROTATE00001")
    finally:
        monkeypatch.setenv("DATA_ENCRYPTION_KEY", old_key)
        data_crypto.reset_keys()


def test_finalizing_twice_keeps_one_summary(store):
    store.save_summary("SES-TWICE000001", {"session_id": "SES-TWICE000001", "summary_narrative": "first"})
    first = store.get_summary("SES-TWICE000001")
    store.save_summary("SES-TWICE000001", {"session_id": "SES-TWICE000001", "summary_narrative": "second"})
    summaries = store.list_summaries()
    assert len(summaries) == 1
    assert summaries[0]["summary_narrative"] == "second"
    assert summaries[0]["finalized_at"] == first["finalized_at"]


def _age_session(store, sid, days):
    old = (datetime.now(timezone.utc) - timedelta(days=days)).replace(tzinfo=None).isoformat()
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (old, sid))
        conn.execute("UPDATE summaries SET updated_at = ? WHERE session_id = ?", (old, sid))
        conn.execute("UPDATE reviews SET created_at = ? WHERE session_id = ?", (old, sid))


def test_purge_removes_sessions_past_retention_and_their_audio(store, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_RETENTION_DAYS", "30")
    audio = tmp_path / "audio"
    for sid in ("SES-OLD0000001", "SES-NEW0000001"):
        store[sid] = {"language": "en", "history": [], "turn_records": []}
        store.save_summary(sid, {"session_id": sid})
        store.add_review(sid, "F1", {"session_id": sid})
        (audio / sid).mkdir(parents=True)
        (audio / sid / "master.wav.enc").write_bytes(b"x")
    _age_session(store, "SES-OLD0000001", 31)

    # A recording folder left behind by a first turn that never completed.
    orphan = audio / "SES-ORPHAN00001"
    orphan.mkdir()
    (orphan / "turn_000.wav.enc").write_bytes(b"x")
    old = time.time() - 40 * 86400
    os.utime(orphan / "turn_000.wav.enc", (old, old))
    os.utime(orphan, (old, old))

    removed = purge_expired(store, str(audio))
    assert set(removed) == {"SES-OLD0000001", "SES-ORPHAN00001"}
    assert "SES-OLD0000001" not in store
    assert store.get_summary("SES-OLD0000001") is None
    assert store.list_reviews("SES-OLD0000001") == []
    assert not (audio / "SES-OLD0000001").exists()
    assert not orphan.exists()
    assert "SES-NEW0000001" in store and (audio / "SES-NEW0000001").exists()


def test_a_recent_review_keeps_an_old_session(store, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_RETENTION_DAYS", "30")
    store["SES-REVIEWED001"] = {"language": "en", "history": [], "turn_records": []}
    store.save_summary("SES-REVIEWED001", {"session_id": "SES-REVIEWED001"})
    _age_session(store, "SES-REVIEWED001", 60)
    store.add_review("SES-REVIEWED001", "F1", {"session_id": "SES-REVIEWED001"})
    assert purge_expired(store, str(tmp_path / "audio")) == []


def test_retention_zero_keeps_everything(store, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_RETENTION_DAYS", "0")
    store["SES-KEEP0000001"] = {"language": "en", "history": [], "turn_records": []}
    _age_session(store, "SES-KEEP0000001", 5000)
    assert purge_expired(store, str(tmp_path)) == []
    assert "SES-KEEP0000001" in store


def test_delete_session_removes_everything(store, tmp_path):
    audio = tmp_path / "audio"
    (audio / "SES-GONE0000001").mkdir(parents=True)
    store["SES-GONE0000001"] = {"language": "en", "history": [], "turn_records": []}
    store.save_summary("SES-GONE0000001", {"session_id": "SES-GONE0000001"})
    assert delete_session(store, str(audio), "SES-GONE0000001") is True
    assert store.all_session_ids() == []
    assert not (audio / "SES-GONE0000001").exists()
    assert delete_session(store, str(audio), "SES-GONE0000001") is False


def test_legacy_logs_are_imported_once_without_duplicates(store, tmp_path):
    sessions_log = tmp_path / "sessions_store.jsonl"
    feedback_log = tmp_path / "training_data_log.jsonl"
    sessions_log.write_text(
        json.dumps({"session_id": "SES-OLDLOG00001", "summary_narrative": "first"}) + "\n"
        + json.dumps({"session_id": "SES-OLDLOG00001", "summary_narrative": "again"}) + "\n"
        + json.dumps({"session_id": "SES-OLDLOG00002", "summary_narrative": "other"}) + "\n",
        encoding="utf-8",
    )
    feedback_log.write_text(
        json.dumps({"session_id": "SES-OLDLOG00001", "flag_id": "F1", "clinician_notes": SECRET}) + "\n",
        encoding="utf-8",
    )

    assert import_legacy_logs(store, str(sessions_log), str(feedback_log)) == (2, 1)
    assert [s["summary_narrative"] for s in store.list_summaries()] == ["again", "other"]
    assert store.list_reviews("SES-OLDLOG00001")[0]["clinician_notes"] == SECRET
    assert not sessions_log.exists() and not feedback_log.exists()
    assert len(list(tmp_path.glob("sessions_store.jsonl.imported-*"))) == 1

    # Running again finds nothing new to import.
    assert import_legacy_logs(store, str(sessions_log), str(feedback_log)) == (0, 0)
    assert len(store.list_summaries()) == 2
