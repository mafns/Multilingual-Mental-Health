"""Data retention, deletion and migration of the old plaintext logs.

DATA_RETENTION_DAYS (default 90) is how long a session is kept after its last activity:
the last patient turn, finalize, or clinician review. Expired sessions lose their state,
summary, reviews and recordings. Set it to 0 to keep data indefinitely, for example when an
external records system owns retention. The backend purges at startup and every few hours.

Command line, run from the repository root:
    python -m app.retention purge                         # delete expired sessions now
    python -m app.retention delete SES-XXXXXXXXXXXX       # delete one session everywhere
    python -m app.retention import-legacy [--delete-plaintext]
        # move sessions_store.jsonl and training_data_log.jsonl into the encrypted database
"""
import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from app.session_store import SQLiteSessionStore

log = logging.getLogger("intake.retention")

RETENTION_ENV = "DATA_RETENTION_DAYS"
DEFAULT_RETENTION_DAYS = 90
PURGE_INTERVAL_S = 6 * 60 * 60

DEFAULT_STORAGE_DIR = os.path.join("storage", "sessions")
LEGACY_SESSIONS_LOG = "sessions_store.jsonl"
LEGACY_FEEDBACK_LOG = "training_data_log.jsonl"


def retention_days() -> int:
    raw = os.environ.get(RETENTION_ENV, "").strip()
    if not raw:
        return DEFAULT_RETENTION_DAYS
    try:
        days = int(raw)
    except ValueError:
        log.error("%s=%r is not a whole number of days; using %d.", RETENTION_ENV, raw, DEFAULT_RETENTION_DAYS)
        return DEFAULT_RETENTION_DAYS
    return max(days, 0)


def _session_dir(storage_dir: str, session_id: str) -> str:
    # Session ids are validated on the way in; basename() is a second guard against traversal.
    return os.path.join(storage_dir, os.path.basename(session_id))


def delete_session(store: SQLiteSessionStore, storage_dir: str, session_id: str) -> bool:
    """Deletes a session's state, summary, reviews and audio. Returns True if anything existed."""
    found = store.delete_session_data(session_id)
    folder = _session_dir(storage_dir, session_id)
    if os.path.isdir(folder):
        shutil.rmtree(folder)
        found = True
    if found:
        log.info("Deleted all stored data for session %s", session_id)
    return found


def purge_expired(
    store: SQLiteSessionStore, storage_dir: str, now: Optional[datetime] = None
) -> List[str]:
    """Deletes every session inactive for longer than the retention period."""
    days = retention_days()
    if days == 0:
        return []
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    cutoff_iso = cutoff.replace(tzinfo=None).isoformat()

    expired = store.session_ids_inactive_since(cutoff_iso)
    for sid in expired:
        delete_session(store, storage_dir, sid)

    # Recording folders with no database row (a first turn that never completed, or data from
    # before the database existed) are removed once their files are older than the cutoff.
    known = set(store.all_session_ids())
    if os.path.isdir(storage_dir):
        for name in os.listdir(storage_dir):
            folder = os.path.join(storage_dir, name)
            if name in known or not os.path.isdir(folder):
                continue
            mtimes = [os.path.getmtime(folder)] + [
                os.path.getmtime(os.path.join(folder, f)) for f in os.listdir(folder)
            ]
            if max(mtimes) < cutoff.timestamp():
                shutil.rmtree(folder)
                expired.append(name)

    if expired:
        log.info("Retention purge removed %d session(s) older than %d days", len(expired), days)
    return expired


def import_legacy_logs(
    store: SQLiteSessionStore,
    sessions_log: str = LEGACY_SESSIONS_LOG,
    feedback_log: str = LEGACY_FEEDBACK_LOG,
    delete_plaintext: bool = False,
) -> Tuple[int, int]:
    """Copies summaries and reviews from the old plaintext JSONL files into the encrypted store.

    Duplicate summaries from repeated finalizes collapse to the last one written. Each file is
    then renamed to <name>.imported-<unix time> (or deleted with delete_plaintext) so it is not read twice.
    """
    summaries: Dict[str, dict] = {}
    if os.path.exists(sessions_log):
        with open(sessions_log, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    summaries[record["session_id"]] = record
        for sid, record in summaries.items():
            if store.get_summary(sid) is None:
                store.save_summary(sid, record)
        _retire(sessions_log, delete_plaintext)

    reviews = 0
    if os.path.exists(feedback_log):
        with open(feedback_log, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    store.add_review(record.get("session_id", ""), record.get("flag_id", ""), record)
                    reviews += 1
        _retire(feedback_log, delete_plaintext)

    if summaries or reviews:
        log.warning(
            "Imported %d session summaries and %d clinician reviews from plaintext logs into the "
            "encrypted database.%s", len(summaries), reviews,
            "" if delete_plaintext else " The originals were renamed to *.imported and are still "
            "plaintext; delete them once you have checked the import.",
        )
    return len(summaries), reviews


def _retire(path: str, delete: bool) -> None:
    if delete:
        os.remove(path)
    else:
        os.replace(path, f"{path}.imported-{int(time.time())}")


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m app.retention", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("purge", help="delete sessions past the retention period")
    delete = sub.add_parser("delete", help="delete one session and its recordings")
    delete.add_argument("session_id")
    legacy = sub.add_parser("import-legacy", help="move the old JSONL logs into the encrypted database")
    legacy.add_argument("--delete-plaintext", action="store_true",
                        help="delete the JSONL files after import instead of renaming them")
    args = parser.parse_args(argv)

    store = SQLiteSessionStore()
    if args.command == "purge":
        removed = purge_expired(store, DEFAULT_STORAGE_DIR)
        print(f"Removed {len(removed)} expired session(s).")
    elif args.command == "delete":
        if not delete_session(store, DEFAULT_STORAGE_DIR, args.session_id):
            print(f"No stored data for {args.session_id}.")
            return 1
        print(f"Deleted {args.session_id}.")
    elif args.command == "import-legacy":
        n_summaries, n_reviews = import_legacy_logs(store, delete_plaintext=args.delete_plaintext)
        print(f"Imported {n_summaries} summaries and {n_reviews} reviews.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
