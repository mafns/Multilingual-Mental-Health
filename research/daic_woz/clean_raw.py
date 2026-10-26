"""Deletes the DAIC-WOZ files this project doesn't use from every session folder.

Only the face-tracking files (<id>_CLNF_*) are removed, which is about 80 GB of the package.
Audio, transcripts, COVAREP and formant files are kept. Nothing else is touched.

By default it only lists what it would delete. Add --delete to actually delete.

    python research/daic_woz/clean_raw.py                  # dry run on data/daic-woz/raw
    python research/daic_woz/clean_raw.py --delete
    python research/daic_woz/clean_raw.py D:/daic-woz/raw --delete

Standalone on purpose: it needs nothing beyond Python itself.
"""
import argparse
import os
import re
import sys

DEFAULT_RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "daic-woz", "raw")

# Session folders look like 300_P; face files like 300_CLNF_hog.bin or 300_CLNF_AUs.csv
SESSION_DIR = re.compile(r"^\d{3}_P$")
UNUSED_FILE = re.compile(r"^\d{3}_CLNF_.+")
KEPT_KINDS = ("AUDIO.wav", "TRANSCRIPT.csv", "COVAREP.csv", "FORMANT.csv")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", nargs="?", default=DEFAULT_RAW, help="Folder holding the 300_P, 301_P, ... folders")
    parser.add_argument("--delete", action="store_true", help="Actually delete (default is a dry run)")
    args = parser.parse_args(argv)

    if not os.path.isdir(args.raw):
        print(f"Folder not found: {args.raw}")
        return 1

    sessions = 0
    doomed, freed = [], 0
    incomplete = []
    for root, dirs, files in os.walk(args.raw):
        # Only inside session folders, including an extra nested level some unzippers add
        parts = os.path.relpath(root, args.raw).split(os.sep)
        if not parts or not SESSION_DIR.match(parts[0]):
            continue
        if len(parts) == 1:
            sessions += 1
            session_id = parts[0][:3]
            present = {f for _, _, fs in os.walk(root) for f in fs}
            missing = [k for k in KEPT_KINDS[:2] if f"{session_id}_{k}" not in present]
            if missing:
                incomplete.append(f"{parts[0]} (no {', '.join(missing)})")
        for name in files:
            if UNUSED_FILE.match(name):
                path = os.path.join(root, name)
                doomed.append(path)
                freed += os.path.getsize(path)

    verb = "Deleting" if args.delete else "Would delete"
    print(f"{sessions} session folders found in {args.raw}")
    print(f"{verb} {len(doomed)} face files, {human(freed)}")
    for path in doomed:
        if args.delete:
            os.remove(path)
        else:
            print("  " + os.path.relpath(path, args.raw))
    if incomplete:
        print(f"Warning: {len(incomplete)} sessions are missing files the evaluation needs: " + "; ".join(incomplete))
    if not args.delete and doomed:
        print("Dry run only. Re-run with --delete to delete these files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
