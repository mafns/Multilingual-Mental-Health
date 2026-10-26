"""Runs today's app on every DAIC-WOZ session and caches what it produces.

For each session this writes data/daic-woz/derived/sessions/<id>.json with:
- the app's prosody telemetry over the participant's answers (app.prosody, unchanged)
- pause and timing measures taken from the transcript
- the app's evaluator flags for the participant's words (app.evaluator, unchanged)

Sessions already cached are skipped, so the run can be stopped and resumed. The evaluator is
the slow part (minutes per session on a laptop), so a voice-only pass can go first and a later
run fills in just the evaluator for those sessions.

    python -m research.daic_woz.extract                    # all sessions, LLM evaluator via Ollama
    python -m research.daic_woz.extract --evaluator none --workers 4   # voice only, 4 sessions at once
    python -m research.daic_woz.extract --evaluator rules  # keyword fallback only, no Ollama needed
    python -m research.daic_woz.extract --sessions 300 301
    python -m research.daic_woz.extract --split test       # only the 47 test sessions
"""
import argparse
import json
import logging
import os
import sys
import tempfile
import time
from typing import Optional
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from research.daic_woz.data import (
    DATA_ROOT, REPO_ROOT, build_turns, load_labels, load_transcript, session_file, transcript_pauses, word_count,
)

log = logging.getLogger("daic_woz.extract")


class _FallbackDetector(logging.Handler):
    """Notices when the evaluator gave up on the LLM and used its keyword rules."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.fell_back = False
        self.reason = ""

    def emit(self, record):
        if "rule-based" in record.getMessage():
            self.fell_back = True
        elif record.exc_info and record.exc_info[1] is not None:
            exc = record.exc_info[1]
            self.reason = type(exc).__name__
            if self.reason == "IncompleteOutputException":
                self.reason += " (the answer hit the model's length limit, num_predict)"
            elif "Timeout" in self.reason:
                self.reason += " (no answer within --llm-timeout)"


def run_prosody(audio_path: str, turns) -> dict:
    from app.prosody import analyze_session_prosody

    y, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    with tempfile.TemporaryDirectory() as tmp:
        paths, words = [], []
        for i, t in enumerate(turns):
            seg = y[int(t.start * sr):int(t.stop * sr)]
            if seg.size < sr * 0.2:
                continue
            path = os.path.join(tmp, f"turn_{i:03d}.wav")
            sf.write(path, seg, sr)
            paths.append(path)
            words.append(word_count(t.text))
        result = analyze_session_prosody(paths, words)
    result.pop("turns", None)
    return result


def _time_limited_client(seconds: float):
    """The app's evaluator client, but giving up after `seconds` with no retries, so one session
    where a small model never stops generating can't stall the run."""
    import instructor
    from openai import OpenAI

    client = instructor.from_openai(
        OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=seconds, max_retries=0),
        mode=instructor.Mode.JSON,
    )
    create = client.chat.completions.create
    # instructor re-asks on its own as well; one attempt keeps the limit a limit
    client.chat.completions.create = lambda *a, **kw: create(*a, **{"max_retries": 1, **kw})
    return client


def run_evaluator(session: int, turns, mode: str, keep_direct: bool, llm_timeout: float = 0) -> Optional[dict]:
    """The app's evaluator on one session. In llm mode, returns None when the LLM didn't answer
    (time limit or Ollama down) so the session is skipped and retried later, rather than silently
    scored by the keyword rules."""
    from app import evaluator

    kept = [t for t in turns if keep_direct or not t.direct_question]
    dialogue, records, offset = [], [], 0.0
    for t in kept:
        if t.question:
            dialogue.append({"role": "assistant", "content": t.question})
        dialogue.append({"role": "user", "content": t.text})
        records.append({"text": t.text, "words": [], "cumulative_offset_s": offset})
        offset += t.stop - t.start

    detector = _FallbackDetector()
    evaluator.log.addHandler(detector)
    original, original_client = evaluator._run_llm_evaluator, evaluator.client
    if mode == "rules":
        evaluator._run_llm_evaluator = lambda prompt: None
    elif llm_timeout > 0:
        evaluator.client = _time_limited_client(llm_timeout)
    started = time.time()
    try:
        summary = evaluator.evaluate_intake_session(f"daic-{session}", dialogue, records, "en", False)
    finally:
        evaluator._run_llm_evaluator, evaluator.client = original, original_client
        evaluator.log.removeHandler(detector)

    if mode == "llm" and detector.fell_back:
        log.warning("Session %d: LLM failed with %s", session, detector.reason or "an unknown error")
        return None
    return {
        "mode": "rules" if detector.fell_back else "llm",
        "seconds": round(time.time() - started, 1),
        "answers_used": len(kept),
        "answers_dropped_direct": len(turns) - len(kept),
        "summary_narrative": summary.summary_narrative,
        "flags": [
            {k: getattr(f, k) for k in ("symptom_severity", "safety_risk", "cluster", "four_p_factor", "verbatim_quote", "guideline_id")}
            for f in summary.ranked_flags
        ],
    }


def _init_worker():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    os.chdir(REPO_ROOT)


def process_session(job) -> str:
    """Caches one session. Returns "ok", "missing" (no audio or transcript) or "skipped"
    (the LLM didn't answer in time; voice results are saved and the evaluator is retried next run)."""
    n, total, session, args = job
    out_path = os.path.join(args.root, "derived", "sessions", f"{session}.json")
    cached = None
    if os.path.exists(out_path) and not args.force:
        with open(out_path) as fh:
            cached = json.load(fh)
        # A session cached by a voice-only run (--evaluator none) only needs the evaluator added
        if cached.get("evaluator") is not None or args.evaluator == "none":
            return "ok"
    transcript, audio = session_file(session, "TRANSCRIPT", args.root), session_file(session, "AUDIO", args.root)
    if not transcript or not audio:
        return "missing"
    started = time.time()
    turns = build_turns(load_transcript(transcript), session)
    record = cached or {
        "session": session,
        "transcript_features": transcript_pauses(turns),
        "prosody": run_prosody(audio, turns),
        "evaluator": None,
    }
    status = "ok"
    if args.evaluator != "none":
        record["evaluator"] = run_evaluator(session, turns, args.evaluator, args.keep_direct, args.llm_timeout)
        if record["evaluator"] is None:
            status = "skipped"
    with open(out_path, "w") as fh:
        json.dump(record, fh, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    if args.evaluator == "llm" and args.cooldown > 0:
        # Lets the GPU cool between sessions; long unbroken runs can overheat a laptop
        time.sleep(args.cooldown)
    if status == "skipped":
        log.warning("[%d/%d] session %d skipped: the LLM gave no usable answer (reason above)", n, total, session)
    else:
        log.info("[%d/%d] session %d done in %.0f s", n, total, session, time.time() - started)
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DATA_ROOT, help="DAIC-WOZ folder (default: %(default)s)")
    parser.add_argument("--sessions", nargs="*", type=int, help="Only these session ids")
    parser.add_argument("--split", nargs="*", choices=["train", "dev", "test"], help="Only sessions in these splits")
    parser.add_argument("--evaluator", choices=["llm", "rules", "none"], default="llm",
                        help="llm = the app's normal path (needs Ollama); rules = keyword fallback; none = skip")
    parser.add_argument("--keep-direct", action="store_true",
                        help="Keep answers to Ellie's direct depression questions (flatters the evaluator)")
    parser.add_argument("--force", action="store_true", help="Recompute sessions already cached")
    parser.add_argument("--llm-timeout", type=float, default=300,
                        help="Seconds before giving up on the LLM for one session and skipping it until the next "
                             "run (0 = the app's own limits, 10 minutes x 3 tries). Default: %(default)s")
    parser.add_argument("--cooldown", type=float, default=0,
                        help="Seconds to pause after each LLM session so the GPU can cool down")
    parser.add_argument("--workers", type=int, default=1,
                        help="Sessions processed at once; use your CPU core count for a voice-only (--evaluator none) run")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # The app resolves assets/ and storage/ relative to the repository root
    os.chdir(REPO_ROOT)

    labels = load_labels(args.root)
    sessions = args.sessions or sorted(s for s, l in labels.items() if not args.split or l.split in args.split)
    out_dir = os.path.join(args.root, "derived", "sessions")
    os.makedirs(out_dir, exist_ok=True)

    todo = [(n, len(sessions), s, args) for n, s in enumerate(sessions, 1)]
    if args.workers > 1:
        # Separate processes, so the CPU-heavy pitch tracking uses every core
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            results = list(pool.map(process_session, todo))
    else:
        results = [process_session(job) for job in todo]
    missing = [s for s, r in zip(sessions, results) if r == "missing"]
    skipped = [s for s, r in zip(sessions, results) if r == "skipped"]

    if missing:
        log.warning("No audio or transcript found for %d sessions: %s", len(missing), missing)
    if skipped:
        log.warning("Skipped %d sessions where the LLM gave no usable answer: %s. Running the same command again "
                    "retries only those; add --llm-timeout 900 if the reason was a timeout.", len(skipped), skipped)
    log.info("Done. Cached sessions are in %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
