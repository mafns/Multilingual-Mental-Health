"""Checks the app's pause detection against DAIC-WOZ transcript timing.

DAIC-WOZ transcribers start a new line at a pause, so the gap between two lines of the same
answer is a pause we know about. For each session this reports:
- recall: how many of those transcript gaps (>= 0.35 s) the detector finds
- in-line pauses: detected pauses (>= 0.35 s) inside a transcript line. Some are real pauses the
  transcriber did not split on, so this is an upper bound on false pauses, best used to compare
  versions of the detector rather than read on its own
- pause ratio, next to the transcript's own (a lower bound, since lines contain pauses too)
Transcript times are approximate, so a few gaps with speech-level sound in them are never found.

    python -m research.daic_woz.pause_benchmark --sessions 300
    python -m research.daic_woz.pause_benchmark --audio 300_AUDIO.wav --transcript 300_TRANSCRIPT.csv
"""
import argparse
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from app.prosody import HESITATION_S, SAMPLE_RATE, _speech_segments, noise_floor_db
from research.daic_woz.data import DATA_ROOT, build_turns, load_transcript, session_file

Span = Tuple[float, float]


def _overlap(a: Span, b: Span) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def score_session(audio_path: str, transcript_path: str, session: int = 0) -> Dict[str, float]:
    y, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    turns = build_turns(load_transcript(transcript_path), session)
    clips = [(t, y[int(t.start * SAMPLE_RATE):int(t.stop * SAMPLE_RATE)]) for t in turns]
    clips = [(t, c) for t, c in clips if c.size >= SAMPLE_RATE * 0.2]
    floor = noise_floor_db([c for _, c in clips])

    found = known = in_line = 0
    detected_s = known_s = span_s = answer_s = 0.0
    for turn, clip in clips:
        segs = _speech_segments(clip, floor)
        pauses: List[Span] = [(segs[i][1] / SAMPLE_RATE, segs[i + 1][0] / SAMPLE_RATE) for i in range(len(segs) - 1)]
        gaps: List[Span] = [(a.stop - turn.start, b.start - turn.start)
                            for a, b in zip(turn.lines, turn.lines[1:]) if b.start - a.stop >= HESITATION_S]
        known += len(gaps)
        known_s += sum(b - a for a, b in gaps)
        answer_s += turn.stop - turn.start
        if segs:
            span_s += (segs[-1][1] - segs[0][0]) / SAMPLE_RATE
        detected_s += sum(b - a for a, b in pauses)
        found += sum(1 for g in gaps if any(_overlap(g, p) >= 0.5 * min(g[1] - g[0], p[1] - p[0]) for p in pauses))
        in_line += sum(1 for p in pauses if p[1] - p[0] >= HESITATION_S
                       and not any(_overlap(g, p) > 0.2 * (p[1] - p[0]) for g in gaps))
    return {
        "answers": len(clips),
        "transcript_gaps": known,
        "gaps_found": found,
        "recall": round(found / known, 3) if known else 0.0,
        "in_line_pauses": in_line,
        "pause_ratio": round(detected_s / span_s, 3) if span_s else 0.0,
        "transcript_pause_ratio": round(known_s / answer_s, 3) if answer_s else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DATA_ROOT, help="DAIC-WOZ folder (default: %(default)s)")
    parser.add_argument("--sessions", nargs="*", type=int, default=[], help="Session ids under --root")
    parser.add_argument("--audio", help="One session's audio file, with --transcript")
    parser.add_argument("--transcript", help="One session's transcript file, with --audio")
    args = parser.parse_args()

    jobs = []
    if args.audio and args.transcript:
        jobs.append((0, args.audio, args.transcript))
    for s in args.sessions:
        audio, transcript = session_file(s, "AUDIO", args.root), session_file(s, "TRANSCRIPT", args.root)
        if audio and transcript:
            jobs.append((s, audio, transcript))
        else:
            print(f"{s}: audio or transcript not found under {args.root}")
    if not jobs:
        parser.error("give --sessions, or --audio with --transcript")

    totals = {"transcript_gaps": 0, "gaps_found": 0, "in_line_pauses": 0}
    for session, audio, transcript in jobs:
        r = score_session(audio, transcript, session)
        print(f"{session or audio}: found {r['gaps_found']}/{r['transcript_gaps']} transcript gaps, "
              f"{r['in_line_pauses']} in-line pauses, pause ratio {r['pause_ratio']} "
              f"(transcript {r['transcript_pause_ratio']}) over {r['answers']} answers")
        for k in totals:
            totals[k] += r[k]
    if len(jobs) > 1 and totals["transcript_gaps"]:
        print(f"all: recall {totals['gaps_found'] / totals['transcript_gaps']:.3f}, "
              f"{totals['in_line_pauses']} in-line pauses")


if __name__ == "__main__":
    main()
