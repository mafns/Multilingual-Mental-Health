"""Reading the DAIC-WOZ package: labels, transcripts and participant answers.

The data lives outside version control, in data/daic-woz/ by default (see README.md).
"""
import csv
import glob
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.environ.get("DAIC_WOZ_ROOT", os.path.join(REPO_ROOT, "data", "daic-woz"))

# PHQ-8 >= 10 is the dataset's own definition of depressed. The label is recomputed from the
# score because the shipped binary column is wrong for at least one session (409: score 10, label 0).
PHQ8_CUTOFF = 10

# Sessions whose transcripts have no interviewer lines (per the AVEC2017 documentation)
NO_INTERVIEWER_SESSIONS = {451, 458, 480}
# Without interviewer lines, a gap this long between participant lines starts a new answer
NO_INTERVIEWER_TURN_GAP_S = 3.0

# Ellie asks about depression outright; the app's own interview does not. Answers to these
# questions are dropped by default so the replay doesn't flatter the evaluator.
DIRECT_QUESTION_PATTERNS = [
    r"diagnosed with depression",
    r"diagnosed with p_?t_?s_?d",
    r"\bfeel(ing)? (down|depressed)\b",
    r"\bbeen depressed\b",
    r"\btherapy\b",
    r"\btherapist\b",
    r"\bsought help\b",
]
_DIRECT_RE = re.compile("|".join(DIRECT_QUESTION_PATTERNS))

FILLERS = {"um", "uh", "mm", "mhm", "hmm", "uhm"}


@dataclass
class Label:
    session: int
    split: str  # train | dev | test
    phq8_score: int
    depressed: bool
    gender: int
    items: Dict[str, Optional[int]] = field(default_factory=dict)


@dataclass
class Line:
    start: float
    stop: float
    speaker: str  # Ellie | Participant
    text: str


@dataclass
class Turn:
    """One participant answer: consecutive participant lines until the interviewer speaks."""
    start: float
    stop: float
    text: str
    lines: List[Line]
    question: str = ""
    latency_s: Optional[float] = None  # silence between the question ending and the answer starting
    direct_question: bool = False


def _int(value: str) -> Optional[int]:
    value = (value or "").strip()
    return int(value) if value else None


def _get(row: Dict[str, str], *names: str) -> str:
    lowered = {k.strip().lower(): v for k, v in row.items()}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    raise KeyError(names[0])


def load_labels(root: str = DATA_ROOT) -> Dict[int, Label]:
    """Labels for all three splits. Test scores come from full_test_split.csv."""
    files = {
        "train": "train_split_Depression_AVEC2017.csv",
        "dev": "dev_split_Depression_AVEC2017.csv",
        "test": "full_test_split.csv",
    }
    labels: Dict[int, Label] = {}
    for split, name in files.items():
        with open(os.path.join(root, "labels", name), newline="") as fh:
            for row in csv.DictReader(fh):
                session = int(_get(row, "Participant_ID"))
                score = int(_get(row, "PHQ8_Score", "PHQ_Score"))
                items = {k: _int(v) for k, v in row.items() if k.startswith("PHQ8_") and k not in ("PHQ8_Binary", "PHQ8_Score")}
                labels[session] = Label(session, split, score, score >= PHQ8_CUTOFF, int(_get(row, "Gender")), items)
    return labels


def session_file(session: int, kind: str, root: str = DATA_ROOT) -> Optional[str]:
    """Finds e.g. raw/300_P/300_AUDIO.wav, tolerating the extra folder level some unzippers add."""
    ext = "wav" if kind == "AUDIO" else "csv"
    for pattern in (f"raw/{session}_P/{session}_{kind}.{ext}", f"raw/{session}_P/*/{session}_{kind}.{ext}"):
        hits = glob.glob(os.path.join(root, pattern))
        if hits:
            return hits[0]
    return None


def clean_text(text: str) -> str:
    """Strips transcription conventions so the evaluator sees plain speech."""
    text = text.strip()
    # Automatic interviewer lines look like "yeah3 (yeah)": keep what's in the brackets
    m = re.fullmatch(r"\S+\s*\((.*)\)", text)
    if m:
        text = m.group(1)
    text = re.sub(r"<[^>]*>", "", text)           # cut-off fragments: people <peop>
    text = re.sub(r"\[[^\]]*\]", "", text)        # [laughter], [sigh]
    text = re.sub(r"\bscrubbed_entry\b", "", text)
    text = re.sub(r"\bxxx\b", "", text)           # unintelligible
    text = re.sub(r"\b(\w)_(?=\w)", r"\1", text)  # l_a -> la, p_t_s_d -> ptsd
    text = text.replace("_", "")
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    return sum(1 for w in clean_text(text).split() if w not in FILLERS)


def load_transcript(path: str) -> List[Line]:
    lines: List[Line] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            try:
                lines.append(Line(float(row["start_time"]), float(row["stop_time"]), row["speaker"].strip(), row["value"] or ""))
            except (KeyError, TypeError, ValueError):
                continue
    return sorted(lines, key=lambda l: l.start)


def build_turns(lines: List[Line], session: Optional[int] = None) -> List[Turn]:
    """Groups participant lines into answers. Lines that overlap interviewer speech are left out,
    because the interviewer's voice bleeds into the participant microphone there."""
    ellie = [l for l in lines if l.speaker != "Participant"]
    split_on_gap = session in NO_INTERVIEWER_SESSIONS or not ellie
    turns: List[Turn] = []
    current: List[Line] = []
    last_question: Optional[Line] = None

    def close():
        if not current:
            return
        q = last_question
        turns.append(Turn(
            start=current[0].start,
            stop=current[-1].stop,
            text=" ".join(clean_text(l.text) for l in current).strip(),
            lines=list(current),
            question=clean_text(q.text) if q else "",
            latency_s=round(max(0.0, current[0].start - q.stop), 3) if q else None,
            direct_question=bool(q and _DIRECT_RE.search(clean_text(q.text).lower())),
        ))
        current.clear()

    for line in lines:
        if line.speaker != "Participant":
            close()
            last_question = line
            continue
        if any(e.start < line.stop and e.stop > line.start for e in ellie):
            continue
        if split_on_gap and current and line.start - current[-1].stop > NO_INTERVIEWER_TURN_GAP_S:
            close()
        current.append(line)
    close()
    return [t for t in turns if t.text]


def transcript_pauses(turns: List[Turn], min_pause_s: float = 0.25) -> Dict[str, float]:
    """Pause measures from transcript timing, which stay reliable where audio silence detection
    fails (DAIC gaps are only ~10 dB quieter than speech)."""
    gaps = [b.start - a.stop for t in turns for a, b in zip(t.lines, t.lines[1:]) if b.start - a.stop >= min_pause_s]
    span = sum(t.stop - t.start for t in turns)
    latencies = [t.latency_s for t in turns if t.latency_s is not None]
    words = sum(word_count(t.text) for t in turns)
    return {
        "tx_answer_count": len(turns),
        "tx_answer_seconds": round(span, 2),
        "tx_words": words,
        "tx_words_per_answer": round(words / len(turns), 2) if turns else 0.0,
        "tx_wpm": round(words / span * 60, 1) if span > 0 else 0.0,
        "tx_pause_count": len(gaps),
        "tx_pause_ratio": round(sum(gaps) / span, 4) if span > 0 else 0.0,
        "tx_mean_pause_s": round(sum(gaps) / len(gaps), 3) if gaps else 0.0,
        "tx_mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "tx_filler_rate": round(
            sum(1 for t in turns for w in clean_text(t.text).split() if w in FILLERS) / max(1, words), 4),
    }
