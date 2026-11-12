import os
import logging
import subprocess
from typing import Dict, Any, List, Optional, Sequence
import numpy as np
import librosa

log = logging.getLogger("prosody")

SAMPLE_RATE = 16000
FRAME_LENGTH = 1024
HOP_LENGTH = 256
SILENCE_TOP_DB = 30
# On noisy mics the gaps between words sit well above "peak - 30 dB" (on DAIC-WOZ they are only
# ~10 dB below speech), so silence is also anything within this margin of the recording's noise
# floor, taken as a low percentile of frame energy. Clean recordings keep the peak-based rule.
NOISE_FLOOR_PERCENTILE = 5
NOISE_MARGIN_DB = 6.0
# Never treat anything this close to the peak as silence, even on very flat recordings
MIN_SPEECH_RANGE_DB = 12.0
# Energy is measured only in the band that carries speech, so mains hum, HVAC rumble and desk
# thumps below it (and hiss above it) neither hide pauses nor raise the noise floor
SPEECH_BAND_HZ = (150.0, 6000.0)
# Once speech has started it continues until energy drops this far below the start threshold,
# so a word that dips near the threshold is not chopped into fake micro-pauses
HYSTERESIS_DB = 3.0
# Bursts shorter than this (clicks, taps, mic bumps) are not speech and do not split a pause.
# The 64 ms analysis window smears a 20 ms tap over about 80 ms, hence 0.1 s rather than less
MIN_SPEECH_RUN_S = 0.1
# Gaps shorter than this are articulation (stops, breaths between syllables), not pauses
MIN_PAUSE_S = 0.25
# Gaps at least this long count as clinically significant hesitations
HESITATION_S = 0.35
# Pitch range 65 Hz (deep male) to 400 Hz (high female/child)
F0_MIN_HZ = 65.0
F0_MAX_HZ = 400.0
MIN_VOICED_FRAMES = 20

# Screening heuristics, not diagnostic cut-offs. Semitone SD is used for flat affect
# because it is comparable across speakers with different baseline pitch.
FLAT_AFFECT_MAX_ST = 1.5
SLOWING_MIN_PAUSE_RATIO = 0.35
SLOWING_MAX_WPM = 105.0


def load_pcm16k(audio_path: str) -> np.ndarray:
    """Decodes any recording (webm/opus, mp3, wav) to mono float32 PCM at 16 kHz."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    except (FileNotFoundError, subprocess.CalledProcessError):
        log.warning("ffmpeg decode failed for %s; falling back to librosa loader", audio_path)
        y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        return y.astype(np.float32)


def _frame_db(y: np.ndarray) -> np.ndarray:
    """Per-frame energy in the speech band, in dB."""
    power = np.abs(librosa.stft(y, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)) ** 2
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=FRAME_LENGTH)
    band = (freqs >= SPEECH_BAND_HZ[0]) & (freqs <= SPEECH_BAND_HZ[1])
    energy = power[band].sum(axis=0) / FRAME_LENGTH
    return 10.0 * np.log10(np.maximum(energy, 1e-10))


def noise_floor_db(recordings: Sequence[np.ndarray]) -> Optional[float]:
    """Background level shared by recordings from one microphone, in dB."""
    frames = [_frame_db(y) for y in recordings if len(y) >= FRAME_LENGTH]
    return float(np.percentile(np.concatenate(frames), NOISE_FLOOR_PERCENTILE)) if frames else None


def _speech_mask(db: np.ndarray, floor: float) -> np.ndarray:
    """Frames that are speech: above the start threshold, held until the lower stop threshold."""
    peak = float(db.max())
    start_db = min(max(peak - SILENCE_TOP_DB, floor + NOISE_MARGIN_DB), peak - MIN_SPEECH_RANGE_DB)
    # Never hold speech on frames that are only noise fluctuating around the floor
    stop_db = max(start_db - HYSTERESIS_DB, min(start_db, floor + HYSTERESIS_DB))
    mask = np.zeros(db.size, dtype=bool)
    speaking = False
    for i, level in enumerate(db):
        speaking = level >= (stop_db if speaking else start_db)
        mask[i] = speaking
    return mask


def _speech_segments(y: np.ndarray, floor_db: Optional[float] = None) -> List[tuple]:
    """Returns non-silent (start, end) sample intervals, with sub-pause gaps merged. floor_db lets a
    session share one noise floor, since a single short answer may contain almost no silence."""
    if len(y) < FRAME_LENGTH:
        return []
    db = _frame_db(y)
    floor = noise_floor_db([y]) if floor_db is None else floor_db
    edges = np.flatnonzero(np.diff(np.concatenate([[0], _speech_mask(db, floor).astype(int), [0]])))
    intervals = [(int(a) * HOP_LENGTH, min(len(y), int(b) * HOP_LENGTH)) for a, b in zip(edges[::2], edges[1::2])]
    intervals = [(a, b) for a, b in intervals if (b - a) / SAMPLE_RATE >= MIN_SPEECH_RUN_S]
    merged: List[list] = []
    for start, end in intervals:
        if merged and (start - merged[-1][1]) / SAMPLE_RATE < MIN_PAUSE_S:
            merged[-1][1] = end
        else:
            merged.append([int(start), int(end)])
    return [tuple(seg) for seg in merged]


def _voiced_f0(y: np.ndarray, segments: Sequence[tuple]) -> np.ndarray:
    """Pitch track over speech segments only; unvoiced frames are dropped."""
    voiced: List[np.ndarray] = []
    for start, end in segments:
        chunk = y[start:end]
        if len(chunk) < FRAME_LENGTH * 2:
            continue
        f0, voiced_flag, _ = librosa.pyin(
            chunk, fmin=F0_MIN_HZ, fmax=F0_MAX_HZ, sr=SAMPLE_RATE,
            frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH,
        )
        values = f0[voiced_flag & ~np.isnan(f0)]
        if values.size:
            voiced.append(values)
    return np.concatenate(voiced) if voiced else np.array([], dtype=np.float64)


def _measure(y: np.ndarray, word_count: Optional[int], floor_db: Optional[float] = None) -> Dict[str, Any]:
    """Raw measurements for one recording; aggregation and flags happen later."""
    duration = float(len(y)) / SAMPLE_RATE
    segments = _speech_segments(y, floor_db) if duration > 0 else []
    if not segments:
        return {"duration_s": duration, "span_s": 0.0, "speech_s": 0.0, "gaps": [], "words": word_count, "f0": np.array([])}

    # Leading/trailing silence is mic dead air before and after the answer, not hesitation
    span_s = float(segments[-1][1] - segments[0][0]) / SAMPLE_RATE
    speech_s = float(sum(end - start for start, end in segments)) / SAMPLE_RATE
    gaps = [float(segments[i + 1][0] - segments[i][1]) / SAMPLE_RATE for i in range(len(segments) - 1)]
    return {
        "duration_s": duration,
        "span_s": span_s,
        "speech_s": speech_s,
        "gaps": gaps,
        "words": word_count,
        "f0": _voiced_f0(y, segments),
    }


def _summarize(measures: List[Dict[str, Any]]) -> Dict[str, Any]:
    duration = sum(m["duration_s"] for m in measures)
    span = sum(m["span_s"] for m in measures)
    speech = sum(m["speech_s"] for m in measures)
    gaps = [g for m in measures for g in m["gaps"]]
    pause = sum(gaps)
    f0 = np.concatenate([m["f0"] for m in measures]) if measures else np.array([])

    # Speech rate is only meaningful over recordings whose word count is known
    counted = [m for m in measures if m["words"] is not None]
    words = sum(m["words"] for m in counted)
    counted_span = sum(m["span_s"] for m in counted)
    counted_speech = sum(m["speech_s"] for m in counted)
    wpm = words / (counted_span / 60.0) if counted and counted_span > 0 else 0.0
    articulation = words / (counted_speech / 60.0) if counted and counted_speech > 0 else 0.0

    pitch_ok = f0.size >= MIN_VOICED_FRAMES
    f0_mean = float(np.mean(f0)) if pitch_ok else 0.0
    f0_std = float(np.std(f0)) if pitch_ok else 0.0
    f0_std_st = float(np.std(12.0 * np.log2(f0 / np.median(f0)))) if pitch_ok else 0.0

    return {
        "duration_s": round(duration, 2),
        "speech_duration_s": round(speech, 2),
        "pause_duration_s": round(pause, 2),
        "pause_ratio": round(pause / span, 3) if span > 0 else 0.0,
        "pause_to_speech_ratio": round(pause / speech, 3) if speech > 0 else 0.0,
        "pause_count": sum(1 for g in gaps if g >= HESITATION_S),
        "mean_pause_s": round(pause / len(gaps), 2) if gaps else 0.0,
        "longest_pause_s": round(max(gaps), 2) if gaps else 0.0,
        "word_count": words,
        "words_per_minute": round(wpm, 1),
        "articulation_wpm": round(articulation, 1),
        "f0_mean_hz": round(f0_mean, 1),
        "f0_std_hz": round(f0_std, 1),
        "f0_std_semitones": round(f0_std_st, 2),
        "pitch_cov_percent": round(f0_std / f0_mean * 100, 1) if f0_mean > 0 else 0.0,
        "voiced_frames": int(f0.size),
        "_pitch_ok": pitch_ok,
    }


def _clinical_flags(summary: Dict[str, Any]) -> Dict[str, Any]:
    pitch_ok = summary.pop("_pitch_ok")
    flat_affect = bool(pitch_ok and summary["f0_std_semitones"] < FLAT_AFFECT_MAX_ST)
    slowing = bool(
        summary["word_count"] > 0
        and summary["pause_ratio"] > SLOWING_MIN_PAUSE_RATIO
        and summary["words_per_minute"] < SLOWING_MAX_WPM
    )

    insights: List[str] = []
    if summary["speech_duration_s"] < 1.0:
        insights.append("Insufficient patient speech to compute prosody telemetry.")
    else:
        if not pitch_ok:
            insights.append("Too little voiced speech for a reliable pitch estimate.")
        elif flat_affect:
            insights.append(
                f"Narrow pitch modulation ({summary['f0_std_semitones']} semitone SD), consistent with flat or restricted affect."
            )
        if slowing:
            insights.append(
                f"Pauses fill {round(summary['pause_ratio'] * 100, 1)}% of speaking time at {summary['words_per_minute']} WPM, "
                "indicating potential psychomotor slowing."
            )
        if not insights:
            insights.append("Acoustic prosody and speech modulation fall within typical conversational parameters.")

    summary["flat_affect_detected"] = flat_affect
    summary["psychomotor_retardation_risk"] = slowing
    summary["clinical_insights"] = insights
    return summary


def analyze_audio_prosody(audio_path: str, transcript_words: Optional[int] = None) -> Dict[str, Any]:
    """
    Extracts acoustic biomarkers from one recording of patient speech:
    - Pitch variability (F0 mean, SD in Hz and semitones, coefficient of variation)
    - Speech rate & articulation rate
    - Pause count, pause duration, pause ratio and pause-to-speech ratio
    - Screening heuristics (flat affect, psychomotor slowing)
    """
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return _fallback_telemetry()
    try:
        y = load_pcm16k(audio_path)
        return _clinical_flags(_summarize([_measure(y, transcript_words)]))
    except Exception:
        log.exception("Error extracting acoustic prosody from %s", audio_path)
        return _fallback_telemetry()


def analyze_session_prosody(turn_paths: Sequence[str], turn_word_counts: Sequence[Optional[int]]) -> Dict[str, Any]:
    """
    Session-level prosody from each patient turn recording analysed separately, so the
    gaps between turns (interviewer speaking, mic restarts) never count as patient pauses.
    Returns the pooled session telemetry plus a per-turn breakdown under "turns".
    """
    audio: List[tuple] = []
    for idx, path in enumerate(turn_paths):
        try:
            audio.append((idx, load_pcm16k(path)))
        except Exception:
            log.exception("Error decoding %s", path)
    floor = noise_floor_db([y for _, y in audio])

    measures: List[Dict[str, Any]] = []
    turns: List[Dict[str, Any]] = []
    offset = 0.0
    for idx, y in audio:
        words = turn_word_counts[idx] if idx < len(turn_word_counts) else None
        try:
            m = _measure(y, words, floor)
        except Exception:
            log.exception("Error extracting acoustic prosody from %s", turn_paths[idx])
            continue
        measures.append(m)
        turn = _clinical_flags(_summarize([m]))
        turn["turn_idx"] = idx
        turn["offset_s"] = round(offset, 2)
        turns.append(turn)
        offset += m["duration_s"]

    if not measures:
        return _fallback_telemetry()
    session = _clinical_flags(_summarize(measures))
    session["turns"] = turns
    return session


def _fallback_telemetry(duration: float = 0.0) -> Dict[str, Any]:
    return {
        "duration_s": round(duration, 2),
        "speech_duration_s": 0.0,
        "pause_duration_s": 0.0,
        "pause_ratio": 0.0,
        "pause_to_speech_ratio": 0.0,
        "pause_count": 0,
        "mean_pause_s": 0.0,
        "longest_pause_s": 0.0,
        "word_count": 0,
        "words_per_minute": 0.0,
        "articulation_wpm": 0.0,
        "f0_mean_hz": 0.0,
        "f0_std_hz": 0.0,
        "f0_std_semitones": 0.0,
        "pitch_cov_percent": 0.0,
        "voiced_frames": 0,
        "flat_affect_detected": False,
        "psychomotor_retardation_risk": False,
        "clinical_insights": ["Insufficient acoustic samples to compute prosody telemetry."],
        "turns": [],
    }
