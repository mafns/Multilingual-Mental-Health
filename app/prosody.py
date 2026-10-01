import os
import logging
from typing import Dict, Any, List
import numpy as np
import soundfile as sf
import librosa

log = logging.getLogger("prosody")

def analyze_audio_prosody(
    audio_path: str,
    transcript_words: int = 0
) -> Dict[str, Any]:
    """
    Extracts acoustic biomarkers from patient speech:
    - Pitch variability (F0 mean, std, coefficient of variation)
    - Speech rate & articulation rate
    - Pause count, pause duration, and pause-to-speech ratio
    - Diagnostic risk heuristics (flat affect, psychomotor retardation)
    """
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return _fallback_telemetry()

    try:
        # Load audio at 16kHz mono
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        total_duration = float(len(y) / sr)

        if total_duration < 1.0:
            return _fallback_telemetry(duration=total_duration)

        # 1. Voice Activity & Pause Detection (top_db=25 threshold)
        non_silent_intervals = librosa.effects.split(y, top_db=25, frame_length=2048, hop_length=512)
        
        speech_samples = sum(end - start for start, end in non_silent_intervals)
        speech_duration = float(speech_samples / sr)
        pause_duration = max(0.0, total_duration - speech_duration)
        pause_ratio = float(pause_duration / total_duration) if total_duration > 0 else 0.0

        # Count pauses that exceed 350ms (clinically significant hesitation)
        pause_count = 0
        if len(non_silent_intervals) > 1:
            for i in range(len(non_silent_intervals) - 1):
                gap_samples = non_silent_intervals[i+1][0] - non_silent_intervals[i][1]
                gap_sec = gap_samples / sr
                if gap_sec >= 0.35:
                    pause_count += 1

        # 2. Speech Rate Metrics
        wpm = round((transcript_words / (total_duration / 60.0)), 1) if total_duration > 0 else 0.0
        articulation_wpm = round((transcript_words / (speech_duration / 60.0)), 1) if speech_duration > 0 else 0.0

        # 3. Fundamental Frequency (F0 / Pitch Tracking via YIN)
        # Pitch range 65 Hz (deep male) to 400 Hz (high female/child)
        f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=2048, hop_length=512)
        voiced_f0 = f0[~np.isnan(f0)]

        if len(voiced_f0) > 10:
            f0_mean = float(np.mean(voiced_f0))
            f0_std = float(np.std(voiced_f0))
            pitch_cov = float((f0_std / f0_mean) * 100) if f0_mean > 0 else 0.0
        else:
            f0_mean = 0.0
            f0_std = 0.0
            pitch_cov = 0.0

        # 4. Clinical Heuristics
        # Flat Affect: Pitch SD < 18 Hz or pitch coefficient of variation < 9%
        flat_affect = bool(len(voiced_f0) > 10 and (f0_std < 18.0 or pitch_cov < 9.0))
        
        # Psychomotor Retardation: Pause ratio > 35% AND overall WPM < 105
        psychomotor_retardation = bool(pause_ratio > 0.35 or (wpm > 0 and wpm < 105.0))

        clinical_insights: List[str] = []
        if flat_affect:
            clinical_insights.append("Blunted pitch modulation detected (F0 standard deviation < 18 Hz), consistent with flat or restricted affect.")
        if psychomotor_retardation:
            clinical_insights.append(f"Elevated pause-to-speech ratio ({round(pause_ratio * 100, 1)}%) or reduced speech rate, indicating potential psychomotor slowing.")
        if not clinical_insights:
            clinical_insights.append("Acoustic prosody and speech modulation fall within typical conversational parameters.")

        return {
            "duration_s": round(total_duration, 2),
            "speech_duration_s": round(speech_duration, 2),
            "pause_duration_s": round(pause_duration, 2),
            "pause_ratio": round(pause_ratio, 3),
            "pause_count": pause_count,
            "words_per_minute": wpm,
            "articulation_wpm": articulation_wpm,
            "f0_mean_hz": round(f0_mean, 1),
            "f0_std_hz": round(f0_std, 1),
            "pitch_cov_percent": round(pitch_cov, 1),
            "flat_affect_detected": flat_affect,
            "psychomotor_retardation_risk": psychomotor_retardation,
            "clinical_insights": clinical_insights
        }

    except Exception:
        log.exception("Error extracting acoustic prosody from %s", audio_path)
        return _fallback_telemetry()

def _fallback_telemetry(duration: float = 0.0) -> Dict[str, Any]:
    return {
        "duration_s": round(duration, 2),
        "speech_duration_s": 0.0,
        "pause_duration_s": 0.0,
        "pause_ratio": 0.0,
        "pause_count": 0,
        "words_per_minute": 0.0,
        "articulation_wpm": 0.0,
        "f0_mean_hz": 0.0,
        "f0_std_hz": 0.0,
        "pitch_cov_percent": 0.0,
        "flat_affect_detected": False,
        "psychomotor_retardation_risk": False,
        "clinical_insights": ["Insufficient acoustic samples to compute prosody telemetry."]
    }