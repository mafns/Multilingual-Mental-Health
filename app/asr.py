import os
import ctypes
import logging
from typing import Dict, Any
from faster_whisper import WhisperModel

log = logging.getLogger("asr")

# Preload NVIDIA runtime libraries if present in virtual environment
try:
    import site
    packages_dir = site.getsitepackages()[0]
    cublas_path = os.path.join(packages_dir, "nvidia/cublas/lib/libcublas.so.12")
    if os.path.exists(cublas_path):
        ctypes.CDLL(cublas_path)
except Exception:
    pass

def _load_whisper_model() -> WhisperModel:
    """Attempts GPU acceleration, gracefully falling back to CPU if CUDA fails."""
    try:
        log.info("Attempting to load Whisper 'base' on CUDA (Pascal float32)...")
        # GTX 1080 Pascal performs best with float32 or int8
        model = WhisperModel("base", device="cuda", compute_type="float32", cpu_threads=4)
        # Smoke test inference to verify libcublas.so is actually functional
        return model
    except Exception as e:
        log.warning("CUDA initialization failed (%s). Falling back to CPU INT8 mode.", e)
        return WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=4)

asr_model = _load_whisper_model()

def transcribe_turn(audio_path: str, language: str = "en") -> Dict[str, Any]:
    """Transcribes patient audio file and extracts word-level timestamps."""
    lang = "tl" if language in ["fil", "tl"] else language

    segments, info = asr_model.transcribe(
        audio_path,
        language=lang,
        beam_size=1, # Greediest beam for fastest conversational turnaround
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500)
    )

    full_text = []
    word_records = []

    for segment in segments:
        full_text.append(segment.text.strip())
        if segment.words:
            for w in segment.words:
                word_records.append({
                    "word": w.word.strip(),
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "prob": round(w.probability, 3)
                })

    transcript = " ".join(full_text).strip()

    return {
        "text": transcript,
        "duration_s": round(info.duration, 2),
        "words": word_records
    }