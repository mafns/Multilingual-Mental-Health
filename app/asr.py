import os
import wave
import logging
from typing import Dict, Any

import numpy as np
from faster_whisper import WhisperModel

log = logging.getLogger("asr")

# Defaults: large-v3-turbo on a GPU (near large-v3 accuracy, several times faster), small on CPU.
# "base" was too weak for Hindi, Arabic and Tagalog. Override with WHISPER_MODEL / WHISPER_DEVICE.
GPU_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
CPU_MODEL = os.getenv("WHISPER_MODEL", "small")
CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", str(min(os.cpu_count() or 4, 8))))

# Short in-language context. It steers Whisper to the right script (Hindi in Devanagari rather than Urdu)
# and to punctuated conversational text, which the crisis check and the interviewer both rely on.
INITIAL_PROMPTS = {
    "en": "I've been feeling really stressed lately, and it's hard to sleep.",
    "hi": "मैं पिछले कुछ दिनों से बहुत तनाव महसूस कर रहा हूँ, और नींद भी ठीक से नहीं आती।",
    "ar": "أشعر بضغط كبير في الفترة الأخيرة، ولا أستطيع النوم جيداً.",
    "tl": "Medyo stressed ako nitong mga nakaraang araw, at hirap akong makatulog.",
}

# Phrases Whisper is known to invent from silence or breath noise.
HALLUCINATIONS = {
    "thanks for watching!", "thanks for watching.", "thank you for watching.",
    "please subscribe.", "you", "you.", "subtitles by the amara.org community",
    "شكرا للمشاهدة", "ترجمة نانسي قنقر",
}


def _load_whisper_model():
    """Returns (model, device), trying CUDA first and falling back to CPU INT8."""
    if os.getenv("WHISPER_DEVICE", "auto") != "cpu":
        try:
            log.info("Loading Whisper '%s' on CUDA (float16)...", GPU_MODEL)
            return WhisperModel(GPU_MODEL, device="cuda", compute_type="float16"), "cuda"
        except Exception as e:
            log.warning("CUDA initialization failed (%s). Falling back to CPU INT8 mode.", e)
    log.info("Loading Whisper '%s' on CPU (int8, %d threads)...", CPU_MODEL, CPU_THREADS)
    return WhisperModel(CPU_MODEL, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS), "cpu"


asr_model, ASR_DEVICE = _load_whisper_model()
# Beam search is cheap on a GPU and noticeably more accurate; on CPU greedy keeps turns fast.
BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5" if ASR_DEVICE == "cuda" else "1"))


def _read_pcm_wav(path: str) -> np.ndarray:
    """Reads the normalized 16 kHz mono PCM16 turn straight into memory, skipping a second decode."""
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def warm_up() -> None:
    """Runs one tiny transcription so the first patient turn does not pay for lazy initialization."""
    try:
        segments, _ = asr_model.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)
        list(segments)
        log.info("Whisper warm-up done.")
    except Exception:
        log.exception("Whisper warm-up failed.")


def transcribe_turn(audio_path: str, language: str = "en") -> Dict[str, Any]:
    """Transcribes patient audio file and extracts word-level timestamps."""
    lang = "tl" if language in ["fil", "tl"] else language
    audio = _read_pcm_wav(audio_path) if audio_path.endswith(".wav") else audio_path

    segments, info = asr_model.transcribe(
        audio,
        language=lang,
        beam_size=BEAM_SIZE,
        word_timestamps=True,
        initial_prompt=INITIAL_PROMPTS.get(lang),
        # Each turn is short and independent; conditioning only lets one bad segment derail the next.
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200),
        hallucination_silence_threshold=2.0,
    )

    full_text = []
    word_records = []
    prompt = (INITIAL_PROMPTS.get(lang) or "").strip().lower()

    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        # Drop segments that are probably silence, or that just echo the prompt or a stock hallucination.
        if segment.no_speech_prob > 0.6 and segment.avg_logprob < -1.0:
            continue
        if text.lower() in HALLUCINATIONS or (prompt and text.lower() == prompt):
            continue
        full_text.append(text)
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
