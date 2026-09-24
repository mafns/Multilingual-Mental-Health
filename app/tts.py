import os
import time
import asyncio
import logging
import soundfile as sf
import edge_tts
import numpy as np

# Defensively allow pickle loading for Kokoro's voice embedding dictionary
_orig_load = np.load
def _safe_load(*args, **kwargs):
    kwargs["allow_pickle"] = True
    return _orig_load(*args, **kwargs)
np.load = _safe_load

from kokoro_onnx import Kokoro

log = logging.getLogger("tts")

CACHE_DIR = "/tmp/tts_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

VOICES_DIR = "assets/voices"
KOKORO_MODEL = os.path.join(VOICES_DIR, "kokoro-v0_19.onnx")
KOKORO_VOICES = os.path.join(VOICES_DIR, "voices.bin")

# Selected American Voice: "af_bella" (Bella) or "am_michael" (Michael)
KOKORO_VOICE_NAME = "af_bella"

# Cloud neural fallback voices for multilingual clinical intake
CLOUD_VOICES = {
    "en": "en-US-JennyNeural",
    "hi": "hi-IN-MadhurNeural",
    "fil": "fil-PH-AngeloNeural",
    "tl": "fil-PH-AngeloNeural",
    "ar": "ar-SA-HamedNeural"
}

_kokoro_instance: Kokoro | None = None

def get_kokoro_engine() -> Kokoro | None:
    """Loads Kokoro-82M ONNX model into memory if binary assets exist on disk."""
    global _kokoro_instance
    if _kokoro_instance is None:
        if os.path.exists(KOKORO_MODEL) and os.path.exists(KOKORO_VOICES):
            log.info("Loading local Kokoro-82M ONNX engine with %s...", KOKORO_VOICES)
            _kokoro_instance = Kokoro(KOKORO_MODEL, KOKORO_VOICES)
        else:
            log.warning("Kokoro model files not found in %s. English will use Edge-TTS.", VOICES_DIR)
    return _kokoro_instance

def _synthesize_kokoro_sync(engine: Kokoro, text: str, voice_name: str, filepath: str):
    """Synchronous inference saving directly to standard 16-bit PCM WAV."""
    samples, sample_rate = engine.create(
        text,
        voice=voice_name,
        speed=1.0,
        lang="en-us"
    )
    sf.write(filepath, samples, sample_rate, subtype="PCM_16")

async def synthesize_voice_reply(text: str, language: str) -> str:
    """Synthesizes clinical speech via local Kokoro (English) or Edge-TTS (multilingual)."""
    timestamp = int(time.time() * 1000)

    # 1. Local Kokoro-82M for American English
    if language == "en":
        engine = get_kokoro_engine()
        if engine:
            filename = f"reply_en_{timestamp}.wav"
            filepath = os.path.join(CACHE_DIR, filename)
            try:
                await asyncio.to_thread(_synthesize_kokoro_sync, engine, text, KOKORO_VOICE_NAME, filepath)
                if os.path.exists(filepath) and os.path.getsize(filepath) > 44:
                    return filepath
            except Exception:
                log.exception("Local Kokoro synthesis failed. Falling back to Edge-TTS.")
                if os.path.exists(filepath):
                    os.remove(filepath)

    # 2. Cloud Fallback for Hindi, Arabic, Tagalog (or Kokoro error)
    voice_code = CLOUD_VOICES.get(language, CLOUD_VOICES.get("fil" if language == "tl" else "en", "en-US-JennyNeural"))
    filename = f"reply_{language}_{timestamp}.mp3"
    filepath = os.path.join(CACHE_DIR, filename)

    communicate = edge_tts.Communicate(text, voice_code)
    await communicate.save(filepath)
    return filepath