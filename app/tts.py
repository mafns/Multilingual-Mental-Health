import os
import time
import re
import logging
import asyncio
import tempfile
import soundfile as sf
from kokoro_onnx import Kokoro
import edge_tts

log = logging.getLogger("tts")

# Use OS-native temporary directory (resolves cleanly on both Windows and Linux)
CACHE_DIR = os.path.join(tempfile.gettempdir(), "tts_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

MODEL_PATH = os.path.join("assets", "voices", "kokoro-v0_19.onnx")
VOICES_PATH = os.path.join("assets", "voices", "voices.bin")

kokoro: Kokoro | None = None
try:
    if os.path.exists(MODEL_PATH) and os.path.exists(VOICES_PATH):
        kokoro = Kokoro(MODEL_PATH, VOICES_PATH)
        log.info("Initialized local Kokoro ONNX TTS engine.")
    else:
        log.warning("Kokoro voice models not found at %s. Falling back to Edge-TTS.", MODEL_PATH)
except Exception as e:
    log.warning("Failed to initialize Kokoro ONNX: %s. Using Edge-TTS fallback.", e)

def _prepare_clinical_prosody_text(text: str) -> str:
    """Inserts conversational breathing pauses for natural clinical delivery."""
    cleaned = text.strip()
    cleaned = re.sub(r'(\w)\.\s+', r'\1... ', cleaned)
    cleaned = re.sub(r'(\w)—(\w)', r'\1, \2', cleaned)
    return cleaned

async def synthesize_voice_reply(text: str, language: str = "en") -> str:
    """
    Synthesizes speech with therapeutic pacing.
    - English: Local Kokoro-82M (voice: af_bella, speed: 0.92 for warm clinical grounding).
    - Hindi/Arabic/Tagalog: High-fidelity Edge-TTS neural models with calibrated rate.
    """
    safe_text = _prepare_clinical_prosody_text(text)
    timestamp = int(time.time() * 1000)
    out_file = os.path.join(CACHE_DIR, f"reply_{language}_{timestamp}.wav")

    # Local Kokoro path for English
    if language == "en" and kokoro is not None:
        try:
            samples, sample_rate = await asyncio.to_thread(
                kokoro.create,
                safe_text,
                voice="af_bella",
                speed=0.92,
                lang="en-us"
            )
            await asyncio.to_thread(sf.write, out_file, samples, sample_rate)
            return out_file
        except Exception:
            log.exception("Local Kokoro synthesis failed. Falling back to Edge-TTS.")

    # Edge-TTS Multilingual fallback engine
    voice_map = {
        "en": "en-US-JennyNeural",
        "hi": "hi-IN-SwaraNeural",
        "ar": "ar-SA-ZariyahNeural",
        "fil": "fil-PH-BlessicaNeural",
    }
    selected_voice = voice_map.get(language, "en-US-JennyNeural")
    out_mp3 = os.path.join(CACHE_DIR, f"reply_{language}_{timestamp}.mp3")

    communicate = edge_tts.Communicate(safe_text, selected_voice, rate="-8%", pitch="-2Hz")
    await communicate.save(out_mp3)
    return out_mp3