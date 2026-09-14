import edge_tts
import uuid
import os

VOICE_MAP = {
    "en": "en-US-JennyNeural",
    "hi": "hi-IN-SwaraNeural",
    "ar": "ar-AE-FatimaNeural",
    "fil": "fil-PH-BlessicaNeural",
}

DEFAULT_VOICE = "en-US-JennyNeural"

async def synthesize_voice_reply(text: str, language: str) -> str:
    voice = VOICE_MAP.get(language.lower(), DEFAULT_VOICE)
    os.makedirs("/tmp/tts_cache", exist_ok=True)
    out_filename = f"/tmp/tts_cache/{uuid.uuid4()}.mp3"
    
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(out_filename)
    return out_filename
