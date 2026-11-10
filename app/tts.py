import os
import re
import struct
import hashlib
import logging
import asyncio
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import edge_tts

log = logging.getLogger("tts")

# Use OS-native temporary directory (resolves cleanly on both Windows and Linux)
CACHE_DIR = os.path.join(tempfile.gettempdir(), "tts_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

MODEL_PATH = os.path.join("assets", "voices", "kokoro-v0_19.onnx")
VOICES_PATH = os.path.join("assets", "voices", "voices.bin")

KOKORO_VOICE = "af_bella"
KOKORO_SPEED = 0.92

EDGE_VOICES = {
    "en": "en-US-JennyNeural",
    "hi": "hi-IN-SwaraNeural",
    "ar": "ar-SA-ZariyahNeural",
    "fil": "fil-PH-BlessicaNeural",
}
EDGE_RATE = "-8%"
EDGE_PITCH = "-2Hz"
# edge-tts (aiohttp) ignores the usual proxy variables, so pass the proxy through explicitly.
# Without this, Edge-TTS fails on any network that only reaches the internet through a proxy.
EDGE_PROXY = next((os.environ[v] for v in ("EDGE_TTS_PROXY", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy") if os.environ.get(v)), None)

kokoro = None
try:
    if os.path.exists(MODEL_PATH) and os.path.exists(VOICES_PATH):
        from kokoro_onnx import Kokoro
        kokoro = Kokoro(MODEL_PATH, VOICES_PATH)
        log.info("Initialized local Kokoro ONNX TTS engine.")
    else:
        log.warning("Kokoro voice models not found at %s. Falling back to Edge-TTS.", MODEL_PATH)
except Exception as e:
    log.warning("Failed to initialize Kokoro ONNX: %s. Using Edge-TTS fallback.", e)

KEY_PATTERN = re.compile(r"^[0-9a-f]{24}$")
_MEDIA_TYPES = {".mp3": "audio/mpeg", ".wav": "audio/wav"}


def _prepare_clinical_prosody_text(text: str) -> str:
    """Inserts conversational breathing pauses for natural clinical delivery."""
    cleaned = text.strip()
    cleaned = re.sub(r'(\w)\.\s+', r'\1... ', cleaned)
    cleaned = re.sub(r'(\w)—(\w)', r'\1, \2', cleaned)
    return cleaned


def _engine_for(language: str) -> str:
    return "kokoro" if language == "en" and kokoro is not None else "edge"


def speech_key(text: str, language: str) -> str:
    """Same text, language and voice always map to the same clip, so repeated prompts are served from disk."""
    engine = _engine_for(language)
    voice = KOKORO_VOICE if engine == "kokoro" else EDGE_VOICES.get(language, EDGE_VOICES["en"])
    raw = f"{engine}|{voice}|{KOKORO_SPEED}|{EDGE_RATE}|{EDGE_PITCH}|{_prepare_clinical_prosody_text(text)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def cached_audio(key: str) -> Optional[Tuple[str, str]]:
    """Returns (path, media type) of a finished clip, if one exists."""
    for ext, media_type in _MEDIA_TYPES.items():
        path = os.path.join(CACHE_DIR, key + ext)
        if os.path.exists(path):
            return path, media_type
    return None


class SpeechJob:
    """One synthesis in flight. Listeners get audio bytes as the engine produces them."""

    def __init__(self, key: str):
        self.key = key
        self.media_type: Optional[str] = None
        self.chunks: List[bytes] = []
        self.done = False
        self.failed = False
        self._cond = asyncio.Condition()

    async def push(self, data: bytes) -> None:
        async with self._cond:
            self.chunks.append(data)
            self._cond.notify_all()

    async def finish(self, failed: bool = False) -> None:
        async with self._cond:
            self.done = True
            self.failed = failed
            self._cond.notify_all()

    async def wait_for_audio(self) -> bool:
        """Blocks until the first bytes exist or the job ends. True when there is audio to send."""
        async with self._cond:
            await self._cond.wait_for(lambda: self.chunks or self.done)
            return bool(self.chunks)

    async def iter_bytes(self):
        sent = 0
        while True:
            async with self._cond:
                await self._cond.wait_for(lambda: sent < len(self.chunks) or self.done)
                pending = self.chunks[sent:]
                finished = self.done
            for chunk in pending:
                yield chunk
            sent += len(pending)
            if finished and sent >= len(self.chunks):
                return


_JOBS: Dict[str, SpeechJob] = {}


def get_job(key: str) -> Optional[SpeechJob]:
    return _JOBS.get(key)


def _streaming_wav_header(sample_rate: int) -> bytes:
    """16-bit mono WAV header with open-ended sizes, so a browser can start playing before the clip ends."""
    unknown = 0xFFFFFFFF
    return (
        b"RIFF" + struct.pack("<I", unknown) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data" + struct.pack("<I", unknown)
    )


async def _stream_kokoro(job: SpeechJob, text: str) -> None:
    parts: List[np.ndarray] = []
    sample_rate = None
    async for samples, sr in kokoro.create_stream(text, voice=KOKORO_VOICE, speed=KOKORO_SPEED, lang="en-us"):
        if sample_rate is None:
            sample_rate = sr
            job.media_type = "audio/wav"
            await job.push(_streaming_wav_header(sr))
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        parts.append(pcm)
        await job.push(pcm.tobytes())
    if sample_rate is None:
        raise RuntimeError("Kokoro produced no audio.")
    out_path = os.path.join(CACHE_DIR, job.key + ".wav")
    tmp_path = out_path + ".part"
    await asyncio.to_thread(sf.write, tmp_path, np.concatenate(parts), sample_rate, subtype="PCM_16", format="WAV")
    os.replace(tmp_path, out_path)


async def _stream_edge(job: SpeechJob, text: str, language: str) -> None:
    voice = EDGE_VOICES.get(language, EDGE_VOICES["en"])
    communicate = edge_tts.Communicate(text, voice, rate=EDGE_RATE, pitch=EDGE_PITCH, proxy=EDGE_PROXY)
    out_path = os.path.join(CACHE_DIR, job.key + ".mp3")
    tmp_path = out_path + ".part"
    job.media_type = "audio/mpeg"
    try:
        with open(tmp_path, "wb") as f:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio" and chunk["data"]:
                    f.write(chunk["data"])
                    await job.push(chunk["data"])
        if not job.chunks:
            raise RuntimeError("Edge-TTS returned no audio.")
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


async def _run_job(job: SpeechJob, text: str, language: str) -> None:
    safe_text = _prepare_clinical_prosody_text(text)
    failed = False
    try:
        if _engine_for(language) == "kokoro":
            try:
                await _stream_kokoro(job, safe_text)
                return
            except Exception:
                if job.chunks:
                    raise
                log.exception("Local Kokoro synthesis failed. Falling back to Edge-TTS.")
        await _stream_edge(job, safe_text, language)
    except Exception:
        failed = True
        log.exception("TTS synthesis failed for language=%s", language)
    finally:
        await job.finish(failed=failed)
        _JOBS.pop(job.key, None)


def request_speech(text: str, language: str = "en") -> str:
    """Starts synthesis in the background (unless the clip is cached or already running) and returns its key.
    Must be called from the event loop. The reply can go to the browser right away; audio streams as it is made.
    """
    key = speech_key(text, language)
    if cached_audio(key) or key in _JOBS:
        return key
    job = SpeechJob(key)
    _JOBS[key] = job
    asyncio.get_running_loop().create_task(_run_job(job, text, language))
    return key


async def synthesize_voice_reply(text: str, language: str = "en") -> str:
    """Synthesizes a whole clip and returns its path. Kept for scripts and cache warm-up."""
    key = request_speech(text, language)
    job = get_job(key)
    if job is not None:
        async with job._cond:
            await job._cond.wait_for(lambda: job.done)
    cached = cached_audio(key)
    if not cached:
        raise RuntimeError(f"TTS synthesis failed for language={language}")
    return cached[0]


async def prewarm(items: List[Tuple[str, str]]) -> None:
    """Synthesizes fixed prompts ahead of time so the first patient never waits on them."""
    for text, language in items:
        try:
            await synthesize_voice_reply(text, language)
        except Exception:
            log.warning("Could not pre-synthesize a %s prompt; it will be made on first use.", language)
