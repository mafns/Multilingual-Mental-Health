"""Voice intake pipeline tests with stand-in models.

Whisper, Edge-TTS, Ollama, the evaluator and prosody are replaced by small fakes so the
pipeline's wiring and timing can be checked without downloading models or reaching the network.
ffmpeg is real: each test turn is a real Opus/WebM clip decoded by the backend.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
import types
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

EDGE_CHUNK_DELAY_S = 0.15
EDGE_CHUNKS = [b"ID3-chunk-%d|" % i for i in range(6)]


class FakeWhisper:
    calls = []
    next_segments = None

    def __init__(self, *args, **kwargs):
        pass

    def transcribe(self, audio, **kwargs):
        FakeWhisper.calls.append((audio, kwargs))
        segments = FakeWhisper.next_segments or [
            SimpleNamespace(
                text=" I have been sleeping badly and feel tired all the time.",
                no_speech_prob=0.01,
                avg_logprob=-0.2,
                words=[SimpleNamespace(word=" I", start=0.1, end=0.2, probability=0.99)],
            )
        ]
        return iter(segments), SimpleNamespace(duration=1.0)


class FakeCommunicate:
    fail = False

    def __init__(self, text, voice, rate="+0%", pitch="+0Hz", **kwargs):
        self.text = text

    async def stream(self):
        if FakeCommunicate.fail:
            raise RuntimeError("no network")
        for chunk in EDGE_CHUNKS:
            await asyncio.sleep(EDGE_CHUNK_DELAY_S)
            yield {"type": "audio", "data": chunk}


def _ollama_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    _ollama_handler.requests.append(body)
    if not body.get("messages"):
        return httpx.Response(200, json={"done": True})
    content = json.dumps({
        "is_sufficient": True,
        "clinical_reflection": "Exhaustion that never lifts",
        "conversational_turn": "That tiredness sounds relentless. What has been piling up around you lately?",
    })
    return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})


_ollama_handler.requests = []


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    work = tmp_path_factory.mktemp("intake")
    saved_modules = dict(sys.modules)
    cwd = os.getcwd()
    os.chdir(work)

    sys.modules["faster_whisper"] = types.SimpleNamespace(WhisperModel=FakeWhisper)
    sys.modules["edge_tts"] = types.SimpleNamespace(Communicate=FakeCommunicate)
    sys.modules["app.evaluator"] = types.SimpleNamespace(evaluate_intake_session=lambda **kw: None)
    sys.modules["app.prosody"] = types.SimpleNamespace(analyze_audio_prosody=lambda *a: {})
    for name in [m for m in sys.modules if m in ("app.main", "app.asr", "app.tts", "app.interviewer")]:
        del sys.modules[name]

    from fastapi.testclient import TestClient
    import app.main as main
    import app.tts as tts
    import app.interviewer as interviewer

    tts.CACHE_DIR = str(work / "tts_cache")
    os.makedirs(tts.CACHE_DIR, exist_ok=True)
    interviewer._http = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(_ollama_handler))

    clip = work / "turn.webm"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=1.5",
         "-c:a", "libopus", str(clip)],
        check=True,
    )

    with TestClient(main.app) as client:
        yield SimpleNamespace(client=client, main=main, tts=tts, interviewer=interviewer, clip=clip.read_bytes())

    os.chdir(cwd)
    sys.modules.clear()
    sys.modules.update(saved_modules)


def _post_turn(p, session_id, language="en"):
    return p.client.post(
        "/api/intake/turn",
        files={"file": ("voice_turn.webm", p.clip, "audio/webm")},
        data={"language": language, "session_id": session_id},
    )


def test_reply_returns_before_speech_finishes_and_audio_streams(pipeline):
    FakeWhisper.next_segments = None
    start = time.perf_counter()
    res = _post_turn(pipeline, "SES-STREAMTEST01")
    elapsed = time.perf_counter() - start
    assert res.status_code == 200, res.text
    data = res.json()

    full_tts_time = EDGE_CHUNK_DELAY_S * len(EDGE_CHUNKS)
    assert elapsed < full_tts_time, f"turn took {elapsed:.2f}s, should not wait {full_tts_time:.2f}s for TTS"
    assert data["assistant_reply"].startswith("That tiredness")
    assert set(data["timings_ms"]) >= {"decode_ms", "asr_ms", "llm_ms", "total_ms"}

    path = data["audio_url"].replace("http://localhost:8000", "")
    assert path.startswith("/api/tts/")
    audio = pipeline.client.get(path)
    assert audio.status_code == 200
    assert audio.headers["content-type"] == "audio/mpeg"
    assert audio.content == b"".join(EDGE_CHUNKS)

    # Once synthesized, the clip comes from disk.
    key = path.rsplit("/", 1)[1]
    assert pipeline.tts.cached_audio(key) is not None
    again = pipeline.client.get(path)
    assert again.content == audio.content


def test_repeated_text_reuses_the_cached_clip(pipeline):
    first = pipeline.client.get("/api/intake/greeting", params={"language": "hi"}).json()
    pipeline.client.get(first["audio_url"].replace("http://localhost:8000", ""))
    second = pipeline.client.get("/api/intake/greeting", params={"language": "hi"}).json()
    assert first["audio_url"] == second["audio_url"]
    key = second["audio_url"].rsplit("/", 1)[1]
    assert pipeline.tts.cached_audio(key) is not None


def test_failed_synthesis_reports_unavailable_audio(pipeline):
    FakeCommunicate.fail = True
    try:
        key = None

        async def start():
            return pipeline.tts.request_speech("A sentence nobody has synthesized yet.", "ar")

        key = pipeline.client.portal.call(start)
        res = pipeline.client.get(f"/api/tts/{key}")
        assert res.status_code in (404, 503)
    finally:
        FakeCommunicate.fail = False


def test_whisper_gets_decoded_audio_and_language_hints(pipeline):
    FakeWhisper.calls.clear()
    FakeWhisper.next_segments = None
    assert _post_turn(pipeline, "SES-ASRHINTS001", language="hi").status_code == 200
    audio, kwargs = FakeWhisper.calls[-1]
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
    assert kwargs["language"] == "hi"
    assert kwargs["condition_on_previous_text"] is False
    assert "तनाव" in kwargs["initial_prompt"]

    assert _post_turn(pipeline, "SES-ASRHINTS002", language="fil").status_code == 200
    assert FakeWhisper.calls[-1][1]["language"] == "tl"


def test_stock_whisper_hallucination_counts_as_no_speech(pipeline):
    FakeWhisper.next_segments = [
        SimpleNamespace(text=" Thanks for watching!", no_speech_prob=0.2, avg_logprob=-0.4, words=[]),
    ]
    try:
        res = _post_turn(pipeline, "SES-HALLUCIN001")
    finally:
        FakeWhisper.next_segments = None
    assert res.status_code == 400
    assert res.json()["detail"] == "No speech detected."


def test_interviewer_uses_constrained_json_and_keeps_model_loaded(pipeline):
    _ollama_handler.requests.clear()
    assert _post_turn(pipeline, "SES-OLLAMA00001", language="ar").status_code == 200
    body = [r for r in _ollama_handler.requests if r.get("messages")][-1]
    assert body["stream"] is False
    assert body["keep_alive"]
    assert body["format"]["properties"].keys() >= {"is_sufficient", "conversational_turn"}
    assert "Language: Arabic" in body["messages"][1]["content"]


def test_interviewer_passes_previous_question(pipeline):
    history = [
        {"role": "assistant", "content": "How has your sleep been?"},
        {"role": "user", "content": "Bad, I wake up at 3am."},
    ]
    _ollama_handler.requests.clear()
    pipeline.interviewer.generate_next_intake_question(history, "q1_affect", "en")
    prompt = _ollama_handler.requests[-1]["messages"][1]["content"]
    assert "How has your sleep been?" in prompt


def test_fallback_from_last_phase_closes_the_intake(pipeline):
    turn = pipeline.interviewer._fallback_co_therapist_turn("q4_somatics", "ar")
    assert turn["session_complete"] is True
    first = pipeline.interviewer._fallback_co_therapist_turn("q1_affect", "fil")
    assert first["assistant_reply"].startswith("Mukhang")


def test_crisis_turn_still_speaks_the_safety_script(pipeline):
    FakeWhisper.next_segments = [
        SimpleNamespace(text=" I want to kill myself.", no_speech_prob=0.01, avg_logprob=-0.2, words=[]),
    ]
    try:
        res = _post_turn(pipeline, "SES-CRISIS00001")
    finally:
        FakeWhisper.next_segments = None
    data = res.json()
    assert data["immediate_safety_risk"] is True
    assert data["audio_url"].startswith("http://localhost:8000/api/tts/")
