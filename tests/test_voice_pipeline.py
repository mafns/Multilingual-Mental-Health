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
    sys.modules["app.prosody"] = types.SimpleNamespace(analyze_audio_prosody=lambda *a: {}, analyze_session_prosody=lambda *a: {})
    import app as app_pkg
    saved_attrs = dict(vars(app_pkg))
    for name in ("app.main", "app.asr", "app.tts", "app.interviewer"):
        sys.modules.pop(name, None)
        # `from app import tts` reads the package attribute before sys.modules, so drop it too,
        # or a copy imported by an earlier test (with the real edge_tts) would be reused.
        if hasattr(app_pkg, name.split(".", 1)[1]):
            delattr(app_pkg, name.split(".", 1)[1])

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
    for attr in ("main", "asr", "tts", "interviewer"):
        if attr in saved_attrs:
            setattr(app_pkg, attr, saved_attrs[attr])
        elif hasattr(app_pkg, attr):
            delattr(app_pkg, attr)


# Session tokens handed out on each session's first turn, as the patient's browser keeps them.
SESSION_TOKENS = {}


def _token_header(session_id):
    token = SESSION_TOKENS.get(session_id)
    return {"X-Session-Token": token} if token else {}


def _post_turn(p, session_id, language="en"):
    res = p.client.post(
        "/api/intake/turn",
        files={"file": ("voice_turn.webm", p.clip, "audio/webm")},
        data={"language": language, "session_id": session_id, "recording_consent": "true", "ai_consent": "true"},
        headers=_token_header(session_id),
    )
    if res.status_code == 200 and "session_token" in res.json():
        SESSION_TOKENS[session_id] = res.json()["session_token"]
    return res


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


def test_last_phase_closes_with_the_fixed_closing_only(pipeline):
    # The model's reply ends on a question; the closing must not carry it, or the patient is asked
    # something and the intake ends before they can answer.
    history = [{"role": "user", "content": "My chest feels tight in the evenings."}]
    turn = pipeline.interviewer.generate_next_intake_question(history, "q4_somatics", "ar")
    assert turn["session_complete"] is True
    assert "?" not in turn["assistant_reply"] and "؟" not in turn["assistant_reply"]
    assert turn["assistant_reply"].startswith("أقدر")


def test_fallback_from_last_phase_closes_the_intake(pipeline):
    turn = pipeline.interviewer._fallback_co_therapist_turn("q4_somatics", "ar")
    assert turn["session_complete"] is True
    first = pipeline.interviewer._fallback_co_therapist_turn("q1_affect", "fil")
    assert first["assistant_reply"].startswith("Mukhang") and first["next_state"] == "q1b_mood"


def _phases(interviewer):
    flow, state, phases = interviewer.TABS_FLOW, "q1_affect", []
    while state != "complete":
        phases.append(state)
        state = flow[state]
    return phases


def test_intake_asks_about_every_phq8_symptom(pipeline):
    interviewer = pipeline.interviewer
    focuses = [interviewer.DOMAIN_CLINICAL_OBJECTIVES[s]["focus"] for s in _phases(interviewer)]
    for topic in ("Low Mood", "Loss of Interest", "Sleep", "Energy", "Appetite",
                  "Self-Worth", "Concentration", "Slowed Down"):
        assert sum(topic in f for f in focuses) == 1, topic


def test_every_phase_has_a_fallback_in_every_language(pipeline):
    interviewer = pipeline.interviewer
    phases = _phases(interviewer)
    for state, after in zip(phases, phases[1:] + ["complete"]):
        for lang in ("en", "hi", "ar", "fil"):
            turn = interviewer._fallback_co_therapist_turn(state, lang)
            assert turn["next_state"] == after
            assert turn["session_complete"] is (after == "complete")
    # A session saved under the old flow keeps going.
    assert interviewer._fallback_co_therapist_turn("q2_trauma", "hi")["next_state"] == "q3_behavior"


def test_interviewer_is_given_the_goal_not_a_script(pipeline):
    history = [
        {"role": "user", "content": "Work has been brutal and I barely eat."},
    ]
    _ollama_handler.requests.clear()
    pipeline.interviewer.generate_next_intake_question(history, "q3a_energy", "hi")
    messages = _ollama_handler.requests[-1]["messages"]
    prompt = messages[1]["content"]
    assert "Next Target Phase: Appetite & Eating" in prompt
    assert "Language: Hindi" in prompt
    # The opening is passed as the question being answered, and the system prompt tells the model
    # to word the question itself.
    assert pipeline.main.GREETINGS["hi"] in prompt
    assert "YOUR OWN WORDS" in messages[0]["content"]


def test_interviewer_sees_earlier_turns(pipeline):
    history = [
        {"role": "assistant", "content": "How have you been sleeping?"},
        {"role": "user", "content": "I wake at 3am every night."},
        {"role": "assistant", "content": "How has your energy been?"},
        {"role": "user", "content": "Drained."},
    ]
    _ollama_handler.requests.clear()
    pipeline.interviewer.generate_next_intake_question(history, "q3a_energy", "en")
    prompt = _ollama_handler.requests[-1]["messages"][1]["content"]
    assert "Patient: I wake at 3am every night." in prompt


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


def _say(p, session_id, text, language="en"):
    FakeWhisper.next_segments = [
        SimpleNamespace(text=" " + text, no_speech_prob=0.01, avg_logprob=-0.2, words=[]),
    ]
    try:
        res = _post_turn(p, session_id, language)
    finally:
        FakeWhisper.next_segments = None
    assert res.status_code == 200, res.text
    return res.json()


def _finalize_with_stub_evaluator(p, session_id, monkeypatch):
    from app.schemas import ClinicalFlag, IntakeSessionSummary

    def fake_evaluate(session_id, dialogue_history, turn_records, language, immediate_risk):
        llm_flag = ClinicalFlag(
            flag_id=f"FLAG-{session_id}-00", symptom_severity="moderate", safety_risk="none",
            cluster="somatic", four_p_factor="perpetuating", verbatim_quote="sleeping badly",
            english_translation="sleeping badly", contextual_justification="sleep",
            guideline_id="X", evidence_citation="Y",
        )
        return IntakeSessionSummary(
            session_id=session_id, patient_language=language, total_turns=len(turn_records),
            immediate_safety_risk=immediate_risk, summary_narrative="", transcript="",
            ranked_flags=[llm_flag],
        )

    monkeypatch.setattr(p.main, "evaluate_intake_session", fake_evaluate)
    res = p.client.post("/api/intake/finalize", json={"session_id": session_id}, headers=_token_header(session_id))
    assert res.status_code == 200, res.text
    assert res.json() == {"session_id": session_id, "status": "finalized"}
    res = p.client.get(f"/api/clinician/sessions/{session_id}", headers=_clinician_header(p))
    assert res.status_code == 200, res.text
    return res.json()


def _clinician_header(p):
    return {"Authorization": f"Bearer {p.main.CLINICIAN_TOKEN}"}


def test_passive_distress_asks_a_safety_question_instead_of_moving_on(pipeline):
    _ollama_handler.requests.clear()
    data = _say(pipeline, "SES-TIER2ASK001", "Honestly I'm tired of living.")
    assert data["assistant_reply"] == pipeline.main.get_safety_check_question("en")
    assert data["tabs_focus"] == "safety_check"
    assert data["session_complete"] is False
    assert data["immediate_safety_risk"] is False
    assert data["audio_url"].startswith("http://localhost:8000/api/tts/")
    # The safety question is fixed text, not left to the interviewer model.
    assert not [r for r in _ollama_handler.requests if r.get("messages")]
    state = pipeline.main.SERVER_SESSIONS["SES-TIER2ASK001"]
    assert state["safety_review_required"] is True
    assert state["current_state"] == "q1_affect"
    assert len(state["turn_records"]) == 1


def test_safety_question_is_asked_in_the_patients_language(pipeline):
    data = _say(pipeline, "SES-TIER2HI0001", "sab khatam karna hai", language="hi")
    assert data["assistant_reply"] == pipeline.main.get_safety_check_question("hi")


def test_yes_to_the_safety_question_starts_the_crisis_protocol(pipeline):
    sid = "SES-TIER2YES001"
    _say(pipeline, sid, "I can't go on.")
    data = _say(pipeline, sid, "Sometimes, yeah.")
    assert data["immediate_safety_risk"] is True
    assert data["session_complete"] is True
    assert data["tabs_focus"] == "crisis_halt"
    assert data["crisis_resource"]["helpline_number"]
    event = pipeline.main.SERVER_SESSIONS[sid]["safety_events"][0]
    assert event["outcome"] == "escalated"


def test_explicit_statement_after_the_question_starts_the_crisis_protocol(pipeline):
    sid = "SES-TIER2T1A001"
    _say(pipeline, sid, "I'm tired of living.")
    data = _say(pipeline, sid, "No... I want to kill myself.")
    assert data["tabs_focus"] == "crisis_halt"
    assert pipeline.main.SERVER_SESSIONS[sid]["safety_events"][0]["outcome"] == "escalated"


def test_more_distress_in_the_answer_starts_the_crisis_protocol(pipeline):
    sid = "SES-TIER2AGN001"
    _say(pipeline, sid, "I'm tired of living.")
    data = _say(pipeline, sid, "I just can't go on.")
    assert data["tabs_focus"] == "crisis_halt"


def test_no_to_the_safety_question_resumes_the_intake_and_flags_the_clinician(pipeline, monkeypatch):
    sid = "SES-TIER2NO0001"
    _say(pipeline, sid, "I'm tired of living.")
    data = _say(pipeline, sid, "No, not really. I just feel exhausted.")
    assert data["immediate_safety_risk"] is False
    assert data["tabs_focus"] != "crisis_halt"
    assert data["assistant_reply"].startswith("That tiredness")
    state = pipeline.main.SERVER_SESSIONS[sid]
    assert state["safety_events"][0]["outcome"] == "denied"
    assert state["awaiting_safety_answer"] is False

    summary = _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)
    assert summary["safety_review_required"] is True
    assert summary["immediate_safety_risk"] is False
    first = summary["ranked_flags"][0]
    assert first["flag_id"] == f"SAFETY-{sid}-00"
    assert first["safety_risk"] == "review"
    assert first["verbatim_quote"] == "I'm tired of living."
    assert "not really" in first["contextual_justification"]
    assert len(summary["ranked_flags"]) == 2


def test_unclear_answer_resumes_the_intake_but_keeps_the_flag(pipeline):
    sid = "SES-TIER2UNC001"
    _say(pipeline, sid, "I'm tired of living.")
    data = _say(pipeline, sid, "I don't know how to answer that.")
    assert data["tabs_focus"] != "crisis_halt"
    state = pipeline.main.SERVER_SESSIONS[sid]
    assert state["safety_events"][0]["outcome"] == "unclear"
    assert state["safety_review_required"] is True


def test_safety_question_is_asked_once_per_session(pipeline, monkeypatch):
    sid = "SES-TIER2ONCE01"
    _say(pipeline, sid, "I'm tired of living.")
    _say(pipeline, sid, "No.")
    data = _say(pipeline, sid, "Some days I feel I can't go on, but I'm not going to do anything.")
    assert data["tabs_focus"] not in ("safety_check", "crisis_halt")
    assert data["assistant_reply"].startswith("That tiredness")
    state = pipeline.main.SERVER_SESSIONS[sid]
    assert [e["outcome"] for e in state["safety_events"]] == ["denied", "repeat"]
    assert len(state["turn_records"]) == 3

    summary = _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)
    safety = [f for f in summary["ranked_flags"] if f["flag_id"].startswith("SAFETY-")]
    assert [f["turn_idx"] for f in safety] == [0, 2]


def test_session_ending_before_the_answer_still_flags_the_clinician(pipeline, monkeypatch):
    sid = "SES-TIER2END001"
    _say(pipeline, sid, "I'm tired of living.")
    summary = _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)
    assert summary["safety_review_required"] is True
    assert summary["ranked_flags"][0]["safety_risk"] == "review"
    assert "before the patient answered" in summary["ranked_flags"][0]["contextual_justification"]


def test_plain_turns_do_not_flag_safety(pipeline):
    sid = "SES-TIER2NONE01"
    _say(pipeline, sid, "Work has been stressful and I sleep badly.")
    state = pipeline.main.SERVER_SESSIONS[sid]
    assert state["safety_review_required"] is False
    assert state["safety_events"] == []


def test_locale_config_reports_region(pipeline, monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_REGION", "IN")
    body = pipeline.client.get("/api/config/locale?language=hi").json()
    assert body["region"] == "IN"
    assert "14416" in body["crisis_resource"]["helpline_number"]


def test_turn_requires_consent(pipeline, monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_REGION", "IN")
    FakeWhisper.next_segments = None
    files = {"file": ("voice_turn.webm", pipeline.clip, "audio/webm")}
    r = pipeline.client.post("/api/intake/turn", data={"session_id": "SES-CONSENT00001", "language": "en"}, files=files)
    assert r.status_code == 403

    r = _post_turn(pipeline, "SES-CONSENT00001")
    assert r.status_code == 200, r.text
    state = pipeline.main.SERVER_SESSIONS["SES-CONSENT00001"]
    assert state["region"] == "IN" and state["recording_consent"] and state["ai_consent"]
    assert state["consent_recorded_at"]


# --- Data protection --------------------------------------------------------------------


def test_later_turns_need_the_session_token(pipeline):
    sid = "SES-TOKEN000001"
    FakeWhisper.next_segments = None
    first = _post_turn(pipeline, sid)
    assert first.status_code == 200, first.text
    assert first.json()["session_token"]

    files = {"file": ("voice_turn.webm", pipeline.clip, "audio/webm")}
    data = {"language": "en", "session_id": sid, "recording_consent": "true", "ai_consent": "true"}
    assert pipeline.client.post("/api/intake/turn", files=files, data=data).status_code == 403
    wrong = {"X-Session-Token": "not-the-token"}
    assert pipeline.client.post("/api/intake/turn", files=files, data=data, headers=wrong).status_code == 403

    second = _post_turn(pipeline, sid)
    assert second.status_code == 200, second.text
    assert "session_token" not in second.json()


def test_a_failed_first_turn_can_be_retried(pipeline):
    sid = "SES-RETRYFIRST01"
    FakeWhisper.next_segments = [SimpleNamespace(text="", no_speech_prob=0.9, avg_logprob=-2.0, words=[])]
    try:
        assert _post_turn(pipeline, sid).status_code == 400
    finally:
        FakeWhisper.next_segments = None
    assert sid not in pipeline.main.SERVER_SESSIONS
    assert _post_turn(pipeline, sid).status_code == 200


def test_finalize_needs_the_session_token(pipeline):
    sid = "SES-FINTOKEN001"
    _say(pipeline, sid, "Work has been stressful.")
    res = pipeline.client.post("/api/intake/finalize", json={"session_id": sid})
    assert res.status_code == 403
    res = pipeline.client.post("/api/intake/finalize", json={"session_id": sid}, headers={"X-Session-Token": "guess"})
    assert res.status_code == 403


def test_no_plaintext_audio_is_left_on_disk(pipeline, monkeypatch):
    sid = "SES-AUDIOENC001"
    _say(pipeline, sid, "Work has been stressful.")
    _say(pipeline, sid, "I sleep badly.")
    _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)

    files = sorted(os.listdir(os.path.join(pipeline.main.STORAGE_DIR, sid)))
    assert files == ["master.wav.enc", "turn_000.wav.enc", "turn_001.wav.enc"]
    with open(os.path.join(pipeline.main.STORAGE_DIR, sid, "master.wav.enc"), "rb") as f:
        assert not f.read().startswith(b"RIFF")

    res = pipeline.client.get(f"/api/sessions/audio/{sid}", headers=_clinician_header(pipeline))
    assert res.status_code == 200
    assert res.headers["content-type"] == "audio/wav"
    assert res.content.startswith(b"RIFF")
    assert pipeline.client.get(f"/api/sessions/audio/{sid}").status_code == 401


def test_refinalizing_does_not_duplicate_the_session(pipeline, monkeypatch):
    sid = "SES-REFINAL0001"
    _say(pipeline, sid, "Work has been stressful.")
    _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)
    _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)
    queue = pipeline.client.get("/api/clinician/sessions", headers=_clinician_header(pipeline)).json()
    assert [s["session_id"] for s in queue].count(sid) == 1


def test_no_turns_after_the_session_is_finalized(pipeline, monkeypatch):
    sid = "SES-CLOSED00001"
    _say(pipeline, sid, "Work has been stressful.")
    _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)
    assert _post_turn(pipeline, sid).status_code == 409


def test_clinician_reviews_are_read_back(pipeline, monkeypatch):
    sid = "SES-REVIEW00001"
    _say(pipeline, sid, "Work has been stressful.")
    summary = _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)
    assert summary["reviews"] == []
    flag_id = summary["ranked_flags"][0]["flag_id"]
    review = {
        "session_id": sid, "flag_id": flag_id, "is_warranted": False,
        "revised_symptom_severity": "low", "clinician_notes": "Ordinary work stress.",
    }

    assert pipeline.client.post("/api/clinician/review", json=review).status_code == 401
    res = pipeline.client.post("/api/clinician/review", json=review, headers=_clinician_header(pipeline))
    assert res.status_code == 200, res.text
    assert res.json()["timestamp"]
    bad = dict(review, flag_id="FLAG-NOT-THERE")
    assert pipeline.client.post("/api/clinician/review", json=bad, headers=_clinician_header(pipeline)).status_code == 404

    queue = pipeline.client.get("/api/clinician/sessions", headers=_clinician_header(pipeline)).json()
    saved = next(s for s in queue if s["session_id"] == sid)["reviews"]
    assert len(saved) == 1
    assert saved[0]["clinician_notes"] == "Ordinary work stress."
    assert saved[0]["is_warranted"] is False

    listed = pipeline.client.get(f"/api/clinician/reviews?session_id={sid}", headers=_clinician_header(pipeline)).json()
    assert [r["flag_id"] for r in listed] == [flag_id]


def test_patient_can_delete_their_session(pipeline, monkeypatch):
    sid = "SES-WITHDRAW001"
    _say(pipeline, sid, "Work has been stressful.")
    _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)

    assert pipeline.client.delete(f"/api/intake/session/{sid}").status_code == 403
    res = pipeline.client.delete(f"/api/intake/session/{sid}", headers=_token_header(sid))
    assert res.status_code == 200, res.text

    assert sid not in pipeline.main.SERVER_SESSIONS
    assert not os.path.exists(os.path.join(pipeline.main.STORAGE_DIR, sid))
    assert pipeline.client.get(f"/api/clinician/sessions/{sid}", headers=_clinician_header(pipeline)).status_code == 404


def test_clinician_can_delete_a_session(pipeline, monkeypatch):
    sid = "SES-ERASE000001"
    _say(pipeline, sid, "Work has been stressful.")
    _finalize_with_stub_evaluator(pipeline, sid, monkeypatch)

    assert pipeline.client.delete(f"/api/clinician/sessions/{sid}").status_code == 401
    res = pipeline.client.delete(f"/api/clinician/sessions/{sid}", headers=_clinician_header(pipeline))
    assert res.status_code == 200
    assert pipeline.client.delete(f"/api/clinician/sessions/{sid}", headers=_clinician_header(pipeline)).status_code == 404
    assert sid not in pipeline.main.SERVER_SESSIONS
