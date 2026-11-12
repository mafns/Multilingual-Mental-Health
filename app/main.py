import os
import re
import hmac
import time
import hashlib
import secrets
import shutil
import subprocess
import asyncio
import logging
import tempfile
from typing import Dict, Any, List, Optional, Tuple

from fastapi import Depends, FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from app.prosody import analyze_session_prosody
from app.auth import CLINICIAN_TOKEN, CLINICIAN_TOKEN_GENERATED, require_clinician
from app.schemas import (
    ClinicianReviewRecord,
    ClinicianReviewSubmission,
    ClinicianSessionView,
    IntakeFinalizeReceipt,
    ProsodyTelemetry,
)
from app import asr, interviewer, tts
from app.asr import transcribe_turn
from app.crisis import assess_crisis, classify_safety_answer, get_safety_check_question, build_safety_flags
from app.regions import get_crisis_resource, get_deployment_region
from app.interviewer import generate_next_intake_question, _generate_intake_closure
from app.evaluator import evaluate_intake_session
from app.audio import normalize_to_pcm_wav, concat_pcm_wavs, frames_to_seconds
from app.session_store import SQLiteSessionStore, utc_now_iso
from app.config import CORS_ORIGINS, PUBLIC_API_URL
from app.data_crypto import ENCRYPTED_SUFFIX, encrypt_bytes, encrypt_file, read_encrypted_file
from app.retention import PURGE_INTERVAL_S, delete_session, import_legacy_logs, purge_expired

app = FastAPI(title="Clinical Voice Intake Platform")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("intake")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CACHE_DIR = os.path.join(tempfile.gettempdir(), "tts_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

STORAGE_DIR = os.path.join("storage", "sessions")
os.makedirs(STORAGE_DIR, exist_ok=True)

# Session state, evaluator summaries and clinician reviews live in SQLite (storage/sessions.db)
# with transcripts and clinical content encrypted (app/data_crypto.py). Recordings are stored
# as encrypted *.wav.enc files. Reads return a copy, so handlers must write the updated state
# back before returning.
SERVER_SESSIONS = SQLiteSessionStore()

# The patient's browser gets a random token with its first turn and must send it back as
# X-Session-Token on later turns, on finalize and to delete the session. Only its hash is stored.
SESSION_TOKEN_HEADER = "X-Session-Token"

# Bump when the consent wording in the frontend changes, so stored consent
# records show which text the patient agreed to.
CONSENT_VERSION = "2026-10-05"

def _form_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")

def _hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()

def _require_session_token(session_state: Dict[str, Any], supplied: Optional[str]) -> None:
    expected = session_state.get("session_token_hash")
    if not expected:
        # Sessions started before tokens existed cannot prove ownership, so they are locked
        # to patients; clinicians can still read and delete them.
        raise HTTPException(status_code=403, detail="This session can no longer be changed from the browser.")
    if not supplied or not hmac.compare_digest(_hash_session_token(supplied), expected):
        raise HTTPException(status_code=403, detail="Session token missing or invalid.")

@app.on_event("startup")
async def _protect_stored_data():
    # Load the encryption key now, so a bad key fails at startup and not mid-intake.
    encrypt_bytes(b"")
    await asyncio.to_thread(import_legacy_logs, SERVER_SESSIONS)
    asyncio.create_task(_retention_loop())

async def _retention_loop():
    while True:
        try:
            await asyncio.to_thread(purge_expired, SERVER_SESSIONS, STORAGE_DIR)
        except Exception:
            log.exception("Retention purge failed; will retry")
        await asyncio.sleep(PURGE_INTERVAL_S)

@app.on_event("startup")
async def _log_deployment_region():
    resource = get_crisis_resource("en")
    log.info("Deployment region: %s (crisis line: %s %s)", resource["region"], resource["helpline_name"], resource["helpline_number"])
    if not resource["verified"]:
        log.warning("Crisis resources for region %s are not verified against an official source. See app/regions.py.", resource["region"])

@app.on_event("startup")
async def _warn_if_clinician_token_is_generated():
    if CLINICIAN_TOKEN_GENERATED:
        print(
            f"\n[auth] CLINICIAN_TOKEN env var not set. Generated a token for this run:\n"
            f"       {CLINICIAN_TOKEN}\n"
            f"       Set CLINICIAN_TOKEN explicitly for anything beyond local testing.\n",
            flush=True,
        )

GREETINGS = {
    "en": "Hello. I'm here to listen. What has been weighing on your mind or causing you stress recently?",
    "hi": "नमस्ते। मैं आपको सुनने के लिए यहाँ हूँ। हाल ही में किस बात से आपको सबसे ज़्यादा तनाव या परेशानी महसूस हो रही है?",
    "ar": "مرحباً. أنا هنا للاستماع إليك. ما هي أكثر الأمور أو الضغوطات التي تثقل كاهلك مؤخراً؟",
    "fil": "Kumusta. Narito ako upang makinig. Ano ang mga bagay o pagbabago na nagdudulot sa iyo ng matinding stress o bigat kamakailan?",
}

@app.on_event("startup")
async def _warm_up_voice_pipeline():
    """Loads Whisper and the interviewer model and pre-synthesizes fixed prompts, in the background,
    so the first patient does not wait on cold models or on TTS for the greeting and crisis script."""
    fixed: List[tuple] = []
    for lang, greeting in GREETINGS.items():
        fixed.append((greeting, lang))
        fixed.append((_generate_intake_closure(lang)["assistant_reply"], lang))
        # Any tier-1 phrase returns the crisis script for that language.
        _, resource = assess_crisis("kill myself", lang)
        if resource:
            fixed.append((resource["spoken_message"], lang))
        fixed.append((get_safety_check_question(lang), lang))
    asyncio.create_task(asyncio.to_thread(asr.warm_up))
    asyncio.create_task(asyncio.to_thread(interviewer.warm_up))
    asyncio.create_task(tts.prewarm(fixed))

def _speech_url(text: str, language: str) -> str | None:
    """Starts TTS in the background and returns a URL that streams the audio while it is being made."""
    try:
        key = tts.request_speech(text, language)
    except Exception:
        log.exception("TTS could not start for language=%s; falling back to text-only", language)
        return None
    return f"{PUBLIC_API_URL}/api/tts/{key}"

def validate_session_id(sid: str) -> str:
    if not sid or not re.match(r"^SES-[A-Za-z0-9_-]{6,36}$", sid):
        raise HTTPException(status_code=400, detail="Invalid session identifier structure.")
    return sid

@app.get("/api/config/locale")
async def get_locale_config(language: str = "en"):
    """Deployment region and its crisis resources, shown on the consent screen."""
    return {
        "region": get_deployment_region(),
        "crisis_resource": get_crisis_resource(language),
        "consent_version": CONSENT_VERSION,
    }

@app.get("/api/intake/greeting")
async def get_greeting_audio(language: str = "en"):
    text = GREETINGS.get(language, GREETINGS["en"])
    return {"audio_url": _speech_url(text, language), "text": text}

@app.get("/api/tts/{key}")
async def stream_tts_audio(key: str):
    """Serves a finished clip from disk, or streams one that is still being synthesized."""
    if not tts.KEY_PATTERN.match(key):
        raise HTTPException(status_code=400, detail="Invalid audio key.")
    cached = tts.cached_audio(key)
    if cached:
        return FileResponse(cached[0], media_type=cached[1])
    job = tts.get_job(key)
    if job is None:
        cached = tts.cached_audio(key)
        if cached:
            return FileResponse(cached[0], media_type=cached[1])
        raise HTTPException(status_code=404, detail="Audio clip not found.")
    if not await job.wait_for_audio():
        raise HTTPException(status_code=503, detail="Speech synthesis failed.")
    return StreamingResponse(job.iter_bytes(), media_type=job.media_type, headers={"Cache-Control": "no-store"})

@app.post("/api/intake/turn")
async def handle_intake_turn(
    file: UploadFile = File(...),
    language: str = Form("en"),
    session_id: str = Form(...),
    recording_consent: str = Form("false"),
    ai_consent: str = Form("false"),
    consent_version: str = Form(""),
    x_session_token: Optional[str] = Header(default=None),
):
    sid = validate_session_id(session_id)
    if not (_form_bool(recording_consent) and _form_bool(ai_consent)):
        raise HTTPException(status_code=403, detail="Recording and AI-intake consent are required before the intake can begin.")

    if sid in SERVER_SESSIONS:
        session_state = SERVER_SESSIONS[sid]
        _require_session_token(session_state, x_session_token)
        if session_state.get("finalized_at"):
            raise HTTPException(status_code=409, detail="This intake session has already ended.")
        issued: Dict[str, str] = {}
    else:
        # Nothing is saved until the first turn succeeds, so a failed first turn can simply be retried.
        new_token = secrets.token_urlsafe(32)
        issued = {"session_token": new_token}
        session_state = {
            "session_id": sid,
            "session_token_hash": _hash_session_token(new_token),
            "language": language,
            "region": get_deployment_region(),
            "recording_consent": True,
            "ai_consent": True,
            "consent_version": consent_version or CONSENT_VERSION,
            "consent_recorded_at": utc_now_iso(),
            "history": [],
            "turn_records": [],
            "immediate_safety_risk": False,
            "cumulative_duration_s": 0.0,
            "cumulative_frames": 0,
            "current_state": "q1_affect",
            "state_retries": 0,
            "safety_review_required": False,
            "awaiting_safety_answer": False,
            "safety_events": []
        }

    session_dir = os.path.join(STORAGE_DIR, sid)
    os.makedirs(session_dir, exist_ok=True)
    turn_idx = len(session_state["turn_records"])
    turn_file_path = os.path.join(session_dir, f"turn_{turn_idx:03d}.webm")
    turn_wav_path = os.path.join(session_dir, f"turn_{turn_idx:03d}.wav")

    with open(turn_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    timings: Dict[str, int] = {}
    t0 = time.perf_counter()
    def _mark(stage: str) -> None:
        timings[stage] = round((time.perf_counter() - t0) * 1000)

    try:
        # Decode to uniform 16 kHz PCM first so ASR word times and the master recording share one timeline.
        try:
            turn_frames = await asyncio.to_thread(normalize_to_pcm_wav, turn_file_path, turn_wav_path)
        except subprocess.CalledProcessError as e:
            log.error("Could not decode turn audio for %s: %s", sid, (e.stderr or b"").decode(errors="replace").strip())
            raise HTTPException(status_code=400, detail="Could not decode the uploaded audio.")
        _mark("decode_ms")

        asr_res = await asyncio.to_thread(transcribe_turn, turn_wav_path, language)
        user_transcript = asr_res["text"]
        _mark("asr_ms")

        if not user_transcript:
            raise HTTPException(status_code=400, detail="No speech detected.")

        # Deterministic Crisis Triage Check
        risk_level, emergency_resource = assess_crisis(user_transcript, language, session_state.get("region"))

        # Tier-2 follow-up: this turn answers the safety question asked on the previous turn.
        if session_state.get("awaiting_safety_answer"):
            session_state["awaiting_safety_answer"] = False
            event = session_state["safety_events"][-1]
            event["answer_turn_idx"] = turn_idx
            event["answer"] = user_transcript
            answer = "yes" if risk_level == "check" else classify_safety_answer(user_transcript, language)
            if risk_level == "crisis" or answer == "yes":
                event["outcome"] = "escalated"
                risk_level, emergency_resource = "crisis", get_crisis_resource(language, session_state.get("region"))
            else:
                event["outcome"] = "denied" if answer == "no" else "unclear"
                log.warning("Session %s safety follow-up answered (%s); continuing intake, flagged for clinician", sid, event["outcome"])
                # The answer is not itself a new tier-2 hit; carry on with the intake.
                risk_level = "safe"

        if risk_level == "check":
            # Passive or ambiguous distress: flag the session for clinician review, and the first
            # time it happens ask one gentle, direct safety question before going on.
            session_state["safety_review_required"] = True
            events = session_state.setdefault("safety_events", [])
            ask_now = not any(e.get("question_asked") for e in events)
            events.append({
                "turn_idx": turn_idx,
                "quote": user_transcript,
                "question_asked": ask_now,
                "outcome": "pending" if ask_now else "repeat",
            })
            log.warning("Session %s turn %d: tier-2 distress statement, flagged for clinician", sid, turn_idx)

            if ask_now:
                question = get_safety_check_question(language)
                session_state["awaiting_safety_answer"] = True
                session_state["history"].append({"role": "user", "content": user_transcript})
                session_state["history"].append({"role": "assistant", "content": question})
                _record_turn_audio(session_state, asr_res, turn_wav_path, turn_frames)
                audio_url = _speech_url(question, language)
                SERVER_SESSIONS[sid] = session_state
                _mark("total_ms")
                log.info("Turn %s/%d safety-check timings: %s", sid, turn_idx, timings)
                return {
                    "session_id": sid,
                    "user_transcript": user_transcript,
                    "assistant_reply": question,
                    "audio_url": audio_url,
                    "tabs_focus": "safety_check",
                    "session_complete": False,
                    "immediate_safety_risk": session_state["immediate_safety_risk"],
                    "timings_ms": timings,
                    **issued
                }
            # Asked once already this session: the flag is recorded, so continue the intake.

        if risk_level == "crisis":
            session_state["immediate_safety_risk"] = True
            session_state["history"].append({"role": "user", "content": user_transcript})
            # Keep the crisis statement in the recording so clinicians can hear it.
            _record_turn_audio(session_state, asr_res, turn_wav_path, turn_frames)

            spoken_script = emergency_resource["spoken_message"]
            audio_url = _speech_url(spoken_script, language)
            SERVER_SESSIONS[sid] = session_state
            _mark("total_ms")
            log.info("Turn %s/%d crisis timings: %s", sid, turn_idx, timings)

            return {
                "session_id": sid,
                "user_transcript": user_transcript,
                "assistant_reply": spoken_script,
                "audio_url": audio_url,
                "session_complete": True,
                "immediate_safety_risk": True,
                "crisis_resource": emergency_resource,
                "tabs_focus": "crisis_halt",
                "timings_ms": timings,
                **issued
            }

        # Co-Therapist Question Loop
        session_state["history"].append({"role": "user", "content": user_transcript})

        turn_result = await asyncio.to_thread(
            generate_next_intake_question,
            session_state["history"],
            session_state["current_state"],
            language,
            session_state.get("state_retries", 0)
        )

        _mark("llm_ms")
        assistant_reply = turn_result["assistant_reply"]
        next_state = turn_result.get("next_state", "complete")

        # Repetition Guard Tracking
        if next_state != session_state["current_state"]:
            session_state["state_retries"] = 0
        else:
            session_state["state_retries"] = session_state.get("state_retries", 0) + 1

        session_state["current_state"] = next_state
        session_state["history"].append({"role": "assistant", "content": assistant_reply})

        # Speech is synthesized in the background and streamed, so the reply is not held back by TTS.
        audio_url = _speech_url(assistant_reply, language)

        _record_turn_audio(session_state, asr_res, turn_wav_path, turn_frames)
        SERVER_SESSIONS[sid] = session_state
        _mark("total_ms")
        log.info("Turn %s/%d timings: %s", sid, turn_idx, timings)

        return {
            "session_id": sid,
            "user_transcript": user_transcript,
            "assistant_reply": assistant_reply,
            "audio_url": audio_url,
            "tabs_focus": session_state["current_state"],
            "session_complete": turn_result.get("session_complete", False),
            "immediate_safety_risk": session_state["immediate_safety_risk"],
            "timings_ms": timings,
            **issued
        }

    finally:
        _secure_turn_audio(session_state, turn_file_path, turn_wav_path)

def _secure_turn_audio(session_state: Dict[str, Any], upload_path: str, wav_path: str) -> None:
    """Leaves no plaintext audio behind: the upload is dropped, and the decoded turn is encrypted
    if it made it onto the session timeline, or deleted if the turn failed."""
    if os.path.exists(upload_path):
        os.remove(upload_path)
    if not os.path.exists(wav_path):
        return
    name = os.path.basename(wav_path)
    if any(t.get("audio_file") == name for t in session_state["turn_records"]):
        encrypt_file(wav_path, wav_path + ENCRYPTED_SUFFIX)
    else:
        os.remove(wav_path)

def _readable_turn_audio(session_dir: str, name: str, work_dir: str) -> Optional[str]:
    """Decrypts a turn recording into a scratch folder and returns its path. Sessions recorded
    before encryption still have the plain WAV, which is used as it is."""
    encrypted = os.path.join(session_dir, name + ENCRYPTED_SUFFIX)
    if os.path.exists(encrypted):
        plain = os.path.join(work_dir, name)
        with open(plain, "wb") as f:
            f.write(read_encrypted_file(encrypted))
        return plain
    legacy = os.path.join(session_dir, name)
    return legacy if os.path.exists(legacy) else None

def _record_turn_audio(session_state: Dict[str, Any], asr_res: Dict[str, Any], wav_path: str, frames: int) -> None:
    """Places a turn on the master timeline using its exact sample count, not a rounded duration."""
    offset_frames = session_state.get("cumulative_frames", 0)
    duration_s = frames_to_seconds(frames)
    asr_res["audio_file"] = os.path.basename(wav_path)
    asr_res["frame_offset"] = offset_frames
    asr_res["frame_count"] = frames
    asr_res["cumulative_offset_s"] = frames_to_seconds(offset_frames)
    asr_res["duration_s"] = duration_s
    # Keep word times inside the turn so a phrase never spills into the next one.
    for w in asr_res.get("words", []):
        w["start"] = min(max(w["start"], 0.0), duration_s)
        w["end"] = min(max(w["end"], w["start"]), duration_s)
    session_state["cumulative_frames"] = offset_frames + frames
    session_state["cumulative_duration_s"] = frames_to_seconds(offset_frames + frames)
    session_state["turn_records"].append(asr_res)

@app.post("/api/intake/finalize", response_model=IntakeFinalizeReceipt)
async def finalize_session(payload: dict, x_session_token: Optional[str] = Header(default=None)):
    sid = validate_session_id(payload.get("session_id", ""))
    if sid not in SERVER_SESSIONS:
        raise HTTPException(status_code=404, detail="Session state not found on server.")

    session_state = SERVER_SESSIONS[sid]
    _require_session_token(session_state, x_session_token)
    session_dir = os.path.join(STORAGE_DIR, sid)
    timeline = [t for t in session_state["turn_records"] if t.get("audio_file")]

    # Recordings are decrypted only into a scratch folder that is removed when finalize ends.
    with tempfile.TemporaryDirectory(prefix="intake-finalize-") as work_dir:
        # Only turns that made it onto the timeline go into the master, in timeline order.
        turns: List[Tuple[Dict[str, Any], str]] = []
        for t in timeline:
            path = await asyncio.to_thread(_readable_turn_audio, session_dir, t["audio_file"], work_dir)
            if path:
                turns.append((t, path))
            else:
                log.error("Turn audio %s is missing for session %s", t["audio_file"], sid)
        turn_wavs = [path for _, path in turns]

        if turn_wavs:
            master_tmp = os.path.join(work_dir, "master.wav")
            try:
                offsets = await asyncio.to_thread(concat_pcm_wavs, turn_wavs, master_tmp)
                expected = [t["frame_offset"] for t, _ in turns]
                if offsets != expected:
                    log.error("Master audio offsets %s do not match turn offsets %s for session %s", offsets, expected, sid)
                await asyncio.to_thread(
                    encrypt_file, master_tmp, os.path.join(session_dir, "master.wav" + ENCRYPTED_SUFFIX)
                )
            except Exception:
                log.exception("Master audio stitching failed for session %s. Continuing with evaluation.", sid)

        summary = await asyncio.to_thread(
            evaluate_intake_session,
            session_id=sid,
            dialogue_history=session_state["history"],
            turn_records=session_state["turn_records"],
            language=session_state["language"],
            immediate_risk=session_state["immediate_safety_risk"]
        )
        summary.deployment_region = session_state.get("region")
        summary.recording_consent = session_state.get("recording_consent")
        summary.ai_consent = session_state.get("ai_consent")
        summary.consent_version = session_state.get("consent_version")

        # Screen-detected distress always reaches the clinician, whatever the LLM evaluator found.
        safety_flags = build_safety_flags(sid, session_state.get("safety_events", []), session_state["turn_records"])
        if safety_flags:
            risk_order = {"urgent": 0, "review": 1, "none": 2}
            summary.ranked_flags = sorted(safety_flags + summary.ranked_flags, key=lambda f: risk_order.get(f.safety_risk, 3))
        summary.safety_review_required = session_state.get("safety_review_required", False)

        # Extract Acoustic Prosody Telemetry per patient turn, so time between turns is not counted as pausing
        if turn_wavs:
            word_counts = [len(t.get("words", [])) for t, _ in turns]
            prosody_dict = await asyncio.to_thread(analyze_session_prosody, turn_wavs, word_counts)
            summary.prosody = ProsodyTelemetry(**prosody_dict)

    # One summary per session: finalizing again (a retry, or the crisis path and the closing
    # turn both firing) replaces the earlier summary instead of queueing a duplicate.
    SERVER_SESSIONS.save_summary(sid, summary.model_dump(mode="json"))
    session_state["finalized_at"] = session_state.get("finalized_at") or utc_now_iso()
    SERVER_SESSIONS[sid] = session_state

    # The clinical summary is for clinicians; the patient's browser only learns that it was saved.
    return IntakeFinalizeReceipt(session_id=sid)

@app.delete("/api/intake/session/{session_id}")
async def delete_own_session(session_id: str, x_session_token: Optional[str] = Header(default=None)):
    """Lets the patient withdraw: removes their transcript, summary, reviews and recordings."""
    sid = validate_session_id(session_id)
    session_state = SERVER_SESSIONS.get(sid)
    if session_state is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    _require_session_token(session_state, x_session_token)
    await asyncio.to_thread(delete_session, SERVER_SESSIONS, STORAGE_DIR, sid)
    return {"session_id": sid, "status": "deleted"}

@app.get("/api/sessions/audio/{session_id}")
async def stream_session_audio(session_id: str, _: str = Depends(require_clinician)):
    sid = validate_session_id(session_id)
    encrypted_path = os.path.join(STORAGE_DIR, sid, "master.wav" + ENCRYPTED_SUFFIX)
    if os.path.exists(encrypted_path):
        audio = await asyncio.to_thread(read_encrypted_file, encrypted_path)
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
    # Sessions finalized before encryption at rest have a plain master file.
    wav_path = os.path.join(STORAGE_DIR, sid, "master.wav")
    if os.path.exists(wav_path):
        return FileResponse(wav_path, media_type="audio/wav")
    # Sessions finalized before PCM alignment only have the old MP3 master.
    mp3_path = os.path.join(STORAGE_DIR, sid, "master.mp3")
    if os.path.exists(mp3_path):
        return FileResponse(mp3_path, media_type="audio/mpeg")
    raise HTTPException(status_code=404, detail="Master audio recording not found.")

def _clinician_views(summaries: List[Dict[str, Any]], reviews: List[Dict[str, Any]]) -> List[ClinicianSessionView]:
    by_session: Dict[str, List[Dict[str, Any]]] = {}
    for r in reviews:
        by_session.setdefault(r.get("session_id"), []).append(r)
    return [ClinicianSessionView(**s, reviews=by_session.get(s["session_id"], [])) for s in summaries]

@app.get("/api/clinician/sessions", response_model=List[ClinicianSessionView])
async def list_clinician_queue(_: str = Depends(require_clinician)):
    summaries, reviews = await asyncio.to_thread(
        lambda: (SERVER_SESSIONS.list_summaries(), SERVER_SESSIONS.list_reviews())
    )
    sessions = _clinician_views(summaries, reviews)

    risk_rank = {"urgent": 0, "review": 1, "none": 2}
    sev_rank = {"severe": 0, "moderate": 1, "low": 2}

    sessions.sort(
        key=lambda s: (
            -1 if s.immediate_safety_risk else 0,
            min([risk_rank.get(f.safety_risk, 2) for f in s.ranked_flags], default=2),
            min([sev_rank.get(f.symptom_severity, 2) for f in s.ranked_flags], default=2)
        )
    )
    return sessions

@app.get("/api/clinician/sessions/{session_id}", response_model=ClinicianSessionView)
async def get_clinician_session(session_id: str, _: str = Depends(require_clinician)):
    sid = validate_session_id(session_id)
    summary = SERVER_SESSIONS.get_summary(sid)
    if summary is None:
        raise HTTPException(status_code=404, detail="No finalized session with that id.")
    return _clinician_views([summary], SERVER_SESSIONS.list_reviews(sid))[0]

@app.delete("/api/clinician/sessions/{session_id}")
async def delete_clinician_session(session_id: str, _: str = Depends(require_clinician)):
    """Erases a session everywhere: state, summary, reviews and recordings."""
    sid = validate_session_id(session_id)
    if not await asyncio.to_thread(delete_session, SERVER_SESSIONS, STORAGE_DIR, sid):
        raise HTTPException(status_code=404, detail="No stored data for that session.")
    return {"session_id": sid, "status": "deleted"}

@app.get("/api/audio/{filename}")
async def get_cached_tts_audio(filename: str):
    safe_filename = os.path.basename(filename)
    path = os.path.join(CACHE_DIR, safe_filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Cached audio clip not found.")

    media_type = "audio/wav" if safe_filename.endswith(".wav") else "audio/mpeg"
    return FileResponse(path, media_type=media_type)

@app.post("/api/clinician/review", response_model=ClinicianReviewRecord)
async def record_clinician_calibration(review: ClinicianReviewSubmission, _: str = Depends(require_clinician)):
    summary = SERVER_SESSIONS.get_summary(review.session_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="No finalized session with that id.")
    if not any(f.get("flag_id") == review.flag_id for f in summary.get("ranked_flags", [])):
        raise HTTPException(status_code=404, detail="That flag is not part of this session.")
    record = ClinicianReviewRecord(timestamp=utc_now_iso(), **review.model_dump())
    SERVER_SESSIONS.add_review(review.session_id, review.flag_id, record.model_dump())
    return record

@app.get("/api/clinician/reviews", response_model=List[ClinicianReviewRecord])
async def list_clinician_reviews(session_id: Optional[str] = None, _: str = Depends(require_clinician)):
    """Saved reviews, oldest first, for calibrating the evaluator. Filter with ?session_id=."""
    if session_id is not None:
        validate_session_id(session_id)
    return SERVER_SESSIONS.list_reviews(session_id)
