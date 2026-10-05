import os
import re
import json
import shutil
import subprocess
import asyncio
import logging
import tempfile
from datetime import datetime
from typing import Dict, Any, List

from fastapi import Depends, FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from app.prosody import analyze_audio_prosody
from app.auth import CLINICIAN_TOKEN, CLINICIAN_TOKEN_GENERATED, require_clinician
from app.schemas import IntakeSessionSummary, ClinicianReviewSubmission, ProsodyTelemetry
from app.asr import transcribe_turn
from app.crisis import assess_crisis
from app.interviewer import generate_next_intake_question
from app.evaluator import evaluate_intake_session
from app.tts import synthesize_voice_reply
from app.audio import normalize_to_pcm_wav, concat_pcm_wavs, frames_to_seconds
from app.session_store import SQLiteSessionStore

app = FastAPI(title="Clinical Voice Intake Platform")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("intake")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CACHE_DIR = os.path.join(tempfile.gettempdir(), "tts_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

STORAGE_DIR = os.path.join("storage", "sessions")
os.makedirs(STORAGE_DIR, exist_ok=True)
SESSIONS_LOG_PATH = "sessions_store.jsonl"
FEEDBACK_LOG_PATH = "training_data_log.jsonl"

# Session state lives in SQLite (storage/sessions.db) so it survives backend restarts.
# Reads return a copy, so handlers must write the updated state back before returning.
SERVER_SESSIONS = SQLiteSessionStore()

@app.on_event("startup")
async def _warn_if_clinician_token_is_generated():
    if CLINICIAN_TOKEN_GENERATED:
        print(
            f"\n[auth] CLINICIAN_TOKEN env var not set. Generated a token for this run:\n"
            f"       {CLINICIAN_TOKEN}\n"
            f"       Set CLINICIAN_TOKEN explicitly for anything beyond local testing.\n",
            flush=True,
        )

async def _safe_tts(text: str, language: str) -> str | None:
    try:
        path = await synthesize_voice_reply(text, language)
        log.info("TTS generated successfully for lang=%s: %s", language, path)
        return path
    except Exception:
        log.exception("TTS synthesis failed for language=%s; falling back to text-only", language)
        return None

def validate_session_id(sid: str) -> str:
    if not sid or not re.match(r"^SES-[A-Za-z0-9_-]{6,36}$", sid):
        raise HTTPException(status_code=400, detail="Invalid session identifier structure.")
    return sid

@app.get("/api/intake/greeting")
async def get_greeting_audio(language: str = "en"):
    prompts = {
        "en": "Hello. I'm here to listen. What has been weighing on your mind or causing you stress recently?",
        "hi": "नमस्ते। मैं आपको सुनने के लिए यहाँ हूँ। हाल ही में किस बात से आपको सबसे ज़्यादा तनाव या परेशानी महसूस हो रही है?",
        "ar": "مرحباً. أنا هنا للاستماع إليك. ما هي أكثر الأمور أو الضغوطات التي تثقل كاهلك مؤخراً؟",
        "fil": "Kumusta. Narito ako upang makinig. Ano ang mga bagay o pagbabago na nagdudulot sa iyo ng matinding stress o bigat kamakailan?",
    }
    text = prompts.get(language, prompts["en"])
    audio_path = await _safe_tts(text, language)
    if not audio_path:
        return {"audio_url": None, "text": text}
    return {
        "audio_url": f"http://localhost:8000/api/audio/{os.path.basename(audio_path)}",
        "text": text
    }

@app.post("/api/intake/turn")
async def handle_intake_turn(
    file: UploadFile = File(...),
    language: str = Form("en"),
    session_id: str = Form(...)
):
    sid = validate_session_id(session_id)
    session_dir = os.path.join(STORAGE_DIR, sid)
    os.makedirs(session_dir, exist_ok=True)

    if sid not in SERVER_SESSIONS:
        SERVER_SESSIONS[sid] = {
            "session_id": sid,
            "language": language,
            "history": [],
            "turn_records": [],
            "immediate_safety_risk": False,
            "cumulative_duration_s": 0.0,
            "cumulative_frames": 0,
            "current_state": "q1_affect",
            "state_retries": 0
        }

    session_state = SERVER_SESSIONS[sid]
    turn_idx = len(session_state["turn_records"])
    turn_file_path = os.path.join(session_dir, f"turn_{turn_idx:03d}.webm")
    turn_wav_path = os.path.join(session_dir, f"turn_{turn_idx:03d}.wav")

    with open(turn_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    have_transcript = False
    try:
        # Decode to uniform 16 kHz PCM first so ASR word times and the master recording share one timeline.
        try:
            turn_frames = await asyncio.to_thread(normalize_to_pcm_wav, turn_file_path, turn_wav_path)
        except subprocess.CalledProcessError as e:
            log.error("Could not decode turn audio for %s: %s", sid, (e.stderr or b"").decode(errors="replace").strip())
            raise HTTPException(status_code=400, detail="Could not decode the uploaded audio.")

        asr_res = await asyncio.to_thread(transcribe_turn, turn_wav_path, language)
        user_transcript = asr_res["text"]

        if not user_transcript:
            raise HTTPException(status_code=400, detail="No speech detected.")
        have_transcript = True

        # Deterministic Crisis Triage Check
        risk_level, emergency_resource = assess_crisis(user_transcript, language)

        if risk_level == "crisis":
            session_state["immediate_safety_risk"] = True
            session_state["history"].append({"role": "user", "content": user_transcript})
            # Keep the crisis statement in the recording so clinicians can hear it.
            _record_turn_audio(session_state, asr_res, turn_wav_path, turn_frames)

            spoken_script = emergency_resource["spoken_message"]
            audio_path = await _safe_tts(spoken_script, language)
            audio_url = f"http://localhost:8000/api/audio/{os.path.basename(audio_path)}" if audio_path else None
            SERVER_SESSIONS[sid] = session_state

            return {
                "session_id": sid,
                "user_transcript": user_transcript,
                "assistant_reply": spoken_script,
                "audio_url": audio_url,
                "session_complete": True,
                "immediate_safety_risk": True,
                "crisis_resource": emergency_resource,
                "tabs_focus": "crisis_halt"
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

        assistant_reply = turn_result["assistant_reply"]
        next_state = turn_result.get("next_state", "complete")

        # Repetition Guard Tracking
        if next_state != session_state["current_state"]:
            session_state["state_retries"] = 0
        else:
            session_state["state_retries"] = session_state.get("state_retries", 0) + 1

        session_state["current_state"] = next_state
        session_state["history"].append({"role": "assistant", "content": assistant_reply})

        # Dynamic synthesis preserves voice consistency across turns
        audio_path = await _safe_tts(assistant_reply, language)
        audio_url = f"http://localhost:8000/api/audio/{os.path.basename(audio_path)}" if audio_path else None

        _record_turn_audio(session_state, asr_res, turn_wav_path, turn_frames)
        SERVER_SESSIONS[sid] = session_state

        return {
            "session_id": sid,
            "user_transcript": user_transcript,
            "assistant_reply": assistant_reply,
            "audio_url": audio_url,
            "tabs_focus": session_state["current_state"],
            "session_complete": turn_result.get("session_complete", False),
            "immediate_safety_risk": session_state["immediate_safety_risk"]
        }

    except Exception as e:
        if not have_transcript:
            for path in (turn_file_path, turn_wav_path):
                if os.path.exists(path):
                    os.remove(path)
        raise e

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

@app.post("/api/intake/finalize", response_model=IntakeSessionSummary)
async def finalize_session(payload: dict):
    sid = validate_session_id(payload.get("session_id", ""))
    if sid not in SERVER_SESSIONS:
        raise HTTPException(status_code=404, detail="Session state not found on server.")

    session_state = SERVER_SESSIONS[sid]
    session_dir = os.path.join(STORAGE_DIR, sid)

    # Only turns that made it onto the timeline go into the master, in timeline order.
    turn_wavs = [
        os.path.join(session_dir, t["audio_file"])
        for t in session_state["turn_records"]
        if t.get("audio_file")
    ]
    master_path = os.path.join(session_dir, "master.wav")

    if turn_wavs:
        try:
            offsets = await asyncio.to_thread(concat_pcm_wavs, turn_wavs, master_path)
            expected = [t["frame_offset"] for t in session_state["turn_records"] if t.get("audio_file")]
            if offsets != expected:
                log.error("Master audio offsets %s do not match turn offsets %s for session %s", offsets, expected, sid)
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

    # Extract Acoustic Prosody Telemetry
    word_count = len(summary.transcript.split()) if summary.transcript else 0
    if os.path.exists(master_path):
        prosody_dict = await asyncio.to_thread(analyze_audio_prosody, master_path, word_count)
        summary.prosody = ProsodyTelemetry(**prosody_dict)

    with open(SESSIONS_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(summary.model_dump_json() + "\n")

    return summary

@app.get("/api/sessions/audio/{session_id}")
async def stream_session_audio(session_id: str, _: str = Depends(require_clinician)):
    sid = validate_session_id(session_id)
    wav_path = os.path.join(STORAGE_DIR, sid, "master.wav")
    if os.path.exists(wav_path):
        return FileResponse(wav_path, media_type="audio/wav")
    # Sessions finalized before PCM alignment only have the old MP3 master.
    mp3_path = os.path.join(STORAGE_DIR, sid, "master.mp3")
    if os.path.exists(mp3_path):
        return FileResponse(mp3_path, media_type="audio/mpeg")
    raise HTTPException(status_code=404, detail="Master audio recording not found.")

@app.get("/api/clinician/sessions", response_model=List[IntakeSessionSummary])
async def list_clinician_queue(_: str = Depends(require_clinician)):
    sessions = []
    if os.path.exists(SESSIONS_LOG_PATH):
        with open(SESSIONS_LOG_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sessions.append(IntakeSessionSummary(**json.loads(line)))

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

@app.get("/api/audio/{filename}")
async def get_cached_tts_audio(filename: str):
    safe_filename = os.path.basename(filename)
    path = os.path.join(CACHE_DIR, safe_filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Cached audio clip not found.")

    media_type = "audio/wav" if safe_filename.endswith(".wav") else "audio/mpeg"
    return FileResponse(path, media_type=media_type)

@app.post("/api/clinician/review")
async def record_clinician_calibration(review: ClinicianReviewSubmission, _: str = Depends(require_clinician)):
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        **review.model_dump()
    }
    with open(FEEDBACK_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "success", "message": "Clinical review recorded."}