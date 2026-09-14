from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import instructor
from openai import OpenAI
import shutil
import os
import glob
import subprocess
import json
from datetime import datetime
from typing import List, Dict, Optional

from app.schemas import (
    ExtractionPayload,
    IntakeResponse,
    ProcessedEntity,
    ClinicianReviewSubmission,
    IntakeSessionSummary
)
from app.asr import transcribe_with_timestamps
from app.crisis import evaluate_crisis_rules
from app.interviewer import generate_next_intake_question
from app.evaluator import evaluate_intake_session
from app.tts import synthesize_voice_reply

app = FastAPI(title="Clinical Voice Intake API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=instructor.Mode.JSON
)

STORAGE_DIR = "storage/sessions"
os.makedirs(STORAGE_DIR, exist_ok=True)

FEEDBACK_LOG_PATH = "training_data_log.jsonl"
SESSIONS_LOG_PATH = "sessions_store.jsonl"

ACTIVE_SESSIONS: Dict[str, IntakeSessionSummary] = {}

def load_persisted_sessions():
    if os.path.exists(SESSIONS_LOG_PATH):
        with open(SESSIONS_LOG_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    session = IntakeSessionSummary(**data)
                    ACTIVE_SESSIONS[session.session_id] = session

load_persisted_sessions()

def map_timestamps(entities, words):
    aligned = []
    for ent in entities:
        tokens = ent.verbatim_native_text.split()
        start_time, end_time = 0.0, 0.0
        if tokens:
            lead = tokens[0].lower()
            for idx, w in enumerate(words):
                if lead in w["word"].lower():
                    end_idx = min(idx + len(tokens) - 1, len(words) - 1)
                    start_time = w["start"]
                    end_time = words[end_idx]["end"]
                    break
        aligned.append(ProcessedEntity(**ent.model_dump(), audio_start=start_time, audio_end=end_time))
    return aligned

@app.post("/api/intake/turn")
async def process_conversation_turn(
    file: UploadFile = File(...),
    language: str = Form(...),
    history: str = Form(...),
    session_id: Optional[str] = Form(None)
):
    # Store turn audio inside session directory
    sid = session_id or f"SES-TEMP"
    session_audio_dir = os.path.join(STORAGE_DIR, sid)
    os.makedirs(session_audio_dir, exist_ok=True)

    turn_count = len(glob.glob(f"{session_audio_dir}/turn_*.webm"))
    turn_file_path = os.path.join(session_audio_dir, f"turn_{turn_count:03d}.webm")

    with open(turn_file_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    try:
        user_transcript, words, detected_lang = transcribe_with_timestamps(turn_file_path)
        if not user_transcript:
            raise HTTPException(status_code=400, detail="No speech detected.")

        parsed_history = json.loads(history) if history else []
        parsed_history.append({"role": "user", "content": user_transcript})

        dialogue = generate_next_intake_question(parsed_history, language=language)
        assistant_reply = f"{dialogue.empathic_acknowledgment} {dialogue.next_question}".strip()

        audio_path = await synthesize_voice_reply(assistant_reply, language)
        audio_filename = os.path.basename(audio_path)

        hard_crisis = evaluate_crisis_rules(user_transcript)

        return {
            "session_id": sid,
            "user_transcript": user_transcript,
            "assistant_reply": assistant_reply,
            "audio_url": f"http://localhost:8000/api/audio/{audio_filename}",
            "tabs_focus": dialogue.current_tabs_focus,
            "session_complete": dialogue.session_complete or hard_crisis,
            "immediate_safety_risk": hard_crisis,
            "updated_history": [
                *parsed_history,
                {"role": "assistant", "content": assistant_reply}
            ]
        }
    except Exception as e:
        if os.path.exists(turn_file_path):
            os.remove(turn_file_path)
        raise e

@app.post("/api/intake/finalize", response_model=IntakeSessionSummary)
async def finalize_intake_session(payload: dict = Body(...)):
    history = payload.get("history", [])
    language = payload.get("language", "en")
    immediate_risk = payload.get("immediate_safety_risk", False)
    incoming_sid = payload.get("session_id")

    if not history:
        raise HTTPException(status_code=400, detail="Cannot finalize empty session.")

    summary = evaluate_intake_session(history, language, immediate_risk)

    # Rename temp session dir if needed
    sid = summary.session_id
    if incoming_sid and os.path.exists(os.path.join(STORAGE_DIR, incoming_sid)):
        target_dir = os.path.join(STORAGE_DIR, sid)
        os.rename(os.path.join(STORAGE_DIR, incoming_sid), target_dir)
    else:
        target_dir = os.path.join(STORAGE_DIR, sid)

    # Concatenate all patient turn chunks into a master audio recording
    turn_files = sorted(glob.glob(f"{target_dir}/turn_*.webm"))
    master_audio_path = os.path.join(target_dir, "master.mp3")

    if turn_files:
        concat_list_path = os.path.join(target_dir, "concat.txt")
        with open(concat_list_path, "w") as f:
            for tf in turn_files:
                f.write(f"file '{os.path.abspath(tf)}'\n")

        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list_path, "-c:a", "libmp3lame", master_audio_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        if os.path.exists(master_audio_path):
            summary.audio_url = f"http://localhost:8000/api/sessions/audio/{sid}"

    ACTIVE_SESSIONS[summary.session_id] = summary
    with open(SESSIONS_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(summary.model_dump_json() + "\n")

    return summary

@app.get("/api/sessions/audio/{session_id}")
async def get_session_audio(session_id: str):
    master_path = os.path.join(STORAGE_DIR, session_id, "master.mp3")
    if not os.path.exists(master_path):
        raise HTTPException(status_code=404, detail="Session audio not found")
    return FileResponse(master_path, media_type="audio/mpeg")

@app.get("/api/clinician/sessions", response_model=List[IntakeSessionSummary])
async def get_clinician_queue():
    severity_order = {"critical": 0, "severe": 1, "moderate": 2, "low": 3}
    sessions = list(ACTIVE_SESSIONS.values())
    
    def sort_key(s: IntakeSessionSummary):
        if s.immediate_safety_risk:
            return -1
        if not s.ranked_flags:
            return 99
        return min(severity_order.get(f.severity, 4) for f in s.ranked_flags)

    sessions.sort(key=sort_key)
    return sessions

@app.get("/api/audio/{filename}")
async def get_audio_file(filename: str):
    file_path = f"/tmp/tts_cache/{filename}"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(file_path, media_type="audio/mpeg")

@app.post("/api/clinician/review")
async def submit_clinician_review(review: ClinicianReviewSubmission):
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        **review.model_dump()
    }
    with open(FEEDBACK_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "success", "message": "Clinical feedback captured for model calibration"}
