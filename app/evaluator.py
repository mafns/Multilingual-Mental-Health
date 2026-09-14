from openai import OpenAI
import instructor
from typing import List
import uuid

from app.schemas import IntakeSessionSummary, ClinicalFlag

client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=instructor.Mode.JSON
)

EVALUATOR_SYSTEM_PROMPT = """
You are a senior clinical psychologist and linguistic auditor evaluating a completed mental health intake interview.
Your job is to analyze the full conversation history, verify conversational tone, and produce ranked clinical flags.

CRITICAL DISAMBIGUATION RULES:
1. Pragmatic Disambiguation: Distinguish hyperbolic or casual idioms ("I'm dying of laughter", "work is killing me", "mar gaya yaar") from authentic distress. Do NOT flag colloquial figures of speech as critical/severe risks unless accompanied by genuine hopeless affect or behavioral collapse.
2. Severity Ranking:
   - CRITICAL: Active suicidal/homicidal ideation, explicit plan/intent, active psychosis, immediate self-harm.
   - SEVERE: Acute incapacitating panic, trauma flashbacks, severe sleep deprivation (>48h), complete functional withdrawal, high passive despair.
   - MODERATE: Persistent low mood, chronic worry, mild-to-moderate insomnia, fatigue, somatic tension where baseline functioning is strained but preserved.
   - LOW: Situational stress with intact coping mechanisms, normal emotional reactivity, temporary exhaustion.
3. Audio Interval Estimation: Provide realistic floating-point time intervals (audio_start and audio_end in seconds) for each flagged phrase relative to the session audio.
"""

def evaluate_intake_session(history: List[dict], language: str, immediate_risk: bool) -> IntakeSessionSummary:
    session_id = f"SES-{uuid.uuid4().hex[:8].upper()}"
    user_turns = [m["content"] for m in history if m["role"] == "user"]
    full_user_text = " ".join(user_turns)

    user_prompt = f"""
Patient Spoken Language: {language}
Immediate Deterministic Risk Detected: {immediate_risk}

Full Dialogue Transcript:
{full_user_text}

Analyze the patient's narrative across the TABS pillars (Trauma, Affect, Behavior, Somatics).
Extract warranted clinical flags, discard casual hyperbole, provide contextual justification for each flag, and rank their severity.
"""

    summary = client.chat.completions.create(
        model="qwen2.5:7b-instruct-q4_K_M",
        response_model=IntakeSessionSummary,
        temperature=0.0,
        messages=[
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )
    summary.session_id = session_id
    summary.patient_language = language
    summary.total_turns = len(user_turns)
    summary.transcript = full_user_text
    summary.immediate_safety_risk = immediate_risk or summary.immediate_safety_risk
    
    # Sort flags: critical > severe > moderate > low
    severity_order = {"critical": 0, "severe": 1, "moderate": 2, "low": 3}
    summary.ranked_flags.sort(key=lambda f: severity_order.get(f.severity, 4))
    
    return summary