from openai import OpenAI
import instructor
from pydantic import BaseModel, Field
from typing import List, Literal

client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=instructor.Mode.JSON
)

class DialogueTurn(BaseModel):
    empathic_acknowledgment: str = Field(..., description="1-sentence warm, human acknowledgment of what was shared.")
    next_question: str = Field(..., description="An open-ended question probing an unaddressed TABS domain.")
    current_tabs_focus: Literal["trauma_stressor", "affect_mood", "behavior_coping", "somatic", "wrap_up"]
    session_complete: bool = Field(..., description="Set to true once all 4 TABS domains have been adequately explored, or if acute risk requires triage.")

INTERVIEWER_SYSTEM_PROMPT = """
You are an empathetic, culturally attuned clinical intake interviewer conducting a dynamic wellness check.
Your goal is to guide the user naturally through the TABS framework without sounding robotic or checklist-driven:
- T (Trauma / Stressors): Recent life changes, work, family, distressing events.
- A (Affect / Mood): Low mood, panic, numbness, emotional overwhelm.
- B (Behavior / Coping): Sleep disruptions, isolation, routines, coping mechanisms.
- S (Somatic Symptoms): Headaches, chest pressure, fatigue, physical stress signals.

RULES:
1. Always converse strictly in the patient's selected language ({language}).
2. Begin every response with a concise, genuine, non-judgmental acknowledgment.
3. Ask only ONE natural question at a time.
4. If the user expresses active suicidal intent or extreme acute danger, immediately express supportive concern and set session_complete=true.
"""

def generate_next_intake_question(history: List[dict], language: str) -> DialogueTurn:
    return client.chat.completions.create(
        model="qwen2.5:7b-instruct-q4_K_M",
        response_model=DialogueTurn,
        temperature=0.4,
        messages=[
            {"role": "system", "content": INTERVIEWER_SYSTEM_PROMPT.format(language=language)},
            *history
        ]
    )
