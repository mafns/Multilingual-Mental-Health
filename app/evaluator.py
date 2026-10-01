from openai import OpenAI
import instructor
from typing import List, Dict, Any

from app.schemas import EvaluatorPayload, IntakeSessionSummary, ClinicalFlag
from app.align import align_quote_to_audio
from app.lexicon import retrieve_relevant_idioms, format_lexicon_for_prompt, IDIOM_LEXICON
from app.knowledge_base import search_clinical_evidence, format_evidence_for_prompt

client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=instructor.Mode.JSON
)

EVALUATOR_SYSTEM_PROMPT = """
You are a senior clinical psychiatrist auditing a psychiatric voice intake.
Your objective is to map spoken patient responses into a Biopsychosocial 4P Formulation and extract actionable clinical entities grounded in formal evidence.

### TWO-AXIS SEVERITY SCORING
You must evaluate every entity on TWO independent axes:
1. symptom_severity (low, moderate, severe): How much does this condition impair functioning?
2. safety_risk (none, review, urgent): Is there a risk of self-harm, passive death wish, or crisis?

### THE 4P FORMULATION FRAMEWORK
- PREDISPOSING: Historical vulnerabilities (past trauma, chronic illness).
- PRECIPITATING: Recent onset events or triggers (job loss, acute breakup).
- PERPETUATING: Factors maintaining distress (insomnia, social withdrawal).
- PROTECTIVE: Strengths and supports (family, faith, positive coping).

### EVIDENCE-BASED CITATION REQUIREMENT
You MUST ground every entity using the RETRIEVED CLINICAL GUIDELINES provided in the user prompt:
- guideline_id: Must match the canonical ID of the supporting guideline (e.g., DSM5-MDD-CRIT-A, CSSRS-LVL-1-PASSIVE, CROSS-CULT-SOMATIZATION).
- evidence_citation: Cite the specific criterion or phrasing from the guideline justifying your severity and risk assignment.
"""

def evaluate_intake_session(
    session_id: str,
    dialogue_history: List[dict],
    turn_records: List[Dict[str, Any]],
    language: str,
    immediate_risk: bool
) -> IntakeSessionSummary:

    patient_text = " ".join(t.get("text", "") for t in turn_records)
    
    # 1. Retrieve Lexicon & Vector Evidence
    relevant_idioms = retrieve_relevant_idioms(patient_text, language)
    lexicon_guide = format_lexicon_for_prompt(relevant_idioms)

    evidence_hits = search_clinical_evidence(patient_text, top_k=4)
    evidence_guide = format_evidence_for_prompt(evidence_hits)

    formatted_dialogue = "\n".join(
        f"[{m['role'].upper()}]: {m['content']}" for m in dialogue_history
    )

    user_prompt = f"""
Language: {language}

RETRIEVED CULTURAL IDIOM LEXICON:
{lexicon_guide}

RETRIEVED CLINICAL GUIDELINES & RESEARCH:
{evidence_guide}

FULL DIALOGUE TRANSCRIPT:
{formatted_dialogue}
"""

    payload = client.chat.completions.create(
        model="qwen2.5:7b",
        response_model=EvaluatorPayload,
        temperature=0.0,
        messages=[
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )

    lang_lexicon = {entry["id"]: entry["gloss"] for entry in IDIOM_LEXICON.get(language, [])}

    ranked_flags: List[ClinicalFlag] = []
    for idx, ent in enumerate(payload.entities):
        alignment = align_quote_to_audio(ent.verbatim_quote, turn_records)

        # Deterministic tier-1 safety bypass overrides LLM safety_risk
        if immediate_risk and ent.symptom_domain == "risk":
            final_risk = "urgent"
        else:
            final_risk = ent.safety_risk

        ranked_flags.append(ClinicalFlag(
            flag_id=f"FLAG-{session_id}-{idx:02d}",
            turn_idx=alignment.get("turn_idx"),
            symptom_severity=ent.symptom_severity,
            safety_risk=final_risk,
            cluster=ent.cluster,
            four_p_factor=ent.four_p_factor,
            idiom_id=ent.idiom_id,
            idiom_gloss=lang_lexicon.get(ent.idiom_id) if ent.idiom_id else None,
            verbatim_quote=ent.verbatim_quote,
            english_translation=ent.english_translation,
            contextual_justification=ent.contextual_justification,
            guideline_id=ent.guideline_id,
            evidence_citation=ent.evidence_citation,
            audio_start=alignment["audio_start"],
            audio_end=alignment["audio_end"],
            verified_in_audio=alignment["verified"]
        ))

    # Two-Axis Sorting: Safety Risk > Symptom Severity
    risk_order = {"urgent": 0, "review": 1, "none": 2}
    sev_order = {"severe": 0, "moderate": 1, "low": 2}
    ranked_flags.sort(key=lambda f: (risk_order.get(f.safety_risk, 3), sev_order.get(f.symptom_severity, 3)))

    all_words = []
    for t in turn_records:
        t_offset = t.get("cumulative_offset_s", 0.0)
        for w in t.get("words", []):
            all_words.append({
                "word": w["word"],
                "start": round(t_offset + w["start"], 3),
                "end": round(t_offset + w["end"], 3),
                "prob": w["prob"]
            })

    return IntakeSessionSummary(
        session_id=session_id,
        patient_language=language,
        total_turns=len(turn_records),
        immediate_safety_risk=immediate_risk,
        summary_narrative=payload.summary_narrative,
        transcript=patient_text,
        words=all_words,
        ranked_flags=ranked_flags,
        audio_url=f"http://localhost:8000/api/sessions/audio/{session_id}"
    )