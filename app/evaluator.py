import os
import logging
from types import SimpleNamespace
from typing import List, Dict, Any, Optional

import httpx
from openai import APIConnectionError, APITimeoutError
from pydantic import ValidationError

from app.schemas import EvaluatorPayload, ExtractedClinicalEntity, IntakeSessionSummary, ClinicalFlag
from app.align import align_quote_to_audio
from app.lexicon import retrieve_relevant_idioms, format_lexicon_for_prompt, normalize_text, IDIOM_LEXICON
from app.knowledge_base import search_clinical_evidence, format_evidence_for_prompt
from app.citations import ground_citation
from app.config import OLLAMA_URL, PUBLIC_API_URL

log = logging.getLogger("evaluator")

# Tried in order; if every model fails (e.g. Ollama is down) a rule-based summary is used instead.
EVALUATOR_MODELS = [
    m.strip() for m in os.getenv("EVALUATOR_MODELS", "qwen2.5:7b,qwen2.5:3b").split(",") if m.strip()
]

# Long interviews are evaluated in parts of about this many characters of dialogue. One call over a
# whole 20-minute interview often runs out of output room or time on small local models.
MAX_DIALOGUE_CHARS = int(os.getenv("EVALUATOR_MAX_DIALOGUE_CHARS", "6000"))
MAX_ENTITIES_PER_CALL = 8

# Ollama's OpenAI-compatible endpoint always runs with the server's default context (4096 tokens) and
# cannot be told otherwise per request. A non-English session's prompt (guidelines, idioms, transcript,
# schema) is already around 3,400 tokens, so the reply pushed it past 4096 and Ollama silently dropped
# the start of the prompt, instructions included. The native API takes num_ctx per request.
EVALUATOR_NUM_CTX = int(os.getenv("EVALUATOR_NUM_CTX", "8192"))
EVALUATOR_TIMEOUT_S = float(os.getenv("EVALUATOR_TIMEOUT_S", "900"))
EVALUATOR_ATTEMPTS = 2


class _OllamaStructuredChat:
    """Minimal stand-in for instructor's client.chat.completions.create, over Ollama's native chat API.

    The reply is constrained to the response model's JSON schema and validated; a reply that does not
    validate is retried once with the validation error, as instructor did.
    """

    def __init__(self, base_url: str):
        self._http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(EVALUATOR_TIMEOUT_S, connect=2.0))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, model: str, response_model, messages: List[dict], temperature: float = 0.0):
        messages = list(messages)
        for attempt in range(EVALUATOR_ATTEMPTS):
            try:
                res = self._http.post("/api/chat", json={
                    "model": model,
                    "messages": messages,
                    "format": response_model.model_json_schema(),
                    "stream": False,
                    "options": {"temperature": temperature, "num_ctx": EVALUATOR_NUM_CTX},
                })
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                raise APIConnectionError(request=exc.request) from exc
            res.raise_for_status()
            content = res.json()["message"]["content"]
            try:
                return response_model.model_validate_json(content)
            except ValidationError as exc:
                if attempt + 1 >= EVALUATOR_ATTEMPTS:
                    raise
                log.warning("Evaluator reply from %s did not validate; retrying once.", model)
                messages += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That JSON did not match the schema: {exc}. Reply again with corrected JSON only."},
                ]


client = _OllamaStructuredChat(OLLAMA_URL)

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
- guideline_id: Must be one of the ALLOWED guideline_id VALUES listed after the retrieved guidelines (e.g., DSM5-MDD-CRIT-A, CSSRS-LVL-1-PASSIVE, CROSS-CULT-SOMATIZATION). Never invent an ID.
- evidence_citation: Quote the specific criterion or phrasing from that guideline's RELEVANT TEXT, word for word, that justifies your severity and risk assignment.
Both fields are mandatory for every entity. Citations that do not match the guideline text are replaced automatically and marked for clinician attention.

### BREVITY
Report at most {max_entities} entities: the most clinically important ones, with safety risks first. If the same symptom comes up more than once, report it once. Keep every text field to one or two sentences.
""".format(max_entities=MAX_ENTITIES_PER_CALL)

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

    parts = _dialogue_parts(dialogue_history, MAX_DIALOGUE_CHARS)
    payloads: List[EvaluatorPayload] = []
    for n, part in enumerate(parts, 1):
        formatted_dialogue = "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in part)
        heading = "FULL DIALOGUE TRANSCRIPT" if len(parts) == 1 else f"DIALOGUE TRANSCRIPT, PART {n} OF {len(parts)}"
        user_prompt = f"""
Language: {language}

RETRIEVED CULTURAL IDIOM LEXICON:
{lexicon_guide}

RETRIEVED CLINICAL GUIDELINES & RESEARCH:
{evidence_guide}

{heading}:
{formatted_dialogue}
"""
        part_payload = _run_llm_evaluator(user_prompt)
        if part_payload is None:
            # A summary built from some parts only would hide whatever the missing part said
            payloads = []
            break
        payloads.append(part_payload)

    payload = _merge_payloads(payloads) if payloads else None
    if payload is None:
        log.warning("All evaluator models failed for session %s. Using rule-based summary.", session_id)
        payload = _rule_based_payload(turn_records, language, immediate_risk)

    lang_key = "tl" if language in ["tl", "fil"] else language
    lang_lexicon = {entry["id"]: entry["gloss"] for entry in IDIOM_LEXICON.get(lang_key, [])}

    ranked_flags: List[ClinicalFlag] = []
    for idx, ent in enumerate(payload.entities):
        alignment = align_quote_to_audio(ent.verbatim_quote, turn_records)

        # Deterministic tier-1 safety bypass overrides LLM safety_risk
        if immediate_risk and ent.symptom_domain == "risk":
            final_risk = "urgent"
        else:
            final_risk = ent.safety_risk

        citation = ground_citation(
            guideline_id=ent.guideline_id,
            evidence_citation=ent.evidence_citation,
            symptom_domain=ent.symptom_domain,
            safety_risk=final_risk,
            context=f"{ent.english_translation} {ent.contextual_justification}",
            evidence_hits=evidence_hits,
            search=lambda q: search_clinical_evidence(q, top_k=3),
        )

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
            **citation,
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
        audio_url=f"{PUBLIC_API_URL}/api/sessions/audio/{session_id}"
    )


def _dialogue_parts(dialogue: List[dict], max_chars: int) -> List[List[dict]]:
    """Splits the dialogue into parts of roughly max_chars, only ever before an interviewer
    message, so each answer stays with the question it answers."""
    parts: List[List[dict]] = [[]]
    size = 0
    for m in dialogue:
        length = len(m.get("content", ""))
        if parts[-1] and size + length > max_chars and m.get("role") != "user":
            parts.append([])
            size = 0
        parts[-1].append(m)
        size += length
    return parts


def _merge_payloads(payloads: List[EvaluatorPayload]) -> EvaluatorPayload:
    if len(payloads) == 1:
        return payloads[0]
    entities: List[ExtractedClinicalEntity] = []
    seen = set()
    for p in payloads:
        for ent in p.entities:
            key = (normalize_text(ent.verbatim_quote), ent.symptom_domain)
            if key not in seen:
                seen.add(key)
                entities.append(ent)
    narrative = " ".join(f"(Part {n} of {len(payloads)}) {p.summary_narrative}" for n, p in enumerate(payloads, 1))
    return EvaluatorPayload(summary_narrative=narrative, entities=entities)


def _run_llm_evaluator(user_prompt: str) -> Optional[EvaluatorPayload]:
    for model in EVALUATOR_MODELS:
        try:
            return client.chat.completions.create(
                model=model,
                response_model=EvaluatorPayload,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ]
            )
        except Exception as exc:
            log.exception("Evaluator model %s failed.", model)
            if _is_connection_error(exc):
                # Every model is served by the same Ollama host; no point trying the others.
                break
    return None


def _is_connection_error(exc: BaseException) -> bool:
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (APIConnectionError, APITimeoutError)):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


# Lexicon clinical_domain -> (symptom_domain, TABS cluster, guideline_id)
_DOMAIN_MAP = {
    "somatic": ("somatic", "somatic", "CROSS-CULT-SOMATIZATION"),
    "affective": ("affective", "affect_mood", "DSM5-MDD-CRIT-A"),
    "functional": ("functional", "behavior_coping", "APA-SEV-IMPAIRMENT"),
    "risk": ("risk", "affect_mood", "CSSRS-LVL-1-PASSIVE"),
}

# Minimal English keyword cues, used only when no LLM is reachable.
_KEYWORD_CUES = [
    (["want to die", "kill myself", "end my life", "no reason to live", "better off dead"],
     "risk", "affect_mood", "severe", "review", "CSSRS-LVL-1-PASSIVE"),
    (["hopeless", "empty", "worthless", "depressed", "no interest"],
     "affective", "affect_mood", "moderate", "none", "DSM5-MDD-CRIT-A"),
    (["can't sleep", "cannot sleep", "insomnia", "not eating", "no appetite", "stay in bed"],
     "functional", "behavior_coping", "moderate", "none", "DSM5-MDD-FUNCTIONAL"),
    (["panic", "racing heart", "chest is tight", "chest tight", "can't breathe"],
     "somatic", "somatic", "moderate", "none", "DSM5-PANIC-ATTACK"),
    (["anxious", "worried", "constant worry"],
     "affective", "affect_mood", "moderate", "none", "DSM5-GAD-CRIT"),
]


def _rule_based_payload(
    turn_records: List[Dict[str, Any]],
    language: str,
    immediate_risk: bool
) -> EvaluatorPayload:
    """Deterministic summary from lexicon and keyword matches when no LLM is available."""
    patient_text = " ".join(t.get("text", "") for t in turn_records)
    norm_text = normalize_text(patient_text)
    lang_key = "tl" if language in ["tl", "fil"] else language
    note = "Automated rule-based match; LLM evaluator unavailable. Requires clinician review."

    entities: List[ExtractedClinicalEntity] = []
    for entry in IDIOM_LEXICON.get(lang_key, []):
        mapping = _DOMAIN_MAP.get(entry["clinical_domain"])
        if mapping is None:  # hyperbole entries are not distress signals
            continue
        phrase = next((p for p in entry["phrases"] if normalize_text(p) in norm_text), None)
        if phrase is None:
            continue
        symptom_domain, cluster, guideline_id = mapping
        severity = entry["default_severity"] if entry["default_severity"] in ("low", "moderate", "severe") else "low"
        entities.append(ExtractedClinicalEntity(
            verbatim_quote=phrase,
            english_translation=entry["gloss"],
            cluster=cluster,
            four_p_factor="perpetuating",
            symptom_domain=symptom_domain,
            symptom_severity=severity,
            safety_risk="review" if symptom_domain == "risk" else "none",
            idiom_id=entry["id"],
            contextual_justification=f"{entry['context_modifiers']} {note}",
            guideline_id=guideline_id,
            evidence_citation=note
        ))

    for phrases, symptom_domain, cluster, severity, risk, guideline_id in _KEYWORD_CUES:
        phrase = next((p for p in phrases if p in norm_text), None)
        if phrase is None:
            continue
        entities.append(ExtractedClinicalEntity(
            verbatim_quote=phrase,
            english_translation=phrase,
            cluster=cluster,
            four_p_factor="perpetuating",
            symptom_domain=symptom_domain,
            symptom_severity=severity,
            safety_risk=risk,
            contextual_justification=f"Keyword cue detected in patient speech. {note}",
            guideline_id=guideline_id,
            evidence_citation=note
        ))

    if immediate_risk and not any(e.symptom_domain == "risk" for e in entities):
        entities.append(ExtractedClinicalEntity(
            verbatim_quote="",
            english_translation="Crisis language detected by the safety screen during the intake.",
            cluster="affect_mood",
            four_p_factor="precipitating",
            symptom_domain="risk",
            symptom_severity="severe",
            safety_risk="urgent",
            contextual_justification=f"Tier-1 safety screen triggered during the session. {note}",
            guideline_id="CSSRS-LVL-1-PASSIVE",
            evidence_citation=note
        ))

    narrative = (
        f"Automated fallback summary: the clinical language model was unavailable, so this intake "
        f"({len(turn_records)} patient turns, language: {language}) was screened with rule-based "
        f"lexicon and keyword matching only. {len(entities)} potential indicator(s) were found. "
    )
    if immediate_risk:
        narrative += "The safety screen flagged immediate risk during the session. "
    narrative += "Full clinician review of the transcript and audio is required."

    return EvaluatorPayload(summary_narrative=narrative, entities=entities)
