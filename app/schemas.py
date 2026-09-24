from pydantic import BaseModel, Field
from typing import List, Optional, Literal

SymptomSeverityLevel = Literal["low", "moderate", "severe"]
SafetyRiskLevel = Literal["none", "review", "urgent"]
TABSCluster = Literal["trauma_stressor", "affect_mood", "behavior_coping", "somatic"]

class ExtractedClinicalEntity(BaseModel):
    verbatim_quote: str = Field(..., description="Exact substring spoken by the patient without modification")
    english_translation: str = Field(..., description="English gloss or semantic translation")
    cluster: TABSCluster
    four_p_factor: Literal["predisposing", "precipitating", "perpetuating", "protective"]
    symptom_domain: Literal["affective", "somatic", "functional", "risk", "resource"]
    symptom_severity: SymptomSeverityLevel = Field(..., description="Burden or impairment of the symptom itself")
    safety_risk: SafetyRiskLevel = Field(..., description="Independent assessment of harm or crisis potential")
    idiom_id: Optional[str] = Field(None, description="Matching lexicon ID if this stems from a cultural idiom")
    contextual_justification: str = Field(..., description="Linguistic assessment distinguishing true distress from hyperbole")

class EvaluatorPayload(BaseModel):
    summary_narrative: str = Field(..., description="Clinical synthesis of patient state")
    entities: List[ExtractedClinicalEntity]

class ClinicalFlag(BaseModel):
    flag_id: str
    turn_idx: Optional[int] = None
    symptom_severity: SymptomSeverityLevel
    safety_risk: SafetyRiskLevel
    cluster: TABSCluster
    four_p_factor: str
    idiom_id: Optional[str] = None
    idiom_gloss: Optional[str] = None
    verbatim_quote: str
    english_translation: str
    contextual_justification: str
    audio_start: float = 0.0
    audio_end: float = 0.0
    verified_in_audio: bool = False

class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    prob: float

class IntakeSessionSummary(BaseModel):
    session_id: str
    patient_language: str
    total_turns: int
    immediate_safety_risk: bool
    summary_narrative: str
    transcript: str
    words: List[WordTimestamp] = []
    ranked_flags: List[ClinicalFlag]
    audio_url: Optional[str] = None

class ClinicianReviewSubmission(BaseModel):
    session_id: str
    flag_id: str
    is_warranted: bool
    revised_symptom_severity: Optional[SymptomSeverityLevel] = None
    revised_safety_risk: Optional[SafetyRiskLevel] = None
    clinician_notes: str
    reviewer_id: Optional[str] = "clinician_on_duty"