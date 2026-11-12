from pydantic import BaseModel, Field
from typing import List, Optional, Literal

SymptomSeverityLevel = Literal["low", "moderate", "severe"]
SafetyRiskLevel = Literal["none", "review", "urgent"]
TABSCluster = Literal["trauma_stressor", "affect_mood", "behavior_coping", "somatic"]
CitationStatus = Literal["verified", "excerpt_substituted", "guideline_reassigned"]

class ProsodyMetrics(BaseModel):
    duration_s: float = 0.0
    speech_duration_s: float = 0.0
    pause_duration_s: float = 0.0
    pause_ratio: float = 0.0
    pause_to_speech_ratio: float = 0.0
    pause_count: int = 0
    mean_pause_s: float = 0.0
    longest_pause_s: float = 0.0
    word_count: int = 0
    words_per_minute: float = 0.0
    articulation_wpm: float = 0.0
    f0_mean_hz: float = 0.0
    f0_std_hz: float = 0.0
    f0_std_semitones: float = 0.0
    pitch_cov_percent: float = 0.0
    voiced_frames: int = 0
    flat_affect_detected: bool = False
    psychomotor_retardation_risk: bool = False
    clinical_insights: List[str] = []

class TurnProsody(ProsodyMetrics):
    turn_idx: int
    offset_s: float = 0.0

class ProsodyTelemetry(ProsodyMetrics):
    turns: List[TurnProsody] = []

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
    guideline_id: str = Field(..., min_length=1, description="Canonical ID of cited clinical guideline")
    evidence_citation: str = Field(..., min_length=1, description="Specific diagnostic criteria or literature excerpt validating this classification")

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
    guideline_id: str = Field(..., min_length=1)
    evidence_citation: str = Field(..., min_length=1)
    guideline_title: Optional[str] = None
    guideline_source: Optional[str] = None
    citation_status: CitationStatus = "verified"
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
    safety_review_required: bool = False
    summary_narrative: str
    transcript: str
    words: List[WordTimestamp] = []
    ranked_flags: List[ClinicalFlag]
    audio_url: Optional[str] = None
    prosody: Optional[ProsodyTelemetry] = None
    deployment_region: Optional[str] = None
    recording_consent: Optional[bool] = None
    ai_consent: Optional[bool] = None
    consent_version: Optional[str] = None

class ClinicianReviewSubmission(BaseModel):
    session_id: str
    flag_id: str
    is_warranted: bool
    revised_symptom_severity: Optional[SymptomSeverityLevel] = None
    revised_safety_risk: Optional[SafetyRiskLevel] = None
    clinician_notes: str
    reviewer_id: Optional[str] = "clinician_on_duty"
class ClinicianReviewRecord(ClinicianReviewSubmission):
    timestamp: str

class ClinicianSessionView(IntakeSessionSummary):
    """A finalized session as the clinician dashboard sees it, with its saved reviews."""
    finalized_at: Optional[str] = None
    reviews: List[ClinicianReviewRecord] = []

class IntakeFinalizeReceipt(BaseModel):
    """What the patient's browser gets back. The clinical summary is for clinicians only."""
    session_id: str
    status: Literal["finalized"] = "finalized"
