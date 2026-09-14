from pydantic import BaseModel, Field
from typing import List, Optional, Literal

SeverityLevel = Literal["low", "moderate", "severe", "critical"]
TABSCluster = Literal["trauma_stressor", "affect_mood", "behavior_coping", "somatic"]

# --- Entity Extraction & Intake Schemas ---

class ClinicalEntity(BaseModel):
    verbatim_native_text: str = Field(..., description="Exact substring from original audio")
    english_translation: str = Field(..., description="English gloss of the phrase")
    four_p_factor: Literal["predisposing", "precipitating", "perpetuating", "protective"]
    symptom_domain: Literal["affective", "somatic", "functional", "risk", "resource"]
    severity: Literal["mild", "moderate", "severe"]

class ExtractionPayload(BaseModel):
    immediate_safety_risk: bool
    entities: List[ClinicalEntity]

class ProcessedEntity(ClinicalEntity):
    audio_start: float
    audio_end: float

class IntakeResponse(BaseModel):
    detected_language: str
    transcript: str
    immediate_safety_risk: bool
    entities: List[ProcessedEntity]

# --- Clinician Review & Training Feedback Schemas ---

class ClinicalFlag(BaseModel):
    flag_id: str = Field(..., description="Unique slug for the flag")
    severity: SeverityLevel
    cluster: TABSCluster
    verbatim_quote: str = Field(..., description="Exact words spoken by the patient")
    english_translation: str = Field(..., description="English gloss")
    contextual_justification: str = Field(..., description="Clinical justification evaluating context and tone")
    audio_start: float
    audio_end: float

class IntakeSessionSummary(BaseModel):
    session_id: str
    patient_language: str
    total_turns: int
    immediate_safety_risk: bool
    summary_narrative: str = Field(..., description="Brief clinical narrative for provider review")
    transcript: Optional[str] = Field(None, description="Full spoken transcript of all patient turns")
    ranked_flags: List[ClinicalFlag]
    audio_url: Optional[str] = None

class ClinicianReviewSubmission(BaseModel):
    flag_id: str
    is_warranted: bool
    revised_severity: Optional[SeverityLevel] = None
    clinician_notes: str