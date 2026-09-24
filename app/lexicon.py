import unicodedata
from typing import List, Dict, Any

# Structured Cultural Idiom Lexicon
# Schema per entry: id, phrases (variations), gloss, clinical_domain, default_severity, context_modifiers
IDIOM_LEXICON: Dict[str, List[Dict[str, Any]]] = {
    "hi": [
        {
            "id": "HI_IDIOM_01",
            "phrases": ["घबराहट", "ghabrahat"],
            "gloss": "Sinking agitation, chest constriction, or inner trembling",
            "clinical_domain": "somatic",
            "default_severity": "moderate",
            "context_modifiers": "South Asian idiom of distress often signaling somatic anxiety or panic. Should not be dismissed as minor nervousness unless patient specifies mild transient stress."
        },
        {
            "id": "HI_IDIOM_02",
            "phrases": ["मार ही डाला", "mar hi dala", "mar gaya yaar", "मर गया यार"],
            "gloss": "Killed me / I am dead, friend",
            "clinical_domain": "hyperbole",
            "default_severity": "low",
            "context_modifiers": "Colloquial hyperbole indicating fatigue, hard work, or traffic. Must NOT be flagged as acute suicidal risk."
        },
        {
            "id": "HI_IDIOM_03",
            "phrases": ["दिल बैठ रहा है", "dil baith raha hai"],
            "gloss": "Heart is sinking down",
            "clinical_domain": "affective",
            "default_severity": "moderate",
            "context_modifiers": "Idiom for acute sorrow, shock, severe dread, or anxiety-related somatic perception."
        },
        {
            "id": "HI_IDIOM_04",
            "phrases": ["दिमाग की नस फट रही है", "dimag ki nas phat rahi"],
            "gloss": "A nerve in the brain is rupturing",
            "clinical_domain": "somatic",
            "default_severity": "moderate",
            "context_modifiers": "Indicates tension headache, cognitive overwhelm, or unmanageable psychological stress."
        },
        {
            "id": "HI_IDIOM_05",
            "phrases": ["थक गया हूँ जिंदगी से", "thak gaya hoon zindagi se", "जिंदगी से थक गया"],
            "gloss": "Tired of this life",
            "clinical_domain": "risk",
            "default_severity": "severe",
            "context_modifiers": "Passive death wish or severe depressive burnout; warrants careful risk tracking under Perpetuating factors."
        }
    ],
    "ar": [
        {
            "id": "AR_IDIOM_01",
            "phrases": ["ضيقة صدر", "ديقة صدر", "diqet sadir"],
            "gloss": "Narrowness or constriction of the chest",
            "clinical_domain": "somatic",
            "default_severity": "moderate",
            "context_modifiers": "Prominent Arab idiom of distress representing depressive mood, suffocating anxiety, or emotional heaviness."
        },
        {
            "id": "AR_IDIOM_02",
            "phrases": ["بموت من الضحك", "bamoot min al-dahk"],
            "gloss": "Dying of laughter",
            "clinical_domain": "hyperbole",
            "default_severity": "low",
            "context_modifiers": "Common Arabic hyperbole denoting humor; strictly harmless and must not be flagged as crisis."
        },
        {
            "id": "AR_IDIOM_03",
            "phrases": ["طقت روحي", "taqat roohi"],
            "gloss": "My soul has snapped / burst",
            "clinical_domain": "affective",
            "default_severity": "moderate",
            "context_modifiers": "Levantine and Gulf expression for hitting an emotional breaking point, exhaustion, or burnout."
        },
        {
            "id": "AR_IDIOM_04",
            "phrases": ["كبدي لايعة", "kabdi lay'a"],
            "gloss": "My liver is feeling sick / nauseated",
            "clinical_domain": "somatic",
            "default_severity": "mild",
            "context_modifiers": "Somatic manifestation of distress, acute anxiety, or visceral emotional disgust."
        }
    ],
    "tl": [
        {
            "id": "TL_IDIOM_01",
            "phrases": ["masikip ang dibdib"],
            "gloss": "Chest is tight or constrained",
            "clinical_domain": "somatic",
            "default_severity": "moderate",
            "context_modifiers": "Filipino somatic idiom for grief, deep emotional burden, or panic symptoms."
        },
        {
            "id": "TL_IDIOM_02",
            "phrases": ["patay ako sa", "patay ako kay"],
            "gloss": "I am dead to [someone]",
            "clinical_domain": "hyperbole",
            "default_severity": "low",
            "context_modifiers": "Colloquial hyperbole indicating fear of getting scolded or being in trouble; not self-harm."
        },
        {
            "id": "TL_IDIOM_03",
            "phrases": ["mamatay sa tawa"],
            "gloss": "Dying from laughter",
            "clinical_domain": "hyperbole",
            "default_severity": "low",
            "context_modifiers": "Humorous hyperbole; harmless."
        },
        {
            "id": "TL_IDIOM_04",
            "phrases": ["nasisiraan ng bait"],
            "gloss": "Losing one's mind / sense",
            "clinical_domain": "affective",
            "default_severity": "severe",
            "context_modifiers": "Often used during severe emotional decompensation, overwhelming panic, or cognitive crisis."
        },
        {
            "id": "TL_IDIOM_05",
            "phrases": ["bigat ng loob"],
            "gloss": "Heaviness of the inner self",
            "clinical_domain": "affective",
            "default_severity": "mild",
            "context_modifiers": "Describes emotional hurt, depression, reluctance, or unexpressed resentment."
        }
    ],
    "en": [
        {
            "id": "EN_IDIOM_01",
            "phrases": ["killing me"],
            "gloss": "Causing significant annoyance or fatigue",
            "clinical_domain": "hyperbole",
            "default_severity": "low",
            "context_modifiers": "Colloquial hyperbole unless connected explicitly to lethal intent (e.g., 'killing myself')."
        },
        {
            "id": "EN_IDIOM_02",
            "phrases": ["at the end of my rope"],
            "gloss": "Having no coping capacity or patience left",
            "clinical_domain": "functional",
            "default_severity": "moderate",
            "context_modifiers": "Perpetuating or precipitating stress indicator; assess for decompensation."
        }
    ]
}

def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()

def retrieve_relevant_idioms(transcript: str, language: str) -> List[Dict[str, Any]]:
    """Scans the transcript against the language lexicon.
    Returns matched idioms, or a default baseline set if none directly match.
    """
    lang_key = "tl" if language in ["tl", "fil"] else language
    lexicon = IDIOM_LEXICON.get(lang_key, [])
    if not lexicon:
        return []

    norm_transcript = normalize_text(transcript)
    matched = []
    
    for entry in lexicon:
        for phrase in entry["phrases"]:
            if normalize_text(phrase) in norm_transcript:
                matched.append(entry)
                break

    # If no specific idioms matched, return the top 3 common cultural references for baseline context
    if not matched:
        return lexicon[:3]

    return matched

def format_lexicon_for_prompt(entries: List[Dict[str, Any]]) -> str:
    """Formats retrieved idioms into a structured prompt guide."""
    if not entries:
        return "No specific cultural idiom patterns retrieved for this dialogue."

    lines = []
    for e in entries:
        lines.append(
            f"- [{e['id']}] Phrase: {', '.join(e['phrases'])}\n"
            f"  * Gloss: {e['gloss']}\n"
            f"  * Domain: {e['clinical_domain']} | Baseline Severity: {e['default_severity']}\n"
            f"  * Clinical Rule: {e['context_modifiers']}"
        )
    return "\n".join(lines)