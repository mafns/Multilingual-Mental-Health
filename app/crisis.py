import re
import unicodedata
from typing import List, Tuple, Optional

# --- Localized Emergency Directives ---
CRISIS_RESOURCES = {
    "en": {
        "spoken_message": "I want to pause our conversation because your safety is what matters most right now. Please connect with a crisis counselor immediately. In the US, dial or text 988. Free, confidential help is available 24/7.",
        "helpline_name": "Suicide & Crisis Lifeline",
        "helpline_number": "988",
    },
    "hi": {
        "spoken_message": "मैं आपकी बात यहीं रोकना चाहता हूँ क्योंकि इस समय आपकी सुरक्षा सबसे ज़रूरी है। कृपया तुरंत सहायता हेल्पलाइन से संपर्क करें। भारत में राष्ट्रीय मानसिक स्वास्थ्य हेल्पलाइन टेली-मानस 14416 या 1800-891-4416 पर कॉल करें।",
        "helpline_name": "Tele-MANAS / Kiran Helpline",
        "helpline_number": "14416 / 1800-599-0019",
    },
    "ar": {
        "spoken_message": "أريد أن نتوقف هنا لأن سلامتك هي الأهم بالنسبة لنا الآن. يُرجى التواصل فوراً مع خط الدعم النفسي والطوارئ في منطقتك للحصول على مساعدة سرية وفورية.",
        "helpline_name": "National Mental Health Support Line",
        "helpline_number": "800-4673 (UAE) / Local Emergency Services",
    },
    "fil": {
        "spoken_message": "Nais kong itigil muna ang ating pag-uusap dahil ang iyong kaligtasan ang pinakamahalaga. Mangyaring kumontak agad sa National Center for Mental Health Crisis Hotline sa 1553.",
        "helpline_name": "NCMH Crisis Hotline",
        "helpline_number": "1553 / 0917-899-8727",
    }
}

def get_crisis_resource(language: str = "en") -> dict:
    return CRISIS_RESOURCES.get(language, CRISIS_RESOURCES["en"])

def normalize_text(text: str) -> str:
    """Normalize unicode, strip Arabic diacritics, and normalize letter variants."""
    text = unicodedata.normalize("NFKC", text).lower()
    # Strip Arabic harakat/tashkeel
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    # Normalize Arabic alif and yaa
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    return text

# Explicit intent: triggers scripted crisis protocol and immediate clinician alert
TIER_1_CRISIS_PHRASES = [
    # English
    "kill myself", "killing myself", "end my life", "commit suicide", 
    "want to die", "better off dead", "hang myself", "take all my pills", "shoot myself",
    
    # Hindi (Devanagari & Romanized Hinglish)
    "आत्महत्या", "खुदकुशी", "जान दे दूंगा", "जान दे दूंगी", "मरना चाहता हूँ", 
    "मरना चाहती हूँ", "अपनी जान ले", "जान देनी", "मरने का", "mar jana chahta", "mar jaana chahti",
    "jaan de dunga", "jaan de doongi", "khudkushi", "aatmahatya", "jaan deni",
    
    # Tagalog & Taglish
    "magpakamatay", "magpapakamatay", "nagpakamatay", "tapusin ko na ang buhay ko",
    "tapusin ang aking buhay", "gusto ko nang mamatay", "kitlin ang sariling buhay",
    
    # Arabic (Standard, Gulf, Egyptian)
    "انتحر", "الانتحار", "اقتل نفسي", "بنهي حياتي", "عايز اموت", "بدي اموت", 
    "ما ابي اعيش", "ما بدي عيش", "اريد الموت"
]

# Ambiguous distress: triggers clarification without abruptly shutting down the session
TIER_2_CHECK_PHRASES = [
    # English
    "can't go on", "tired of living", "wish i was never born", "everyone is better off without me",
    # Hindi
    "सब खत्म करना है", "जीने का मन नहीं", "sab khatam karna hai", "thak gaya hoon zindagi se",
    # Tagalog
    "pagod na ako mabuhay", "ayaw ko na sa mundo",
    # Arabic
    "تعبت من كل شي", "الحياه ما لها داعي"
]

def assess_crisis(raw_text: str, language: str = "en") -> Tuple[str, Optional[dict]]:
    """Evaluates text against safety criteria.
    Returns:
      ('crisis', resource_dict) -> Explicit acute suicidal risk.
      ('check', None)           -> Passive/ambiguous distress.
      ('safe', None)            -> Normal dialogue continuation.
    """
    if not raw_text:
        return "safe", None

    norm = normalize_text(raw_text)
    padded = f" {norm} "

    # Exception: Arabic idiom "dying of laughter" (بموت من الضحك)
    if "بموت" in norm and ("الضحك" in norm or "ضحك" in norm):
        return "safe", None

    # Tier 1 Check
    for phrase in TIER_1_CRISIS_PHRASES:
        if phrase in padded:
            return "crisis", get_crisis_resource(language)

    # Tier 2 Check
    for phrase in TIER_2_CHECK_PHRASES:
        if phrase in padded:
            return "check", None

    return "safe", None

# --- Tier-2 follow-up: one direct, gentle safety question (C-SSRS screener style) ---
# Asking directly about suicidal thoughts does not raise risk; it is how a clinician would follow up.
# Non-English wording needs native-speaker review before deployment.
SAFETY_CHECK_QUESTIONS = {
    "en": "Thank you for telling me that. It sounds like things have been really heavy for you. I'd like to check in on your safety: are you having any thoughts of ending your life or hurting yourself?",
    "hi": "मुझे यह बताने के लिए धन्यवाद। लगता है आप पर बहुत बोझ है। मैं आपकी सुरक्षा के बारे में पूछना चाहता हूँ: क्या आपके मन में अपनी जान लेने या खुद को नुकसान पहुँचाने के विचार आ रहे हैं?",
    "ar": "شكراً لأنك أخبرتني بذلك. يبدو أن الأمور ثقيلة عليك جداً. أود أن أطمئن على سلامتك: هل تراودك أي أفكار لإنهاء حياتك أو إيذاء نفسك؟",
    "fil": "Salamat sa pagsasabi mo niyan. Mukhang napakabigat ng pinagdadaanan mo. Gusto kong kumustahin ang kaligtasan mo: may mga naiisip ka bang tapusin ang iyong buhay o saktan ang iyong sarili?",
}

def get_safety_check_question(language: str = "en") -> str:
    return SAFETY_CHECK_QUESTIONS.get(language, SAFETY_CHECK_QUESTIONS["en"])

# Answers to the safety question. Any yes or hedge ("sometimes", "maybe") counts as yes:
# showing crisis resources to someone who did not need them costs far less than missing someone who did.
# English is always checked too, since patients code-switch.
_SAFETY_ANSWER_YES = {
    "en": ["yes", "yeah", "yea", "yep", "yup", "sometimes", "maybe", "kind of", "kinda", "sort of",
           "a little", "a bit", "i think so", "i guess", "often", "every day", "all the time"],
    "hi": ["हाँ", "हां", "हा", "जी हाँ", "कभी कभी", "कभी-कभी", "शायद", "थोड़ा", "अक्सर",
           "haan", "haa", "han ji", "ji haan", "kabhi kabhi", "shayad", "thoda", "aksar"],
    "ar": ["نعم", "ايوه", "ايوا", "اي", "ايه", "اكيد", "احيانا", "يمكن", "ربما", "شوي", "كثير", "دايما"],
    "fil": ["oo", "opo", "oho", "minsan", "siguro", "medyo", "madalas", "palagi", "lagi"],
}
_SAFETY_ANSWER_NO = {
    "en": ["no", "nope", "nah", "never", "not really", "not at all", "of course not", "i'm not", "i am not", "i would never"],
    "hi": ["नहीं", "नही", "कभी नहीं", "बिल्कुल नहीं", "nahi", "nahin", "nai", "kabhi nahi", "bilkul nahi"],
    "ar": ["لا", "ابدا", "مستحيل", "ولا", "مو", "مش"],
    "fil": ["hindi", "hinde", "wala", "hindi po", "wala po", "hinding hindi", "ayoko"],
}

def _answer_tokens(text: str) -> str:
    norm = normalize_text(text).replace("’", "'")
    # Drop punctuation but keep Devanagari vowel signs and apostrophes.
    norm = re.sub(r"[^\w\s'\u0900-\u097F-]", " ", norm)
    return f" {' '.join(norm.split())} "

def _has_marker(padded: str, markers: List[str]) -> bool:
    return any(f" {normalize_text(m)} " in padded for m in markers)

def classify_safety_answer(raw_text: str, language: str = "en") -> str:
    """Classifies the patient's answer to the safety question.
    Returns 'yes' (escalate to the crisis protocol), 'no' (clear denial) or 'unclear'.
    A yes or hedge wins over a denial in the same answer ("no... well, sometimes").
    """
    padded = _answer_tokens(raw_text or "")
    langs = ["en"] if language == "en" else [language, "en"]
    if any(_has_marker(padded, _SAFETY_ANSWER_YES.get(l, [])) for l in langs):
        return "yes"
    if any(_has_marker(padded, _SAFETY_ANSWER_NO.get(l, [])) for l in langs):
        return "no"
    return "unclear"

_OUTCOME_NOTES = {
    "pending": "The safety question was asked but the session ended before the patient answered.",
    "denied": "The patient was asked directly about thoughts of ending their life and said no. Their answer: \"{answer}\".",
    "unclear": "The patient was asked directly about thoughts of ending their life and the answer was not a clear yes or no. Their answer: \"{answer}\".",
    "escalated": "The patient was asked directly about thoughts of ending their life and answered yes or hedged. The crisis protocol was shown. Their answer: \"{answer}\".",
    "repeat": "A further passive-distress statement after the safety question had already been asked this session.",
}

def build_safety_flags(session_id: str, events: List[dict], turn_records: List[dict]) -> list:
    """Turns tier-2 screen hits into clinician flags, so they are never lost behind the LLM evaluator."""
    from app.schemas import ClinicalFlag

    flags = []
    for i, ev in enumerate(events):
        escalated = ev.get("outcome") == "escalated"
        turn = turn_records[ev["turn_idx"]] if ev["turn_idx"] < len(turn_records) else {}
        start = float(turn.get("cumulative_offset_s", 0.0))
        note = _OUTCOME_NOTES.get(ev.get("outcome"), "").format(answer=ev.get("answer", ""))
        flags.append(ClinicalFlag(
            flag_id=f"SAFETY-{session_id}-{i:02d}",
            turn_idx=ev["turn_idx"],
            symptom_severity="severe" if escalated else "moderate",
            safety_risk="urgent" if escalated else "review",
            cluster="affect_mood",
            four_p_factor="precipitating",
            verbatim_quote=ev["quote"],
            english_translation=ev["quote"],
            contextual_justification=(
                "Deterministic safety screen matched a passive or ambiguous distress phrase. " + note
            ).strip(),
            guideline_id="CSSRS-LVL-2-ACTIVE-NO-INTENT" if escalated else "CSSRS-LVL-1-PASSIVE",
            evidence_citation=(
                "C-SSRS screener: thoughts of wanting to end one's life are active ideation and need urgent assessment."
                if escalated else
                "C-SSRS screener: a wish to be dead or not alive anymore is passive ideation and needs clinician review."
            ),
            audio_start=start,
            audio_end=start + float(turn.get("duration_s", 0.0)),
            verified_in_audio=False,
        ))
    return flags
