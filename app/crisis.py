import re
import unicodedata
from typing import Tuple, Optional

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
            res = CRISIS_RESOURCES.get(language, CRISIS_RESOURCES["en"])
            return "crisis", res

    # Tier 2 Check
    for phrase in TIER_2_CHECK_PHRASES:
        if phrase in padded:
            return "check", None

    return "safe", None