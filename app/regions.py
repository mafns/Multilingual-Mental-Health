"""Deployment-region configuration and crisis resources.

Crisis numbers are bound to where the service is deployed, not to the language
the patient speaks: a Hindi speaker using a UAE deployment needs UAE numbers.
The region comes from the DEPLOYMENT_REGION env var (ISO 3166-1 alpha-2).

Every entry cites its source. `verified` is True only when the helpline number
was confirmed against a government or operator page on `checked_on`. Entries
with verified=False were confirmed only through secondary sources and must be
re-checked before a real deployment in that region. Re-verify all entries
periodically: helpline numbers change.
"""
import logging
import os
from typing import Dict, Optional

log = logging.getLogger("regions")

DEFAULT_REGION = "US"
FALLBACK_REGION = "INTL"

REGIONAL_CRISIS_RESOURCES: Dict[str, dict] = {
    "US": {
        "region_name": "United States",
        "helpline_name": "988 Suicide & Crisis Lifeline",
        "helpline_number": "988",
        "helpline_hours": "24/7, call or text",
        "emergency_number": "911",
        "sources": ["https://988lifeline.org/"],
        "checked_on": "2026-10-05",
        "verified": True,
        "notes": "Emergency number 911 is general knowledge; not re-checked against an official page.",
    },
    "IN": {
        "region_name": "India",
        "helpline_name": "Tele-MANAS (National Tele Mental Health Programme)",
        "helpline_number": "14416 / 1-800-891-4416",
        "helpline_hours": "24/7, toll-free",
        "emergency_number": "112",
        "sources": [
            "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2022057",
            "https://x.com/MoHFW_INDIA/status/1710914432883401058",
        ],
        "checked_on": "2026-10-05",
        "verified": True,
        "notes": (
            "Numbers confirmed in a PIB press release and the Ministry of Health's account; "
            "telemanas.mohfw.gov.in could not be fetched. Emergency number 112 (ERSS) not re-checked. "
            "The KIRAN helpline (1800-599-0019) previously listed here was removed because its "
            "current status could not be confirmed."
        ),
    },
    "AE": {
        "region_name": "United Arab Emirates",
        "helpline_name": "National Mental Health Support Line (800 HOPE)",
        "helpline_number": "800 4673",
        "helpline_hours": "24/7, call or WhatsApp, Arabic and English",
        "emergency_number": "999 (police) / 998 (ambulance)",
        "sources": [
            "https://www.emirates247.com/uae-guide/uae-mental-health-helplines-2026-numbers-to-call-in-dubai-abu-dhabi-and-across-the-emirates/6178",
            "https://www.khaleejtimes.com/lifestyle/mental-health/mental-health-hotlines-in-uae-residents-can-call-text-these-numbers-in-times-of-need",
        ],
        "checked_on": "2026-10-05",
        "verified": False,
        "notes": "Only news sources found; no official government page confirmed. Verify before deploying in the UAE.",
    },
    "PH": {
        "region_name": "Philippines",
        "helpline_name": "NCMH Crisis Hotline",
        "helpline_number": "1553 / 0917-899-8727 / 0966-351-4518 / 0919-057-1553",
        "helpline_hours": "24/7",
        "emergency_number": "911",
        "sources": [
            "https://pia.gov.ph/news/luzon/doh-mental-health-programs-crisis-hotlines-available-this-undas/",
            "https://doh.gov.ph/press-release/launch-of-the-NCMH-crisis-hotline/",
        ],
        "checked_on": "2026-10-05",
        "verified": True,
        "notes": (
            "Confirmed via the Philippine Information Agency. 1553 is toll-free from landlines; "
            "mobile carriers may charge. Emergency number 911 not re-checked."
        ),
    },
    FALLBACK_REGION: {
        "region_name": "International",
        "helpline_name": "Local emergency services (find a helpline at findahelpline.com)",
        "helpline_number": "",
        "helpline_hours": "",
        "emergency_number": "",
        "sources": ["https://findahelpline.com/"],
        "checked_on": "2026-10-05",
        "verified": False,
        "notes": "Used when DEPLOYMENT_REGION is not a supported code. Configure a real region before deploying.",
    },
}

# Spoken crisis scripts, in the patient's language, filled with the deployment
# region's resources. Translations need native-speaker clinical review.
_SPOKEN_WITH_NUMBER = {
    "en": "I want to pause our conversation because your safety is what matters most right now. Please contact {helpline_name} now at {helpline_number}. If you are in immediate danger, call {emergency_number}.",
    "hi": "मैं आपकी बात यहीं रोकना चाहता हूँ क्योंकि इस समय आपकी सुरक्षा सबसे ज़रूरी है। कृपया अभी {helpline_name} से {helpline_number} पर संपर्क करें। अगर आप तुरंत खतरे में हैं, तो {emergency_number} पर कॉल करें।",
    "ar": "أريد أن نتوقف هنا لأن سلامتك هي الأهم الآن. يُرجى التواصل فوراً مع {helpline_name} على الرقم {helpline_number}. إذا كنت في خطر مباشر، اتصل بالرقم {emergency_number}.",
    "fil": "Nais kong itigil muna ang ating pag-uusap dahil ang iyong kaligtasan ang pinakamahalaga ngayon. Mangyaring tumawag agad sa {helpline_name} sa {helpline_number}. Kung ikaw ay nasa agarang panganib, tumawag sa {emergency_number}.",
}

_SPOKEN_NO_NUMBER = {
    "en": "I want to pause our conversation because your safety is what matters most right now. Please contact your local emergency services or a crisis line in your area now.",
    "hi": "मैं आपकी बात यहीं रोकना चाहता हूँ क्योंकि इस समय आपकी सुरक्षा सबसे ज़रूरी है। कृपया अभी अपनी स्थानीय आपातकालीन सेवा या किसी संकट हेल्पलाइन से संपर्क करें।",
    "ar": "أريد أن نتوقف هنا لأن سلامتك هي الأهم الآن. يُرجى التواصل فوراً مع خدمات الطوارئ المحلية أو خط الدعم النفسي في منطقتك.",
    "fil": "Nais kong itigil muna ang ating pag-uusap dahil ang iyong kaligtasan ang pinakamahalaga ngayon. Mangyaring tumawag agad sa lokal na emergency services o crisis hotline sa inyong lugar.",
}


def normalize_region(code: Optional[str]) -> str:
    code = (code or "").strip().upper()
    if code in REGIONAL_CRISIS_RESOURCES:
        return code
    return FALLBACK_REGION


def get_deployment_region() -> str:
    """The configured deployment region, falling back to INTL for unknown codes."""
    raw = os.getenv("DEPLOYMENT_REGION", DEFAULT_REGION)
    region = normalize_region(raw)
    if region == FALLBACK_REGION and raw.strip().upper() != FALLBACK_REGION:
        log.warning("DEPLOYMENT_REGION=%r is not supported; using generic international crisis guidance.", raw)
    return region


def get_crisis_resource(language: str = "en", region: Optional[str] = None) -> dict:
    """Crisis resource for the deployment region, with the spoken script in the patient's language."""
    region = normalize_region(region) if region else get_deployment_region()
    entry = REGIONAL_CRISIS_RESOURCES[region]
    if entry["helpline_number"]:
        template = _SPOKEN_WITH_NUMBER.get(language, _SPOKEN_WITH_NUMBER["en"])
        spoken = template.format(**entry)
    else:
        spoken = _SPOKEN_NO_NUMBER.get(language, _SPOKEN_NO_NUMBER["en"])
    return {
        "region": region,
        "spoken_message": spoken,
        "helpline_name": entry["helpline_name"],
        "helpline_number": entry["helpline_number"],
        "helpline_hours": entry["helpline_hours"],
        "emergency_number": entry["emergency_number"],
        "sources": entry["sources"],
        "verified": entry["verified"],
    }
