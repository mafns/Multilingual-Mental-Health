import os
from typing import List, Dict, Any
from openai import OpenAI
import instructor
from pydantic import BaseModel, Field

client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=instructor.Mode.JSON
)

# Deterministic screening items mapped across 4 clinical domains
QUESTION_BANK = {
    "q1_affect": {
        "en": "Over the past two weeks, have you been bothered by feeling down, depressed, or hopeless?",
        "hi": "क्या पिछले दो हफ्तों में आप उदास, निराश या परेशान महसूस कर रहे हैं?",
        "ar": "خلال الأسبوعين الماضيين، هل شعرت بالإحباط أو الاكتئاب أو فقدان الأمل؟",
        "tl": "Nitong nakaraang dalawang linggo, nakaramdam ka ba ng labis na kalungkutan, kawalan ng pag-asa, o depresyon?"
    },
    "q2_anxiety": {
        "en": "Have you been feeling nervous, anxious, or on edge, or unable to stop worrying?",
        "hi": "क्या आपको घबराहट, बेचैनी या लगातार चिंता महसूस हो रही है जिसे आप रोक नहीं पा रहे?",
        "ar": "هل كنت تشعر بالتوتر أو القلق الشديد أو عدم القدرة على إيقاف القلق؟",
        "tl": "Madalas ka bang makaramdam ng matinding kaba, pagkabalisa, o hindi mapigilang pag-aalala?"
    },
    "q3_behavior": {
        "en": "Have you noticed changes in your sleep, appetite, or interest in things you usually enjoy?",
        "hi": "क्या आपकी नींद, भूख या पसंदीदा गतिविधियों में कोई बड़ा बदलाव आया है?",
        "ar": "هل لاحظت أي تغييرات في نومك، شهيتك، أو فقدان الاهتمام بالأشياء التي تستمتع بها عادة؟",
        "tl": "Napansin mo ba ang pagbabago sa iyong pagtulog, gana kumain, o kawalan ng gana sa mga bagay na dati mong kinahihiligan?"
    },
    "q4_somatics": {
        "en": "Have you experienced physical symptoms like unexplained tension, rapid heartbeat, or exhaustion?",
        "hi": "क्या आपने शरीर में भारीपन, दिल का तेजी से धड़कना या अत्यधिक थकान जैसे शारीरिक लक्षण महसूस किए हैं?",
        "ar": "هل واجهت أعراضاً جسدية مثل ضيق التنفس، تسارع ضربات القلب، أو التعب الشديد بدون سبب واضح؟",
        "tl": "Nakaranas ka ba ng paninikip ng dibdib, mabilis na tibok ng puso, o labis na pagkapagod nang walang malinaw na dahilan?"
    }
}

STATE_SEQUENCE = ["q1_affect", "q2_anxiety", "q3_behavior", "q4_somatics", "complete"]

class TurnAnalysis(BaseModel):
    is_sufficient: bool = Field(..., description="True if patient provided a meaningful response to the clinical focus area")
    empathic_acknowledgment: str = Field(..., description="A short, warm 1-sentence acknowledgment in the patient's language")
    probing_question: str = Field("", description="Follow-up question if response was evasive, ambiguous, or incomplete")

def _bank_lang(language: str) -> str:
    """Normalizes the canonical schema code ('fil') to Question Bank lookup key ('tl')."""
    return "tl" if language in ["fil", "tl"] else language

def generate_next_intake_question(
    history: List[dict],
    current_state: str,
    language: str
) -> Dict[str, Any]:
    
    if current_state not in STATE_SEQUENCE or current_state == "complete":
        return {
            "assistant_reply": "Thank you for completing this intake. Your responses have been documented for review.",
            "next_state": "complete",
            "use_static_audio": False,
            "session_complete": True
        }

    # Evaluate completeness of user's last response using Qwen 2.5 3B
    last_user_message = history[-1]["content"] if history else ""
    bank_key = _bank_lang(language)
    current_anchor_text = QUESTION_BANK[current_state].get(bank_key, QUESTION_BANK[current_state]["en"])

    prompt = f"""
You are conducting a clinical intake.
Focus Question: "{current_anchor_text}"
Patient's Spoken Response: "{last_user_message}"
Language Code: {language}

Task:
1. Determine if the patient answered the question (is_sufficient).
2. Write a brief, supportive 1-sentence acknowledgment (empathic_acknowledgment) in {language}.
3. If insufficient, write a gentle clarification question (probing_question) in {language}.
"""

    analysis = client.chat.completions.create(
        model="qwen2.5:3b",
        response_model=TurnAnalysis,
        temperature=0.0,
        max_tokens=80,  # Clamps output generation to ~150ms
        messages=[
            {"role": "system", "content": "You are a clinical intake assistant. Output strictly structured JSON."},
            {"role": "user", "content": prompt}
        ]
    )

    curr_idx = STATE_SEQUENCE.index(current_state)

    if analysis.is_sufficient:
        next_state = STATE_SEQUENCE[curr_idx + 1]
        
        if next_state == "complete":
            closing_statements = {
                "en": "Thank you for sharing. We have gathered enough information for your initial intake.",
                "hi": "अपनी बात साझा करने के लिए धन्यवाद। हमने प्रारंभिक समीक्षा के लिए आवश्यक जानकारी दर्ज कर ली है।",
                "ar": "شكراً لمشاركتك. لقد قمنا بتسجيل المعلومات الكافية للمراجعة الطبية الأولية.",
                "fil": "Salamat sa iyong pagbabahagi. Naitala na namin ang mga kailangang impormasyon para sa iyong pagsusuri."
            }
            reply = f"{analysis.empathic_acknowledgment} {closing_statements.get(language, closing_statements['en'])}"
            return {
                "assistant_reply": reply,
                "next_state": "complete",
                "use_static_audio": False,
                "session_complete": True
            }

        # Transition to next anchor question
        next_anchor_text = QUESTION_BANK[next_state].get(bank_key, QUESTION_BANK[next_state]["en"])
        combined_reply = f"{analysis.empathic_acknowledgment} {next_anchor_text}"
        
        # Audio assets are saved using the canonical 'fil' identifier
        static_audio_file = f"{next_state}_{language}.mp3"
        static_audio_path = os.path.join("assets/audio", static_audio_file)
        has_static_file = os.path.exists(static_audio_path)

        return {
            "assistant_reply": combined_reply,
            "next_state": next_state,
            "use_static_audio": has_static_file,
            "static_audio_file": static_audio_file if has_static_file else None,
            "session_complete": False
        }
    else:
        # Clarification probe (remains on current state)
        probe_reply = f"{analysis.empathic_acknowledgment} {analysis.probing_question}".strip()
        return {
            "assistant_reply": probe_reply,
            "next_state": current_state,
            "use_static_audio": False,
            "session_complete": False
        }