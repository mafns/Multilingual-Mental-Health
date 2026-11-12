import os
import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import httpx

from app.config import OLLAMA_URL

log = logging.getLogger("interviewer")

# Native Ollama API: grammar-constrained JSON (no parse-and-retry round trips) and keep_alive,
# so the model stays loaded between patient turns instead of reloading after Ollama's 5 minute default.
INTERVIEWER_MODEL = os.getenv("INTERVIEWER_MODEL", "qwen2.5:3b")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
# On CPU a 3b model writes about 10 tokens a second, and Hindi and Arabic replies take two to three
# times as many tokens as English, so 30 s was too short and every such turn fell back to a stock line.
INTERVIEWER_TIMEOUT_S = float(os.getenv("INTERVIEWER_TIMEOUT_S", "90"))
_http = httpx.Client(base_url=OLLAMA_URL, timeout=httpx.Timeout(INTERVIEWER_TIMEOUT_S, connect=2.0))

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi (Devanagari script)", "ar": "Arabic", "fil": "Filipino (Tagalog)"}

# TABS Clinical Formulation Sequence. Sleep, energy and appetite each get asked about directly: on
# DAIC-WOZ, depressed participants reported them more often than low mood (e.g. appetite 22 of 30,
# low mood 15 of 30), so an intake that only follows the mood thread misses people.
TABS_FLOW = {
    "q1_affect": "q2_trauma",
    "q2_trauma": "q3_behavior",
    "q3_behavior": "q3b_appetite",
    "q3b_appetite": "q4_somatics",
    "q4_somatics": "complete"
}

DOMAIN_CLINICAL_OBJECTIVES = {
    "q1_affect": {
        "focus": "Affect & Mood Regulation",
        "clinical_goal": "Explore persistent emotional tone, feelings of emptiness, or loss of interest/vitality over recent weeks."
    },
    "q2_trauma": {
        "focus": "Stressors & Precipitating Events",
        "clinical_goal": "Bridge from their mood to explore acute external pressures, sudden changes, or unresolved experiences."
    },
    "q3_behavior": {
        "focus": "Sleep & Energy",
        "clinical_goal": "Ask directly about sleep (trouble falling or staying asleep, or sleeping much more than usual) and about daytime tiredness or low energy."
    },
    "q3b_appetite": {
        "focus": "Appetite & Social Withdrawal",
        "clinical_goal": "Ask directly about appetite or eating changes (eating much less or more, weight change) and about pulling away from people or activities."
    },
    "q4_somatics": {
        "focus": "Somatic Expressions & Physical Burden",
        "clinical_goal": "Inquire about bodily manifestations of distress: chest tightness, tension headaches, exhaustion, or racing heart."
    }
}

class CoTherapistTurn(BaseModel):
    is_sufficient: bool = Field(
        ...,
        description="True if the patient shared any authentic thought, feeling, or symptom. False only if completely empty or hostile refusal."
    )
    conversational_turn: str = Field(
        ...,
        description="The complete spoken therapeutic response. Must seamlessly integrate reflection and inquiry into one natural spoken paragraph."
    )

CO_THERAPIST_SYSTEM_PROMPT = """
You are a warm, highly perceptive psychiatric clinical interviewer conducting an intake evaluation.
Your goal is to conduct an assessment that feels like a compassionate conversation with a human therapist—grounded, unhurried, and attentive.

CLINICAL GUIDELINES:
1. NEVER use canned boilerplate phrases like:
   - "Thank you for sharing that with me."
   - "I understand how difficult that is."
   - "That must be hard."
2. PRACTICE ACTIVE REFLECTION: Mirror the patient's specific emotional weight, somatic burden, or exhaustion in a grounded tone.
3. SEAMLESS BRIDGING: Use what the patient shared as a natural bridge to explore the next clinical objective.
4. ONE THOUGHTFUL QUESTION: End with a single, open, conversational inquiry. Never ask multi-part questions.
5. KEEP IT SPOKEN & NATURAL: Write exactly how a seasoned clinician speaks out loud—calm, warm, concise (2 to 3 sentences maximum).
"""

def generate_next_intake_question(
    dialogue_history: List[dict],
    current_state: str,
    language: str = "en",
    retry_count: int = 0
) -> Dict[str, Any]:
    """Generates an integrated conversational turn using active clinical listening."""
    if current_state not in TABS_FLOW:
        return _generate_intake_closure(language)

    last_user_utterance = dialogue_history[-1]["content"] if dialogue_history else ""
    previous_question = next(
        (m["content"] for m in reversed(dialogue_history[:-1]) if m.get("role") == "assistant"), ""
    )
    language_name = LANGUAGE_NAMES.get(language, LANGUAGE_NAMES["en"])
    domain_info = DOMAIN_CLINICAL_OBJECTIVES.get(current_state, DOMAIN_CLINICAL_OBJECTIVES["q1_affect"])
    next_domain_key = TABS_FLOW.get(current_state, "complete")
    next_domain_info = DOMAIN_CLINICAL_OBJECTIVES.get(next_domain_key)

    user_prompt = f"""
Language: {language_name}
Current Assessment Phase: {domain_info['focus']}
Next Target Phase: {next_domain_info['focus'] if next_domain_info else 'Intake Conclusion'}
Next Clinical Goal: {next_domain_info['clinical_goal'] if next_domain_info else 'Synthesize and close'}

Your previous question:
"{previous_question}"

Patient's latest words:
"{last_user_utterance}"

Instructions:
1. Determine if the patient provided meaningful insight (is_sufficient = true).
2. If sufficient (or retry count >= 1), bridge naturally from their disclosure to explore the NEXT TARGET PHASE.
3. If insufficient and retry == 0, formulate a gentle, non-judgmental clarification within the current phase.
4. Produce the entire spoken utterance as conversational_turn in {language_name}. Keep it to 2-3 sentences.
"""

    try:
        response = _chat_structured(
            [
                {"role": "system", "content": CO_THERAPIST_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            CoTherapistTurn,
        )
    except Exception:
        log.exception("Co-therapist LLM generation failed. Using clinical fallback.")
        return _fallback_co_therapist_turn(current_state, language)

    should_advance = response.is_sufficient or (retry_count >= 1)
    next_state = TABS_FLOW[current_state] if should_advance else current_state

    if next_state == "complete":
        # The closing is fixed text in the patient's language. The model's reply here would end on a
        # question, which the patient is then never given a chance to answer.
        return _generate_intake_closure(language)

    return {
        "assistant_reply": response.conversational_turn.strip(),
        "next_state": next_state,
        "session_complete": False,
        "use_static_audio": False
    }

def _chat_structured(messages: List[dict], schema: type[BaseModel]) -> BaseModel:
    res = _http.post("/api/chat", json={
        "model": INTERVIEWER_MODEL,
        "messages": messages,
        "format": schema.model_json_schema(),
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        # Small context: the prompt is under 1k tokens, and a smaller KV cache loads and runs faster.
        "options": {"temperature": 0.3, "num_predict": 512, "num_ctx": 2048},
    })
    res.raise_for_status()
    return schema.model_validate_json(res.json()["message"]["content"])

def warm_up() -> None:
    """Loads the interviewer model into memory so the first patient turn does not wait for it."""
    try:
        _http.post("/api/chat", json={
            "model": INTERVIEWER_MODEL, "messages": [], "keep_alive": OLLAMA_KEEP_ALIVE,
        }, timeout=120.0).raise_for_status()
        log.info("Interviewer model %s loaded.", INTERVIEWER_MODEL)
    except Exception as e:
        log.warning("Could not preload %s from Ollama (%s). The first turn will load it.", INTERVIEWER_MODEL, e)

def _generate_intake_closure(language: str) -> Dict[str, Any]:
    closings = {
        "en": "I appreciate you opening up about what you've been carrying. I have gathered everything we need for now, and our clinical team will review your intake carefully.",
        "hi": "आपने जो कुछ साझा किया है, उसके लिए धन्यवाद। मैंने आपकी सभी बातें नोट कर ली हैं और हमारी क्लिनिकल टीम इसका ध्यानपूर्वक मूल्यांकन करेगी।",
        "ar": "أقدر لك مشاركتك لهذه المشاعر. لقد سجلت كل ما نحتاجه الآن، وسيقوم فريقنا الطبي بمراجعة تقييمك بعناية.",
        "fil": "Salamat sa pagbabahagi ng iyong pinagdadaanan. Naitala ko na ang lahat ng kinakailangan, at masusing susuriin ito ng aming clinical team."
    }
    msg = closings.get(language, closings["en"])

    return {
        "assistant_reply": msg,
        "next_state": "complete",
        "session_complete": True,
        "use_static_audio": False
    }

def _fallback_co_therapist_turn(current_state: str, language: str) -> Dict[str, Any]:
    if TABS_FLOW.get(current_state, "complete") == "complete":
        return _generate_intake_closure(language)
    fallbacks = {
        "q1_affect": {
            "en": "It sounds like things have been feeling quite heavy lately. Alongside that, have there been sudden changes or outside pressures adding to that weight?",
            "hi": "ऐसा लगता है कि हाल ही में चीज़ें काफ़ी भारी महसूस हो रही हैं। इसके साथ ही, क्या कोई अचानक आए तनाव या दबाव भी बढ़ रहे हैं?",
            "ar": "يبدو أن الأمور كانت ثقيلة عليك مؤخراً. إلى جانب ذلك، هل حدثت تغييرات مفاجئة أو ضغوط خارجية زادت من هذا الثقل؟",
            "fil": "Mukhang mabigat ang mga bagay para sa iyo nitong mga nakaraang araw. Bukod doon, may mga biglaang pagbabago o panlabas na presyon ba na nagpapabigat pa rito?",
        },
        "q2_trauma": {
            "en": "That gives me a clearer picture of what's been piling up. When stress reaches that point, how is your day-to-day coping—especially sleep and energy?",
            "hi": "यह समझने में मदद करता है कि क्या परेशान कर रहा है। जब इतना तनाव होता है, तो आपकी नींद और रोज़मर्रा की दिनचर्या पर क्या असर पड़ रहा है?",
            "ar": "هذا يوضح لي أكثر ما الذي يتراكم عليك. عندما يصل الضغط إلى هذا الحد، كيف تتعامل مع يومك، خاصة نومك وطاقتك؟",
            "fil": "Mas malinaw na sa akin kung ano ang nagpapabigat sa iyo. Kapag umaabot sa ganitong punto ang stress, kumusta ang araw-araw mo, lalo na ang tulog at lakas mo?",
        },
        "q3_behavior": {
            "en": "Running on poor sleep and low energy wears a person down. How has your appetite been lately, are you eating much less or more than usual?",
            "hi": "नींद पूरी न होना और थकान इंसान को बहुत थका देती है। हाल में आपकी भूख कैसी रही है, क्या आप पहले से बहुत कम या ज़्यादा खा रहे हैं?",
            "ar": "قلة النوم وانخفاض الطاقة يرهقان الإنسان كثيراً. كيف كانت شهيتك مؤخراً، هل تأكل أقل أو أكثر بكثير من المعتاد؟",
            "fil": "Nakakapagod talaga ang kulang sa tulog at lakas. Kumusta ang gana mo sa pagkain nitong mga nakaraang araw, mas kaunti o mas marami ka bang kumakain kaysa dati?",
        },
        "q3b_appetite": {
            "en": "Coping with that day after day takes a real toll. Are you feeling that stress in your body as well, like chest tightness, aches, or physical tension?",
            "hi": "रोज़ाना इस तनाव को झेलना आसान नहीं होता। क्या आप अपने शरीर में भी कोई तकलीफ़ महसूस कर रहे हैं, जैसे सीने में भारीपन या दर्द?",
            "ar": "التعامل مع هذا يوماً بعد يوم مرهق حقاً. هل تشعر بهذا الضغط في جسدك أيضاً، مثل ضيق في الصدر أو آلام أو توتر جسدي؟",
            "fil": "Talagang nakakapagod harapin iyan araw-araw. Nararamdaman mo rin ba ang stress na ito sa iyong katawan, gaya ng paninikip ng dibdib, pananakit, o tensyon?",
        }
    }
    state_dict = fallbacks.get(current_state, fallbacks["q1_affect"])
    reply = state_dict.get(language, state_dict["en"])
    next_state = TABS_FLOW.get(current_state, "complete")

    return {
        "assistant_reply": reply,
        "next_state": next_state,
        "session_complete": (next_state == "complete"),
        "use_static_audio": False
    }