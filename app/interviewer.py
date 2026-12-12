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

# The fixed opening line, spoken before the first patient turn. It is the question behind q1_affect.
GREETINGS = {
    "en": "Hello. I'm here to listen. What has been weighing on your mind or causing you stress recently?",
    "hi": "नमस्ते। मैं आपको सुनने के लिए यहाँ हूँ। हाल ही में किस बात से आपको सबसे ज़्यादा तनाव या परेशानी महसूस हो रही है?",
    "ar": "مرحباً. أنا هنا للاستماع إليك. ما هي أكثر الأمور أو الضغوطات التي تثقل كاهلك مؤخراً؟",
    "fil": "Kumusta. Narito ako upang makinig. Ano ang mga bagay o pagbabago na nagdudulot sa iyo ng matinding stress o bigat kamakailan?",
}

# Interview flow. Each state is the topic of the question the patient is answering; the model reads
# their answer and asks about the next topic. The greeting (fixed text in app/main.py) asks what has
# been weighing on them, so q1_affect is that opening.
#
# After the opening, the interview covers each PHQ-8 symptom with its own question. On DAIC-WOZ,
# depressed participants reported sleep, tiredness and appetite more often than low mood (appetite
# 22 of 30, low mood 15 of 30), and the two PHQ-2 items (low mood, loss of interest) alone caught
# 40 of 42 positives, so none of these is left to come up by chance.
#
# The goals below say what to find out, not what to say: the model words each question itself, in
# the patient's language, tied to what they just said. Only the opening, the closing and the
# fallbacks used when the model fails are fixed text.
TABS_FLOW = {
    "q1_affect": "q1b_mood",
    "q1b_mood": "q1c_interest",
    "q1c_interest": "q3_behavior",
    "q3_behavior": "q3a_energy",
    "q3a_energy": "q3b_appetite",
    "q3b_appetite": "q3c_self_worth",
    "q3c_self_worth": "q3d_concentration",
    "q3d_concentration": "q4_somatics",
    "q4_somatics": "complete",
    # No longer reached: the opening already asks about stressors. Kept so a session saved before
    # this flow existed carries on instead of ending early.
    "q2_trauma": "q3_behavior",
}

DOMAIN_CLINICAL_OBJECTIVES = {
    "q1_affect": {
        "focus": "Opening: What Has Been Weighing on Them",
        "clinical_goal": "Learn what has been causing them stress or weighing on their mind recently."
    },
    "q1b_mood": {
        "focus": "Low Mood & Hopelessness",
        "clinical_goal": "Find out how often over the last two weeks they have felt down, low, depressed or hopeless about things getting better."
    },
    "q1c_interest": {
        "focus": "Loss of Interest or Pleasure",
        "clinical_goal": "Find out whether they still enjoy or feel drawn to things they used to like (hobbies, time with people), or whether that interest has faded."
    },
    "q3_behavior": {
        "focus": "Sleep",
        "clinical_goal": "Find out how they have been sleeping: trouble falling or staying asleep, waking early, or sleeping much more than usual."
    },
    "q3a_energy": {
        "focus": "Energy & Tiredness",
        "clinical_goal": "Find out whether they feel tired or low on energy during the day, even for small everyday tasks."
    },
    "q3b_appetite": {
        "focus": "Appetite & Eating",
        "clinical_goal": "Find out whether their appetite or eating has changed: eating much less or much more than usual, or noticeable weight change."
    },
    "q3c_self_worth": {
        "focus": "Self-Worth & Guilt",
        "clinical_goal": "Find out how they have been feeling about themselves: feeling like a failure, worthless, or that they have let themselves or others down."
    },
    "q3d_concentration": {
        "focus": "Concentration",
        "clinical_goal": "Find out whether it has been hard to concentrate or focus, for example on work, reading, conversations or watching something."
    },
    "q4_somatics": {
        "focus": "Body: Slowed Down, Restless or Tense",
        "clinical_goal": "Find out how their body has been: moving or speaking more slowly than usual, or so restless they cannot sit still, or physical tension such as aches, headaches or chest tightness."
    },
    "q2_trauma": {
        "focus": "Stressors & Precipitating Events",
        "clinical_goal": "Explore acute external pressures, sudden changes, or unresolved experiences."
    },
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
6. YOUR OWN WORDS: The clinical goal tells you what to find out, not what to say. Never read it out or
   sound like a questionnaire item. Phrase the question freshly, in everyday language, connected to the
   patient's own words and situation, and never repeat the wording of an earlier question.
7. ALREADY MENTIONED: If the patient already touched on the next topic, refer back to what they said and
   ask how much or how often, instead of asking about it as if it were new.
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
    ) or GREETINGS.get(language, GREETINGS["en"])
    earlier = _recent_conversation(dialogue_history[:-1])
    language_name = LANGUAGE_NAMES.get(language, LANGUAGE_NAMES["en"])
    domain_info = DOMAIN_CLINICAL_OBJECTIVES.get(current_state, DOMAIN_CLINICAL_OBJECTIVES["q1_affect"])
    next_domain_key = TABS_FLOW.get(current_state, "complete")
    next_domain_info = DOMAIN_CLINICAL_OBJECTIVES.get(next_domain_key)

    user_prompt = f"""
Language: {language_name}
Current Assessment Phase: {domain_info['focus']}
Current Clinical Goal: {domain_info['clinical_goal']}
Next Target Phase: {next_domain_info['focus'] if next_domain_info else 'Intake Conclusion'}
Next Clinical Goal: {next_domain_info['clinical_goal'] if next_domain_info else 'Synthesize and close'}

Earlier in the conversation:
{earlier or "(nothing yet)"}

Your previous question:
"{previous_question}"

Patient's latest words:
"{last_user_utterance}"

Instructions:
1. Determine if the patient provided meaningful insight (is_sufficient = true).
2. If sufficient (or retry count >= 1), bridge naturally from their disclosure to explore the NEXT TARGET PHASE, asking about the Next Clinical Goal in your own words.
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

def _recent_conversation(messages: List[dict], max_messages: int = 6, max_chars: int = 1500) -> str:
    """The last few exchanges, so the model can tie its question to what was said and not repeat itself.
    Kept short: the interviewer runs with a 2048-token context."""
    lines = []
    for m in messages[-max_messages:]:
        speaker = "Patient" if m.get("role") == "user" else "You"
        lines.append(f"{speaker}: {m.get('content', '').strip()}")
    text = "\n".join(lines)
    return text[-max_chars:]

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
    # Fixed lines, used only when the model fails or times out. Each one asks about the topic that
    # follows current_state. The hi/ar/fil lines need review by native speakers.
    fallbacks = {
        "q1_affect": {
            "en": "It sounds like a lot has been resting on you. Over the last couple of weeks, how often have you felt down or hopeless about things?",
            "hi": "लगता है आप पर काफ़ी बोझ रहा है। पिछले दो हफ़्तों में आपने कितनी बार उदास या निराश महसूस किया है?",
            "ar": "يبدو أن الكثير كان يثقل عليك. خلال الأسبوعين الماضيين، كم مرة شعرت بالحزن أو فقدان الأمل؟",
            "fil": "Mukhang marami kang pinapasan. Nitong nakaraang dalawang linggo, gaano kadalas kang nakaramdam ng lungkot o kawalan ng pag-asa?",
        },
        "q1b_mood": {
            "en": "Feeling that low can take the colour out of things. Do you still enjoy the things you used to, or has that interest faded?",
            "hi": "इतना उदास महसूस करना हर चीज़ को फीका कर देता है। क्या आपको अब भी उन चीज़ों में मज़ा आता है जो पहले अच्छी लगती थीं?",
            "ar": "الشعور بهذا الحزن قد يُفقد الأشياء طعمها. هل ما زلت تستمتع بالأشياء التي كنت تحبها من قبل؟",
            "fil": "Kapag ganyan kabigat ang loob, nawawalan ng kulay ang mga bagay. Nag-eenjoy ka pa ba sa mga bagay na dati mong gusto?",
        },
        "q1c_interest": {
            "en": "That gives me a better sense of how your days feel. How have you been sleeping lately?",
            "hi": "इससे मुझे आपके दिनों के बारे में बेहतर समझ मिली। हाल में आपकी नींद कैसी रही है?",
            "ar": "هذا يساعدني على فهم أيامك بشكل أفضل. كيف كان نومك مؤخراً؟",
            "fil": "Mas naiintindihan ko na kung ano ang pakiramdam ng mga araw mo. Kumusta ang tulog mo nitong mga nakaraang araw?",
        },
        "q3_behavior": {
            "en": "Sleep affects so much of how we feel. During the day, how has your energy been?",
            "hi": "नींद का हमारे पूरे दिन पर असर पड़ता है। दिन में आपकी ऊर्जा कैसी रहती है?",
            "ar": "النوم يؤثر كثيراً على ما نشعر به. كيف كانت طاقتك خلال النهار؟",
            "fil": "Malaki ang epekto ng tulog sa pakiramdam natin. Kumusta naman ang lakas mo sa maghapon?",
        },
        "q3a_energy": {
            "en": "Running low on energy wears a person down. How has your appetite been, are you eating much less or more than usual?",
            "hi": "थकान इंसान को बहुत थका देती है। हाल में आपकी भूख कैसी रही है, क्या आप पहले से बहुत कम या ज़्यादा खा रहे हैं?",
            "ar": "انخفاض الطاقة يرهق الإنسان كثيراً. كيف كانت شهيتك، هل تأكل أقل أو أكثر بكثير من المعتاد؟",
            "fil": "Nakakapagod talaga ang kulang sa lakas. Kumusta ang gana mo sa pagkain, mas kaunti o mas marami ka bang kumakain kaysa dati?",
        },
        "q3b_appetite": {
            "en": "Changes like that often go along with how we see ourselves. Lately, how have you been feeling about yourself?",
            "hi": "ऐसे बदलाव अक्सर इस पर भी असर डालते हैं कि हम खुद को कैसे देखते हैं। हाल में आप अपने बारे में कैसा महसूस कर रहे हैं?",
            "ar": "تغييرات كهذه تؤثر غالباً على نظرتنا لأنفسنا. مؤخراً، كيف تشعر تجاه نفسك؟",
            "fil": "Kadalasan, naaapektuhan ng ganyang pagbabago ang tingin natin sa sarili. Nitong mga nakaraang araw, ano ang pakiramdam mo tungkol sa sarili mo?",
        },
        "q3c_self_worth": {
            "en": "Carrying those thoughts is tiring. Has it been harder than usual to focus on things, like work, reading or a conversation?",
            "hi": "ऐसे विचारों के साथ रहना थका देता है। क्या काम, पढ़ने या बातचीत पर ध्यान लगाना पहले से मुश्किल हो गया है?",
            "ar": "حمل هذه الأفكار مُتعب. هل أصبح التركيز أصعب من المعتاد، في العمل أو القراءة أو أثناء الحديث؟",
            "fil": "Nakakapagod dalhin ang ganyang mga isipin. Mas nahihirapan ka bang mag-focus ngayon, sa trabaho, pagbabasa o pakikipag-usap?",
        },
        "q3d_concentration": {
            "en": "Coping with all that day after day takes a real toll. How has your body been feeling, slowed down, restless, or tense?",
            "hi": "रोज़ इस सबको झेलना आसान नहीं होता। आपका शरीर कैसा महसूस कर रहा है, सुस्त, बेचैन, या तनाव में?",
            "ar": "التعامل مع كل هذا يوماً بعد يوم مرهق حقاً. كيف يشعر جسدك، هل هو بطيء أو متململ أو متوتر؟",
            "fil": "Talagang nakakapagod harapin iyan araw-araw. Kumusta ang pakiramdam ng katawan mo, mabagal ba, hindi mapakali, o tensyonado?",
        },
        "q2_trauma": {
            "en": "That gives me a clearer picture of what's been piling up. How have you been sleeping lately?",
            "hi": "इससे मुझे समझ आया कि क्या परेशान कर रहा है। हाल में आपकी नींद कैसी रही है?",
            "ar": "هذا يوضح لي أكثر ما الذي يتراكم عليك. كيف كان نومك مؤخراً؟",
            "fil": "Mas malinaw na sa akin kung ano ang nagpapabigat sa iyo. Kumusta ang tulog mo nitong mga nakaraang araw?",
        },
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