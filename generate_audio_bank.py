import os
import asyncio
import edge_tts

# Define voices for each language matching your TTS setup
VOICES = {
    "en": "en-US-ChristopherNeural", 
    "hi": "hi-IN-MadhurNeural",
    "ar": "ar-AE-HamdanNeural",
    "tl": "fil-PH-AngeloNeural" # Edge-TTS uses fil-PH for Tagalog
}

# Hybrid Question Bank (TABS + PHQ-9/GAD-7 anchors)
QUESTION_BANK = {
    "q1_affect": {
        "en": "Over the last two weeks, have you been bothered by feeling down, depressed, or hopeless?",
        "hi": "पिछले दो हफ्तों में, क्या आप अक्सर उदासी, निराशा या हताशा महसूस कर रहे हैं?",
        "ar": "خلال الأسبوعين الماضيين، هل عانيت من الشعور بالحزن، أو الاكتئاب، أو فقدان الأمل؟",
        "tl": "Sa nakalipas na dalawang linggo, nakaramdam ka ba ng labis na kalungkutan, kawalan ng pag-asa, o panlulumo?"
    },
    "q2_anxiety": {
        "en": "In the past couple of weeks, how often have you felt nervous, anxious, or on edge?",
        "hi": "पिछले कुछ हफ्तों में, आपने कितनी बार घबराहट, बेचैनी या बहुत ज्यादा तनाव महसूस किया है?",
        "ar": "في الأسابيع القليلة الماضية، كم مرة شعرت بالتوتر، أو القلق، أو عدم الاستقرار؟",
        "tl": "Nitong mga nakaraang linggo, gaano ka kadalas nakaramdam ng kaba, pag-aalala, o matinding tensyon?"
    },
    "q3_behavior": {
        "en": "Have you noticed any significant changes in your sleep patterns, energy levels, or appetite lately?",
        "hi": "क्या आपने हाल ही में अपनी नींद, ऊर्जा के स्तर, या भूख में कोई बड़ा बदलाव महसूस किया है?",
        "ar": "هل لاحظت أي تغييرات كبيرة في أنماط نومك، أو مستويات طاقتك، أو شهيتك مؤخراً؟",
        "tl": "May napansin ka bang malaking pagbabago sa iyong pagtulog, lakas, o gana sa pagkain kamakailan?"
    },
    "q4_somatics": {
        "en": "Have you been experiencing any unexplained physical discomfort, like tension headaches, stomach issues, or a racing heart?",
        "hi": "क्या आपको शरीर में कोई अकारण दर्द या परेशानी हो रही है, जैसे सिरदर्द, पेट खराब होना, या दिल की धड़कन तेज होना?",
        "ar": "هل تعاني من أي انزعاج جسدي غير مبرر، مثل الصداع التوتري، أو مشاكل في المعدة، أو تسارع في ضربات القلب؟",
        "tl": "Nakakaranas ka ba ng hindi maipaliwanag na pananakit ng katawan, tulad ng matinding sakit ng ulo, problema sa tiyan, o mabilis na pagtibok ng puso?"
    }
}

async def generate_all_audio():
    output_dir = "assets/audio"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating static audio bank in {output_dir}/...")

    tasks = []
    for q_id, translations in QUESTION_BANK.items():
        for lang, text in translations.items():
            voice = VOICES.get(lang)
            filename = f"{q_id}_{lang}.mp3"
            filepath = os.path.join(output_dir, filename)
            
            if not os.path.exists(filepath):
                print(f"Synthesizing: {filename}")
                communicate = edge_tts.Communicate(text, voice)
                tasks.append(communicate.save(filepath))
            else:
                print(f"Skipping (already exists): {filename}")

    if tasks:
        await asyncio.gather(*tasks)
    print("Audio bank generation complete.")

if __name__ == "__main__":
    asyncio.run(generate_all_audio())