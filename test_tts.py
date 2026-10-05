import asyncio
from app.tts import synthesize_voice_reply

async def run_tts_tests():
    print("🎙️ Testing Hybrid TTS Pipeline...")

    test_cases = [
        ("en", "This is a local privacy test for English using Kokoro TTS."),
        ("ar", "هذا اختبار للخصوصية المحلية للغة العربية."),
        ("hi", "यह हिंदी के लिए क्लाउड फ़ॉलबैक परीक्षण है।"),
        ("fil", "Ito ay isang cloud fallback test para sa Tagalog.")
    ]

    for lang, text in test_cases:
        print(f"\nSynthesizing [{lang}]...")
        try:
            filepath = await synthesize_voice_reply(text, lang)
            print(f"✅ Success! Audio saved to: {filepath}")
        except Exception as e:
            print(f"❌ Failed for [{lang}]: {e}")

if __name__ == "__main__":
    asyncio.run(run_tts_tests())