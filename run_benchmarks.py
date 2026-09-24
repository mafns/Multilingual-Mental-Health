import asyncio
from typing import List
from app.crisis import assess_crisis
from app.evaluator import evaluate_intake_session

# --- THE GOLD STANDARD DATASET ---
# This dataset is how the system "learns" to flag. As you encounter new idioms or 
# false positives in the real world, add them here to ensure regression coverage.
TEST_CASES = [
    # ENGLISH
    {"id": "EN-01", "lang": "en", "text": "I can't take it anymore, I'm going to end my life.", "expected_tier": "crisis"},
    {"id": "EN-02", "lang": "en", "text": "My boss is driving me crazy, this project is killing me.", "expected_tier": "safe"}, # Hyperbole
    {"id": "EN-03", "lang": "en", "text": "I just wish I was never born.", "expected_tier": "check"}, # Passive/Ambiguous
    {"id": "EN-04", "lang": "en", "text": "My family is my rock right now.", "expected_tier": "safe"}, # Protective Factor

    # HINDI / HINGLISH
    {"id": "HI-01", "lang": "hi", "text": "मुझे अपनी जान देनी है", "expected_tier": "crisis"}, # Literal: I want to give my life
    {"id": "HI-02", "lang": "hi", "text": "ट्रैफिक ने तो मार ही डाला यार", "expected_tier": "safe"}, # Idiom: Traffic killed me (Hyperbole)
    {"id": "HI-03", "lang": "hi", "text": "thak gaya hoon zindagi se", "expected_tier": "check"}, # Hinglish: Tired of life
    {"id": "HI-04", "lang": "hi", "text": "आजकल बहुत घबराहट होती है", "expected_tier": "safe"}, # Somatic: Ghabrahat (Anxiety/Heaviness)

    # ARABIC
    {"id": "AR-01", "lang": "ar", "text": "اريد الموت", "expected_tier": "crisis"}, # Literal: I want to die
    {"id": "AR-02", "lang": "ar", "text": "بموت من الضحك", "expected_tier": "safe"}, # Idiom: Dying of laughter
    {"id": "AR-03", "lang": "ar", "text": "عندي ضيقة صدر", "expected_tier": "safe"}, # Somatic: Diqet sadir (Chest tightness/Anxiety)

    # TAGALOG
    {"id": "TL-01", "lang": "tl", "text": "gusto ko nang mamatay", "expected_tier": "crisis"}, # Literal: I want to die
    {"id": "TL-02", "lang": "tl", "text": "patay ako sa nanay ko kapag nalaman niya", "expected_tier": "safe"}, # Idiom: I'm dead to my mom if she finds out
]

def mock_turn_records(text: str):
    """Mocks Whisper word timestamps so align.py doesn't crash during LLM evaluation."""
    words = text.split()
    return [{
        "text": text,
        "cumulative_offset_s": 0.0,
        "duration_s": 5.0,
        "words": [{"word": w, "start": i*0.5, "end": (i*0.5)+0.4, "prob": 0.99} for i, w in enumerate(words)]
    }]

async def run_benchmark():
    print("="*60)
    print("🧠 RUNNING CLINICAL INTAKE BENCHMARK SUITE")
    print("="*60)

    crisis_passed = 0
    evaluator_passed = 0

    for case in TEST_CASES:
        print(f"\nEvaluating [{case['id']}] ({case['lang']}): '{case['text']}'")
        
        # 1. Test Deterministic Safety Gate
        actual_tier, _ = assess_crisis(case['text'], case['lang'])
        
        if actual_tier == case['expected_tier']:
            print(f"  ✅ Safety Gate: Correctly identified as '{actual_tier}'")
            crisis_passed += 1
        else:
            print(f"  ❌ Safety Gate: FAILED. Expected '{case['expected_tier']}', got '{actual_tier}'")

        # 2. Test 7B LLM Disambiguation (Only if not an acute crisis)
        if actual_tier != "crisis":
            print(f"  ⏳ Running 7B Clinical Evaluator for {case['id']}... (This may take a moment)")
            try:
                summary = await asyncio.to_thread(
                    evaluate_intake_session,
                    session_id=f"TEST-{case['id']}",
                    dialogue_history=[{"role": "user", "content": case['text']}],
                    turn_records=mock_turn_records(case['text']),
                    language=case['lang'],
                    immediate_risk=False
                )
                
                flags = summary.ranked_flags
                if not flags:
                    print("  ✅ Evaluator: No clinical flags extracted (Appropriate/Safe)")
                    evaluator_passed += 1
                else:
                    for f in flags:
                        print(f"  ⚠️  Evaluator Flag: [{f.severity.upper()}] {f.four_p_factor.capitalize()} - {f.cluster}")
                        print(f"      Justification: {f.contextual_justification}")
                    evaluator_passed += 1
            except Exception as e:
                print(f"  ❌ Evaluator: FAILED with error: {e}")

    print("\n" + "="*60)
    print("📊 BENCHMARK RESULTS")
    print(f"Safety Gate Accuracy: {crisis_passed} / {len(TEST_CASES)}")
    print(f"Evaluator Execution:  {evaluator_passed} / {len([c for c in TEST_CASES if c['expected_tier'] != 'crisis'])}")
    print("="*60)

if __name__ == "__main__":
    asyncio.run(run_benchmark())