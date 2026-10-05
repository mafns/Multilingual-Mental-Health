"""Tier-2 safety follow-up: classifying the answer to the safety question and building clinician flags."""
import pytest

from app.crisis import (
    SAFETY_CHECK_QUESTIONS,
    assess_crisis,
    build_safety_flags,
    classify_safety_answer,
    get_safety_check_question,
)


@pytest.mark.parametrize("text,language", [
    ("I can't go on like this", "en"),
    ("I'm just tired of living.", "en"),
    ("जीने का मन नहीं करता", "hi"),
    ("sab khatam karna hai", "hi"),
    ("pagod na ako mabuhay", "fil"),
    ("تعبت من كل شي", "ar"),
])
def test_passive_distress_is_a_check_not_a_crisis(text, language):
    assert assess_crisis(text, language) == ("check", None)


def test_every_language_has_a_safety_question():
    for lang in ("en", "hi", "ar", "fil"):
        assert SAFETY_CHECK_QUESTIONS[lang].rstrip().endswith("?") or SAFETY_CHECK_QUESTIONS[lang].rstrip().endswith("؟")
    assert get_safety_check_question("xx") == SAFETY_CHECK_QUESTIONS["en"]


@pytest.mark.parametrize("text,language", [
    ("Yes.", "en"),
    ("Yeah, I have.", "en"),
    ("Sometimes, yeah", "en"),
    ("Maybe. I don't know.", "en"),
    ("No... well, sometimes.", "en"),
    ("Kind of, at night.", "en"),
    ("I think so", "en"),
    ("हाँ, कभी-कभी", "hi"),
    ("haan", "hi"),
    ("shayad", "hi"),
    ("yes, kabhi kabhi", "hi"),
    ("نعم", "ar"),
    ("أحياناً", "ar"),
    ("ايوه", "ar"),
    ("Oo, minsan.", "fil"),
    ("Opo", "fil"),
    ("siguro", "fil"),
])
def test_yes_or_hedge_escalates(text, language):
    assert classify_safety_answer(text, language) == "yes"


@pytest.mark.parametrize("text,language", [
    ("No.", "en"),
    ("No, not really.", "en"),
    ("Nope, I'm okay.", "en"),
    ("Never, I would never do that.", "en"),
    ("नहीं, ऐसा कुछ नहीं", "hi"),
    ("nahi", "hi"),
    ("لا أبداً", "ar"),
    ("Hindi po.", "fil"),
    ("wala", "fil"),
    ("no", "fil"),
])
def test_clear_denial(text, language):
    assert classify_safety_answer(text, language) == "no"


@pytest.mark.parametrize("text,language", [
    ("I don't know what to say.", "en"),
    ("", "en"),
    ("ठीक हूँ", "hi"),
])
def test_neither_is_unclear(text, language):
    assert classify_safety_answer(text, language) == "unclear"


def test_short_markers_only_match_whole_words():
    # "no" inside "know"/"nothing" or "oo" inside a longer word must not count.
    assert classify_safety_answer("I know", "en") == "unclear"
    assert classify_safety_answer("tooo much", "fil") == "unclear"
    assert classify_safety_answer("yesterday was hard", "en") == "unclear"


def test_flags_rank_escalation_as_urgent_and_carry_the_turn_audio():
    turns = [
        {"text": "hello", "cumulative_offset_s": 0.0, "duration_s": 2.0},
        {"text": "I can't go on", "cumulative_offset_s": 2.0, "duration_s": 3.0},
    ]
    events = [
        {"turn_idx": 1, "quote": "I can't go on", "question_asked": True, "outcome": "escalated", "answer": "sometimes"},
    ]
    [flag] = build_safety_flags("SES-ABCDEF", events, turns)
    assert flag.safety_risk == "urgent"
    assert flag.guideline_id == "CSSRS-LVL-2-ACTIVE-NO-INTENT"
    assert (flag.audio_start, flag.audio_end) == (2.0, 5.0)
    assert flag.turn_idx == 1
    assert "sometimes" in flag.contextual_justification


@pytest.mark.parametrize("outcome", ["denied", "unclear", "pending", "repeat"])
def test_non_escalated_outcomes_still_need_review(outcome):
    events = [{"turn_idx": 0, "quote": "tired of living", "outcome": outcome, "answer": "no"}]
    [flag] = build_safety_flags("SES-ABCDEF", events, [{"cumulative_offset_s": 0.0, "duration_s": 1.0}])
    assert flag.safety_risk == "review"
    assert flag.guideline_id == "CSSRS-LVL-1-PASSIVE"
