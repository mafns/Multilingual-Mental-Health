from research.daic_woz.data import Line, build_turns, clean_text, transcript_pauses
from research.daic_woz.evaluate import (baseline_flag, confusion, gain_curve, net_gain, session_features,
                                       threshold_for_recall, wilson)


def lines(*rows):
    return [Line(a, b, s, t) for a, b, s, t in rows]


def test_clean_text_strips_transcription_conventions():
    assert clean_text("yeah3 (yeah)") == "yeah"
    assert clean_text("i moved to l_a [laughter] with people <peop> xxx") == "i moved to la with people"
    assert clean_text("scrubbed_entry") == ""


def test_answers_group_until_the_interviewer_speaks_and_skip_overlap():
    turns = build_turns(lines(
        (0.0, 2.0, "Ellie", "do you feel down"),
        (3.0, 4.0, "Participant", "um"),
        (5.0, 6.0, "Participant", "sometimes yes"),
        (7.0, 9.0, "Ellie", "how do you sleep"),
        (8.5, 9.5, "Participant", "badly"),  # overlaps Ellie: bleed, dropped
        (10.0, 11.0, "Participant", "not well"),
    ))

    assert [t.text for t in turns] == ["um sometimes yes", "not well"]
    assert turns[0].direct_question and not turns[1].direct_question
    assert turns[0].latency_s == 1.0
    assert transcript_pauses(turns)["tx_pause_count"] == 1


def test_sessions_without_interviewer_lines_split_on_long_gaps():
    turns = build_turns(lines(
        (0.0, 1.0, "Participant", "first answer"),
        (1.5, 2.0, "Participant", "still first"),
        (10.0, 11.0, "Participant", "second answer"),
    ), session=451)

    assert [t.text for t in turns] == ["first answer still first", "second answer"]


def test_threshold_keeps_target_recall_with_fewest_false_alarms():
    y = [1, 1, 1, 1, 0, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.2, 0.75, 0.1, 0.05]
    thr = threshold_for_recall(y, scores, 0.75)

    assert thr == 0.7
    assert confusion(y, [s >= thr for s in scores]) == {"tp": 3, "fn": 1, "fp": 1, "tn": 2}


def test_wilson_interval_is_wide_for_small_counts():
    lo, hi = wilson(13, 14)
    assert 0.6 < lo < 0.7 and hi > 0.98


def test_baseline_ignores_protective_and_mild_flags():
    record = {
        "transcript_features": {},
        "prosody": {"flat_affect_detected": False, "psychomotor_retardation_risk": False},
        "evaluator": {"flags": [
            {"symptom_severity": "severe", "safety_risk": "none", "cluster": "affect_mood", "four_p_factor": "protective"},
            {"symptom_severity": "low", "safety_risk": "none", "cluster": "somatic", "four_p_factor": "perpetuating"},
        ]},
    }
    assert baseline_flag(session_features(record)) == 0

    record["evaluator"]["flags"][1]["symptom_severity"] = "moderate"
    assert baseline_flag(session_features(record)) == 1


def test_net_gain_matches_hand_count_and_beats_flag_nobody_only_when_useful():
    app = {"tp": 10, "fn": 3, "fp": 19, "tn": 13}
    assert round(net_gain(app, 5), 1) == round(100 * (10 - 19 / 5) / 45, 1)
    assert net_gain({"tp": 0, "fn": 13, "fp": 0, "tn": 32}, 5) == 0
    curve = gain_curve({"App": app})
    assert any(row.startswith("| Flag everyone |") for row in curve)
