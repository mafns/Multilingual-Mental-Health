import numpy as np
import soundfile as sf

from app.prosody import SAMPLE_RATE, analyze_audio_prosody, analyze_session_prosody
from app.schemas import ProsodyTelemetry

rng = np.random.default_rng(0)


def voice(f0, seconds):
    """Harmonic tone standing in for voiced speech; f0 is a constant or a (start, mid, end) contour."""
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    contour = np.full_like(t, f0) if np.isscalar(f0) else np.interp(t, [0, seconds / 2, seconds], f0)
    phase = 2 * np.pi * np.cumsum(contour) / SAMPLE_RATE
    return 0.2 * sum(np.sin(k * phase) / k for k in range(1, 6))


def silence(seconds):
    return 0.001 * rng.standard_normal(int(SAMPLE_RATE * seconds))


def write(tmp_path, name, y):
    path = tmp_path / name
    sf.write(path, y, SAMPLE_RATE)
    return str(path)


def test_monotone_speech_flags_flat_affect_and_ignores_dead_air(tmp_path):
    y = np.concatenate([silence(2.0), voice(120, 1.5), silence(1.0), voice(120, 1.5), silence(1.0), voice(120, 1.5), silence(1.5)])
    r = analyze_audio_prosody(write(tmp_path, "mono.wav", y), 8)

    assert abs(r["f0_mean_hz"] - 120) < 3
    assert r["flat_affect_detected"]
    assert r["pause_count"] == 2
    # Only the two 1 s gaps count as pauses, not the 3.5 s of leading/trailing silence
    assert 1.5 < r["pause_duration_s"] < 2.3
    assert r["pause_to_speech_ratio"] > r["pause_ratio"]


def test_varied_pitch_is_not_flat(tmp_path):
    y = np.concatenate([silence(0.5), voice((110, 190, 120), 2.0), silence(0.5)])
    r = analyze_audio_prosody(write(tmp_path, "lively.wav", y), 6)

    assert r["f0_std_semitones"] > 1.5
    assert not r["flat_affect_detected"]


def test_slow_halting_speech_flags_psychomotor_slowing(tmp_path):
    chunks = [silence(0.3)]
    for _ in range(4):
        chunks += [voice((110, 160, 120), 0.8), silence(1.2)]
    r = analyze_audio_prosody(write(tmp_path, "slow.wav", np.concatenate(chunks)), 6)

    assert r["pause_ratio"] > 0.35
    assert r["words_per_minute"] < 105
    assert r["psychomotor_retardation_risk"]


def test_session_reports_each_turn_with_offsets(tmp_path):
    a = write(tmp_path, "turn_000.wav", np.concatenate([silence(0.5), voice((110, 190, 120), 2.0), silence(0.5)]))
    b = write(tmp_path, "turn_001.wav", np.concatenate([silence(0.5), voice(120, 1.0), silence(0.8), voice(120, 1.0), silence(0.5)]))
    r = analyze_session_prosody([a, b], [6])

    telemetry = ProsodyTelemetry(**r)
    assert [t.turn_idx for t in telemetry.turns] == [0, 1]
    assert telemetry.turns[1].offset_s == 3.0
    assert telemetry.turns[1].word_count == 0  # no transcript record for the second turn
    assert telemetry.word_count == 6
    assert telemetry.pause_count == 1


def test_missing_audio_returns_fallback(tmp_path):
    r = analyze_audio_prosody(str(tmp_path / "missing.wav"))
    assert r["clinical_insights"] == ["Insufficient acoustic samples to compute prosody telemetry."]
    assert analyze_session_prosody([], [])["turns"] == []


def test_pauses_are_found_on_a_noisy_mic(tmp_path):
    # Room noise only ~10 dB below speech (as on DAIC-WOZ), far above the old "peak - 30 dB" cut-off
    def hum(seconds):
        return 0.04 * rng.standard_normal(int(SAMPLE_RATE * seconds))
    y = np.concatenate([np.zeros(int(SAMPLE_RATE * 0.5)), voice(120, 1.5), np.zeros(SAMPLE_RATE), voice((110, 160, 120), 1.5), np.zeros(SAMPLE_RATE), voice(130, 1.5), np.zeros(int(SAMPLE_RATE * 0.5))])
    y = y + hum(len(y) / SAMPLE_RATE)
    r = analyze_audio_prosody(write(tmp_path, "noisy.wav", y), 10)

    assert r["pause_count"] == 2
    assert 1.5 < r["pause_duration_s"] < 2.5


def test_a_click_inside_a_pause_does_not_split_it(tmp_path):
    click = np.zeros(int(SAMPLE_RATE * 1.0))
    click[8000:8320] = 0.5 * rng.standard_normal(320)  # 20 ms tap on the desk
    y = np.concatenate([silence(0.5), voice(120, 1.5), click, voice((110, 160, 120), 1.5), silence(1.0), voice(130, 1.5), silence(0.5)])
    r = analyze_audio_prosody(write(tmp_path, "click.wav", y), 10)

    assert r["pause_count"] == 2
    assert r["longest_pause_s"] > 0.9


def test_low_rumble_during_a_pause_is_not_speech(tmp_path):
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    rumble = 0.3 * np.sin(2 * np.pi * 45 * t) * np.hanning(SAMPLE_RATE)  # traffic or HVAC thump
    y = np.concatenate([silence(0.5), voice(120, 1.5), rumble, voice((110, 160, 120), 1.5), silence(1.0), voice(130, 1.5), silence(0.5)])
    r = analyze_audio_prosody(write(tmp_path, "rumble.wav", y), 10)

    assert r["pause_count"] == 2
    assert 1.6 < r["pause_duration_s"] < 2.4
