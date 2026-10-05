from app.session_store import SQLiteSessionStore


def test_extra_session_fields_survive_a_round_trip(tmp_path):
    store = SQLiteSessionStore(str(tmp_path / "sessions.db"))
    store["s1"] = {
        "language": "hi",
        "history": [{"role": "user", "content": "namaste"}],
        "turn_records": [],
        "cumulative_frames": 48000,
        "safety_events": [{"turn_idx": 0, "outcome": "resumed"}],
    }

    reopened = SQLiteSessionStore(str(tmp_path / "sessions.db"))
    state = reopened["s1"]
    assert state["language"] == "hi"
    assert state["cumulative_frames"] == 48000
    assert state["safety_events"] == [{"turn_idx": 0, "outcome": "resumed"}]
