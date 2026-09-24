import re
from typing import List, Dict, Any, Optional

def normalize_token(token: str) -> str:
    return re.sub(r"[^\w\s]", "", token).strip().lower()

def align_quote_to_audio(
    quote: str,
    turn_records: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Scans cumulative turn word records to match a verbatim quote.
    Returns calculated start/end offsets relative to the master recording.
    """
    cleaned_quote = normalize_token(quote)
    quote_tokens = cleaned_quote.split()
    if not quote_tokens:
        return {"verified": False, "audio_start": 0.0, "audio_end": 0.0, "turn_idx": None}

    # Flatten all words with cumulative start/end time offsets
    flat_words = []
    for t_idx, turn in enumerate(turn_records):
        turn_offset = turn.get("cumulative_offset_s", 0.0)
        for w in turn.get("words", []):
            flat_words.append({
                "word": w["word"],
                "norm": normalize_token(w["word"]),
                "start": round(turn_offset + w["start"], 3),
                "end": round(turn_offset + w["end"], 3),
                "turn_idx": t_idx
            })

    if not flat_words:
        return {"verified": False, "audio_start": 0.0, "audio_end": 0.0, "turn_idx": None}

    lead_token = quote_tokens[0]
    n_tokens = len(quote_tokens)

    for i in range(len(flat_words)):
        if flat_words[i]["norm"] == lead_token:
            matched = True
            for j in range(1, n_tokens):
                if (i + j) >= len(flat_words) or flat_words[i + j]["norm"] != quote_tokens[j]:
                    matched = False
                    break
            if matched:
                end_idx = i + n_tokens - 1
                return {
                    "verified": True,
                    "audio_start": flat_words[i]["start"],
                    "audio_end": flat_words[end_idx]["end"],
                    "turn_idx": flat_words[i]["turn_idx"]
                }

    # Substring fallback
    full_norm_transcript = " ".join(w["norm"] for w in flat_words)
    if cleaned_quote in full_norm_transcript:
        start_char = full_norm_transcript.find(cleaned_quote)
        token_index = len(full_norm_transcript[:start_char].split())
        end_token_index = min(token_index + n_tokens - 1, len(flat_words) - 1)
        return {
            "verified": True,
            "audio_start": flat_words[token_index]["start"],
            "audio_end": flat_words[end_token_index]["end"],
            "turn_idx": flat_words[token_index]["turn_idx"]
        }

    # Mark unverified if LLM summarized or hallucinated text not in the audio
    return {"verified": False, "audio_start": 0.0, "audio_end": 0.0, "turn_idx": None}