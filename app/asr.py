from faster_whisper import WhisperModel

# Use CPU int8 to bypass CUDA library path issues
asr_model = WhisperModel(
    "large-v3-turbo",
    device="cpu",
    compute_type="int8"
)

def transcribe_with_timestamps(audio_path: str):
    segments, info = asr_model.transcribe(
        audio_path,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500)
    )

    words = []
    text_segments = []

    for seg in segments:
        text_segments.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                words.append({
                    "word": w.word.strip(),
                    "start": round(w.start, 2),
                    "end": round(w.end, 2)
                })

    full_transcript = " ".join(text_segments).strip()
    return full_transcript, words, info.language
