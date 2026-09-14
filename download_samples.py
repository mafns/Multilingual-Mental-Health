import soundfile as sf
from datasets import load_dataset

# Stream 1 sample each from Google FLEURS without downloading the entire dataset
configs = [
    ("en_us", "samples/fleurs_english.wav"),
    ("ar_ae", "samples/fleurs_arabic.wav"),
    ("hi_in", "samples/fleurs_hindi.wav")
]

for lang_code, out_path in configs:
    print(f"Fetching sample for {lang_code}...")
    ds = load_dataset("google/fleurs", lang_code, split="train", streaming=True)
    sample = next(iter(ds))
    audio_data = sample["audio"]
    sf.write(out_path, audio_data["array"], audio_data["sampling_rate"])
    print(f"Saved to {out_path} (Transcript: {sample['transcription'][:60]}...)")