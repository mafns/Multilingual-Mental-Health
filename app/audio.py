import os
import wave
import subprocess
from typing import List

# Every turn is normalized to this format so offsets can be counted in samples.
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit PCM


def normalize_to_pcm_wav(src_path: str, dst_path: str) -> int:
    """Decodes any browser recording (webm/opus, mp4/aac, ...) to 16 kHz mono 16-bit PCM WAV.
    Returns the number of sample frames written, which is the exact turn length.
    """
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", src_path,
            "-vn", "-map_metadata", "-1",
            "-ac", str(TARGET_CHANNELS),
            "-ar", str(TARGET_SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            "-f", "wav",
            dst_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return wav_frame_count(dst_path)


def wav_frame_count(path: str) -> int:
    with wave.open(path, "rb") as w:
        return w.getnframes()


def frames_to_seconds(frames: int) -> float:
    return frames / TARGET_SAMPLE_RATE


def concat_pcm_wavs(paths: List[str], dst_path: str) -> List[int]:
    """Joins normalized turn WAVs sample for sample, with no re-encoding, padding or codec delay.
    Returns the starting frame of each input inside the joined file.
    """
    offsets: List[int] = []
    tmp_path = dst_path + ".tmp"
    with wave.open(tmp_path, "wb") as out:
        out.setnchannels(TARGET_CHANNELS)
        out.setsampwidth(TARGET_SAMPLE_WIDTH)
        out.setframerate(TARGET_SAMPLE_RATE)
        position = 0
        for path in paths:
            with wave.open(path, "rb") as w:
                params = (w.getnchannels(), w.getsampwidth(), w.getframerate())
                if params != (TARGET_CHANNELS, TARGET_SAMPLE_WIDTH, TARGET_SAMPLE_RATE):
                    raise ValueError(f"{path} is not 16 kHz mono PCM16: {params}")
                offsets.append(position)
                frames = w.getnframes()
                out.writeframes(w.readframes(frames))
                position += frames
    os.replace(tmp_path, dst_path)
    return offsets
