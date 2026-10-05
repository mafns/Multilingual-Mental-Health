"""Download the Kokoro model files that app/tts.py loads for local English speech.

Hindi, Arabic and Tagalog use Edge-TTS and need no local files. If these files
are missing, English falls back to Edge-TTS as well.
"""
import os
import sys
import urllib.request

RELEASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files"

OUTPUT_DIR = os.path.join("assets", "voices")

# File names must match MODEL_PATH and VOICES_PATH in app/tts.py.
FILES = {
    "kokoro-v0_19.onnx": f"{RELEASE_URL}/kokoro-v0_19.onnx",  # ~325 MB
    "voices.bin": f"{RELEASE_URL}/voices.bin",  # ~6 MB
}


def _download(url: str, filepath: str) -> None:
    # Write to a temporary file first so an interrupted download is not mistaken for a finished one.
    tmp_path = filepath + ".part"
    with urllib.request.urlopen(url) as response, open(tmp_path, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:.0%} of {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if total and done != total:
        os.remove(tmp_path)
        raise IOError(f"incomplete download ({done} of {total} bytes)")
    os.replace(tmp_path, filepath)


def download_models() -> bool:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Downloading Kokoro voice files to {OUTPUT_DIR}/...")

    ok = True
    for name, url in FILES.items():
        filepath = os.path.join(OUTPUT_DIR, name)
        if os.path.exists(filepath):
            print(f"Already exists: {filepath}")
            continue
        print(f"Downloading {name}...")
        try:
            _download(url, filepath)
        except Exception as e:
            print(f"Failed to download {url}: {e}")
            ok = False

    print("Voice model setup complete." if ok else "Voice model setup incomplete; see errors above.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if download_models() else 1)
