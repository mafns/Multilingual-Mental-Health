import os
import urllib.request

MODELS = {
    "en_US-lessac-medium": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
    },
    "ar_JO-kareem-low": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ar/ar_JO/kareem/low/ar_JO-kareem-low.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ar/ar_JO/kareem/low/ar_JO-kareem-low.onnx.json"
    }
}

OUTPUT_DIR = "assets/voices"

def download_models():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Downloading Piper models to {OUTPUT_DIR}/...")
    
    for model_name, urls in MODELS.items():
        for ext, url in urls.items():
            filepath = os.path.join(OUTPUT_DIR, f"{model_name}.onnx{'' if ext == 'onnx' else '.json'}")
            if not os.path.exists(filepath):
                print(f"Downloading {model_name} ({ext})...")
                try:
                    urllib.request.urlretrieve(url, filepath)
                except Exception as e:
                    print(f"Failed to download {url}: {e}")
            else:
                print(f"Already exists: {filepath}")
                
    print("Voice model setup complete.")

if __name__ == "__main__":
    download_models()