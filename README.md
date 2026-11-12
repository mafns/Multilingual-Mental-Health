# Multilingual Mental Health Companion

A voice-based mental health intake assistant. A patient speaks with an AI interviewer in
English, Hindi, Arabic or Tagalog; the system transcribes each turn, screens it for crisis
language, asks adaptive follow-up questions, and produces a structured summary with ranked
clinical flags for a clinician to review.

Everything except Edge-TTS runs locally: speech recognition (faster-whisper), the language
models (Ollama), the guideline index (embedded Qdrant) and the database all stay on your
machine.

> **Not a medical device.** This is a research prototype. It does not diagnose, and it must
> not be used with real patients until the crisis resources, translations and clinician
> access controls have been reviewed for the place it will run. See
> [Before deploying](#before-deploying).

## How it works

```
Browser (Next.js, :3000)                 Backend (FastAPI, :8000)
 ├─ /intake   patient voice intake  ──►   ASR        faster-whisper
 │                                        Crisis     deterministic lexicon gate (app/crisis.py)
 │                                        Interview  Ollama qwen2.5:3b (app/interviewer.py)
 │                                        TTS        Kokoro (local, English) or Edge-TTS
 └─ /clinician review dashboard     ◄──   Evaluator  Ollama qwen2.5:7b + guideline RAG
                                          Storage    storage/ (sessions, audio, Qdrant index)
```

| Path | What it is |
| --- | --- |
| `app/main.py` | FastAPI app and all HTTP routes |
| `app/asr.py` | Whisper transcription with word timestamps |
| `app/crisis.py`, `app/lexicon.py` | Crisis screening and culture-specific idiom lexicon |
| `app/interviewer.py` | Conversational turn generation (TABS question flow) |
| `app/evaluator.py` | End-of-session clinical summary and flags |
| `app/knowledge_base.py`, `app/rag_ingest.py` | Guideline vector index (build and search) |
| `app/prosody.py`, `app/align.py` | Acoustic features and transcript-to-audio alignment |
| `app/tts.py` | Speech synthesis |
| `app/auth.py` | Clinician bearer-token check |
| `frontend/` | Next.js patient and clinician UI |
| `run_benchmarks.py` | Crisis gate and evaluator benchmark across all four languages |

## Requirements

| Dependency | Why | Notes |
| --- | --- | --- |
| Python 3.10+ | Backend | 3.11 recommended |
| Node.js 20+ and npm | Frontend | Next.js 16 |
| [Ollama](https://ollama.com) | Interviewer and evaluator models | Must be running on `localhost:11434` |
| `qwen2.5:3b` | Interviewer (every turn) | about 2 GB |
| `qwen2.5:7b` | End-of-session evaluator | about 5 GB; 8 GB+ RAM recommended |
| [ffmpeg](https://ffmpeg.org) | Stitches turn audio into one recording | Must be on `PATH` |
| faster-whisper | Speech recognition | Model downloads on first start; uses CUDA if available, else CPU |
| Edge-TTS | Voice for Hindi, Arabic, Tagalog (and English fallback) | Needs internet access |
| Kokoro ONNX (optional) | Local English voice | See [Voices](#3-voices-optional) |

A GPU is optional. On CPU, Whisper and the 7b evaluator are noticeably slower.

## Setup

### 1. Clone and install the backend

```bash
git clone https://github.com/Antimatter-max/Multilingual-Mental-Health-Companion-Project.git
cd Multilingual-Mental-Health-Companion-Project

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Install ffmpeg with your package manager (`brew install ffmpeg`, `sudo apt install ffmpeg`,
or `winget install ffmpeg` on Windows) and check it with `ffmpeg -version`.

### 2. Ollama models

Install Ollama, then pull both models and make sure the server is running:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama serve                       # skip if the Ollama app is already running
```

### 3. Voices (optional)

English uses the local Kokoro engine when its model files are present; otherwise every
language uses Edge-TTS, which needs internet access. To use Kokoro, download its model files
(about 330 MB) into `assets/voices/`:

```bash
python download_voices.py
```

Check speech synthesis with `python test_tts.py`.

### 4. Build the guideline index

The evaluator grounds its flags in a local vector index of clinical guidelines. Build it once
before the first run, and again whenever the guideline sources change. Stop the backend first,
because the embedded Qdrant database is locked while the server runs.

```bash
python -m app.rag_ingest
```

The index is written to `storage/qdrant_db`. The first run downloads a small multilingual
embedding model. The bundled guideline summaries are in `assets/guidelines/core/`; licensed full
texts go in the git-ignored `assets/guidelines/sources/`, and institutional protocols can be added
as Markdown files in `assets/protocols/`.

### 5. Configure

Every setting is an environment variable with a working default for a local run. Set them in
your shell or a `.env` loader.

| Variable | Default | Purpose |
| --- | --- | --- |
| `CLINICIAN_TOKEN` | random, printed at startup | Shared bearer token for every clinician route. If unset, the backend generates one per run and prints it to the log. Set it explicitly for anything beyond local testing. |
| `DATA_ENCRYPTION_KEY` | key file, see below | Fernet key that encrypts transcripts, summaries, reviews and recordings. Comma-separate several keys to rotate: the first encrypts, all are tried for reading. |
| `DATA_KEY_FILE` | `storage/data.key` | Used when `DATA_ENCRYPTION_KEY` is unset. Created on first run with owner-only permissions. |
| `DATA_RETENTION_DAYS` | `90` | Days a session is kept after its last activity (turn, finalize or review). `0` keeps data indefinitely. |
| `DEPLOYMENT_REGION` | `US` | Which crisis lines to show: `US`, `IN`, `AE` or `PH`. Unknown codes show no numbers. |
| `PUBLIC_API_URL` | `http://localhost:8000` | Address the browser uses to reach the backend; audio links start with it |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated browser origins allowed to call the backend |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Frontend only: where the frontend sends API calls. Set it in `frontend/.env.local` |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server, for the interviewer and the evaluator |
| `INTERVIEWER_MODEL` | `qwen2.5:3b` | Interviewer model |
| `OLLAMA_KEEP_ALIVE` | `30m` | How long Ollama keeps the interviewer loaded |
| `EVALUATOR_MODELS` | `qwen2.5:7b,qwen2.5:3b` | Evaluator models to try in order, before falling back to a rule-based summary |
| `WHISPER_MODEL` | `large-v3-turbo` on GPU, `small` on CPU | Whisper model size |
| `WHISPER_DEVICE` | `auto` | Set `cpu` to skip CUDA |
| `WHISPER_CPU_THREADS` | CPU count, up to 8 | CPU threads for Whisper |
| `WHISPER_BEAM_SIZE` | `5` on GPU, `1` on CPU | Decoding beam size |
| `RAG_STORAGE_DIR` | `storage/qdrant_db` | Guideline index location |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Embedding model for the index |
| `FASTEMBED_CACHE_DIR` | `storage/fastembed_cache` | Where the embedding model is cached |
| `INTERVIEWER_TIMEOUT_S` | `90` | How long one interviewer turn may take before the stock fallback line is used. Lower it on a GPU. |
| `EVALUATOR_NUM_CTX` | `8192` | Context window for the end-of-session evaluator. Hindi and Arabic sessions overflow Ollama's 4096 default. |
| `EVALUATOR_TIMEOUT_S` | `900` | How long the evaluator may run. A CPU-only 7b run takes 4 to 7 minutes. |
| `EDGE_TTS_PROXY` | `HTTPS_PROXY` | Proxy for Edge-TTS, which ignores the usual proxy variables on its own. |

```bash
export CLINICIAN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export DATA_ENCRYPTION_KEY="$(python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')"
```

Back up the encryption key separately from `storage/`. Without it, stored sessions cannot be read.

### 6. Run

Start the backend from the repository root (paths like `assets/` and `storage/` are relative
to it):

```bash
uvicorn app.main:app --port 8000
```

In a second terminal, start the frontend:

```bash
cd frontend
npm install
npm run dev
```

Then open:

- **Patient intake:** http://localhost:3000 (also at `/intake`)
- **Clinician dashboard:** http://localhost:3000/clinician. Paste the clinician token when asked.

The intake asks for recording and AI consent before it starts.

To open the app from another device, such as a phone on the same network, point both sides at
the backend machine's address. For example, if it is `192.168.1.20`:

```bash
PUBLIC_API_URL=http://192.168.1.20:8000 CORS_ORIGINS=http://192.168.1.20:3000 \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
echo "NEXT_PUBLIC_API_URL=http://192.168.1.20:8000" > frontend/.env.local
```

Browsers only allow the microphone on `https://` pages or `localhost`, so a phone needs the app
served over HTTPS (for example behind a reverse proxy) to record.

## Clinician API

Clinician routes require `Authorization: Bearer $CLINICIAN_TOKEN`:

| Route | Purpose |
| --- | --- |
| `GET /api/clinician/sessions` | Review queue, highest risk first, with each session's saved reviews |
| `GET /api/clinician/sessions/{session_id}` | One finalized session with its reviews |
| `DELETE /api/clinician/sessions/{session_id}` | Erase a session: state, summary, reviews and recordings |
| `GET /api/sessions/audio/{session_id}` | Full session recording |
| `POST /api/clinician/review` | Submit a clinician's review of a flag. Every review is kept. |
| `GET /api/clinician/reviews?session_id=` | Saved reviews, oldest first, for evaluator calibration |

```bash
curl -H "Authorization: Bearer $CLINICIAN_TOKEN" http://localhost:8000/api/clinician/sessions
```

Patient routes need no account. The first `POST /api/intake/turn` of a session returns a
`session_token`; the browser sends it back as `X-Session-Token` on later turns, on
`POST /api/intake/finalize` and on `DELETE /api/intake/session/{session_id}` (the patient
withdrawing). Finalize returns only a receipt; the clinical summary goes to clinicians.

## Data on disk

| Path | Contents |
| --- | --- |
| `storage/sessions.db` | Session state, finalized summaries and clinician reviews. Transcripts and clinical content are encrypted. |
| `storage/sessions/<id>/` | Encrypted turn recordings and stitched `master.wav.enc` |
| `storage/data.key` | Encryption key, when `DATA_ENCRYPTION_KEY` is not set |
| `storage/qdrant_db/` | Guideline index |
| `<system temp>/tts_cache/` | Synthesized prompts (assistant speech only) |

All of these are git-ignored. Recordings are decrypted only into a temporary folder while a
session is finalized, and the uploaded browser audio is deleted once each turn is decoded.
Session ids, language, region, risk flags and timestamps stay unencrypted so the queue can be
sorted and old sessions purged.

Sessions past `DATA_RETENTION_DAYS` are purged at startup and every six hours. To act by hand:

```bash
python -m app.retention purge                      # delete expired sessions now
python -m app.retention delete SES-XXXXXXXXXXXX    # erase one session everywhere
```

Older installs kept summaries and reviews in plaintext `sessions_store.jsonl` and
`training_data_log.jsonl`. The backend imports them into the encrypted database at startup
(collapsing duplicate summaries) and renames them to `*.imported-<time>`. Delete those files
once you have checked the import, or run `python -m app.retention import-legacy --delete-plaintext`.
Recordings made before this change stay as plain `.wav`/`.mp3` files until they are purged.

## Testing

```bash
pytest                             # backend tests, no models or network needed (ffmpeg required)
python run_benchmarks.py           # crisis gate + evaluator over EN/HI/AR/TL cases (needs Ollama)
python test_tts.py                 # speech synthesis in all four languages
cd frontend && npm run lint
```

GitHub Actions runs `pytest`, the frontend lint and a TypeScript check on every pull request.

## Before deploying

- **Crisis lines:** confirm the helplines for your `DEPLOYMENT_REGION` against an official
  source. The UAE number in particular has not been officially verified.
- **Translations:** have native speakers review the Hindi, Arabic and Tagalog questions,
  consent text and crisis messages.
- **Clinician access:** the single shared token is a stop-gap. Replace it with per-user
  accounts and an access audit log before real patient data reaches the system.
- **Real-model testing:** the pipeline has not yet been tested end to end with the real
  Whisper, Ollama and TTS models on a deployment machine.

## Troubleshooting

- **`Connection refused` on port 11434:** Ollama is not running. Start it with `ollama serve`.
- **`model "qwen2.5:7b" not found`:** run `ollama pull qwen2.5:7b`.
- **No session recording, or `master.wav` missing:** ffmpeg is not on `PATH`.
- **Qdrant "already accessed by another instance" error:** stop the backend before running
  `python -m app.rag_ingest`.
- **No voice in Hindi, Arabic or Tagalog:** Edge-TTS needs internet access. The intake
  continues with text only when synthesis fails.
- **CUDA warnings at startup:** harmless; Whisper falls back to CPU.
- **Clinician routes return 401:** use the token printed in the backend log, or the one you set
  in `CLINICIAN_TOKEN`.
