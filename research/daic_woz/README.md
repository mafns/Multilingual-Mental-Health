# DAIC-WOZ evaluation

Measures how many depressed people today's app misses on the DAIC-WOZ interviews, and trains a small recall-first screening model on top of the app's own outputs. Nothing here changes `app/`.

## 1. Put the data in place

The dataset is licensed for research use and must never be committed. `data/` is in `.gitignore`.

```
data/daic-woz/
  docs/        DAICWOZDepression_Documentation_AVEC2017.pdf
  labels/      train_split_Depression_AVEC2017.csv
               dev_split_Depression_AVEC2017.csv
               test_split_Depression_AVEC2017.csv
               full_test_split.csv
  raw/300_P/   300_AUDIO.wav  300_TRANSCRIPT.csv  (300_COVAREP.csv  300_FORMANT.csv optional)
  raw/301_P/   ...
  derived/     written by the scripts
```

The `CLNF_*` face files are not used. `python research/daic_woz/clean_raw.py` lists them and `--delete` removes them (about 80 GB). Set `DAIC_WOZ_ROOT` to use a folder elsewhere.

## 2. Run today's app on every session

From the repository root, with the app's requirements and `scikit-learn` installed and Ollama running as for the app:

```
pip install -r research/daic_woz/requirements.txt
python -m research.daic_woz.extract
```

Each session is cached in `data/daic-woz/derived/sessions/<id>.json`, so the run can be stopped and resumed. `--evaluator rules` uses the app's keyword fallback without Ollama; `--sessions 300 301` limits the run. Answers to Ellie's direct depression questions ("have you been diagnosed with depression", "do you feel down") are left out of the evaluator's input unless `--keep-direct` is passed, because the app's own interview doesn't ask that way.

The app's evaluator splits a long interview into parts of about 6,000 characters (`EVALUATOR_MAX_DIALOGUE_CHARS`) and asks the LLM about each part separately, because one call over a whole interview often ran out of room on the 3B model. Each part gets `--llm-timeout` seconds (default 300). A session that runs over, or finds Ollama down, is skipped: its voice results are saved and the next run retries only the evaluator. `evaluate --final --skip-missing` scores test without sessions that never finished, and lists them in the report.

### Short on time

The evaluator takes minutes per session on a laptop. The test report only needs it on the 47 test sessions; the screening model can be trained on voice features alone:

```
python -m research.daic_woz.extract --evaluator none --workers 4   # voice for all 189, 4 at a time
python -m research.daic_woz.extract --split test                   # evaluator for test only
python -m research.daic_woz.evaluate --final
```

### Combined voice + text model

The evaluator and combined feature sets are only tried when every train, dev and test session has evaluator output, so run the evaluator on all 189 sessions, not just test. Sessions cached before the pause detector and evaluator fixes hold the old numbers, so rerun them with `--force`:

```
python -m research.daic_woz.extract --force --cooldown 5
python -m research.daic_woz.evaluate --final --rerun-test
```

`--rerun-test` is needed because test was already scored once. These fixes were prompted by what the first test run showed, so report the new test numbers next to the first ones, not in place of them.

## 3. Score it

```
python -m research.daic_woz.evaluate          # train + dev, cross-validated
python -m research.daic_woz.evaluate --final  # adds the 47 test sessions, once
```

Reports go to `data/daic-woz/derived/reports/`. They compare:

- **Today's app**: flagged if the evaluator raised any moderate or severe symptom, or any safety flag, or prosody flagged flat affect or slowing.
- **Today's app OR screening model**: flags a person if either does. Fixed in advance as the recall-first combination, not tuned.
- **Screening model**: logistic regression on prosody, transcript timing and evaluator flag counts, with misses weighted up to 5x a false alarm. Settings, feature set and threshold (default: at least 90% recall) are chosen by repeated 5-fold cross-validation on train + dev only, then the model is refit on train + dev and applied to test.

Every row also has a **net gain per 100 people**, which puts safety (catching depressed people) and utility (not flagging well people) on one scale: people caught minus false alarms divided by `--harm-ratio`, per 100 people. `--harm-ratio` (default 5) is how many false alarms one missed depressed person is judged to be worth; agree it with a clinician rather than tuning it. Flagging nobody scores 0. The test section also shows net gain at ratios 2 to 20 next to "flag everyone", since a model is only worth using at a ratio where it beats both. To add these columns to a test run you already did, rerun with `--final --rerun-test`: nothing is re-tuned, so the numbers are unchanged.

`--final` writes `test_lock.json` and refuses to score test again, because tuning after looking at test results makes them optimistic.

## Checking pause detection

```
python -m research.daic_woz.pause_benchmark --sessions 300 301 302
```

Compares the pauses `app/prosody.py` finds in each answer with the gaps between transcript lines (transcribers start a new line at a pause): how many gaps it finds, how many pauses it reports inside a line (an upper bound on false pauses), and pause ratio next to the transcript's. On session 300 the current detector finds 19 of 26 gaps with 5 in-line pauses; the plain noise-floor version found the same 19 with 12 in-line pauses. Most missed gaps have speech-level sound in them, so the transcript times are likely off there.

## What the numbers do and don't show

- English, US participants, lab head-mounted microphone. Not evidence for Hindi, Arabic or Filipino.
- "Depressed" is PHQ-8 >= 10, a self-report score, recomputed from the score (the shipped binary label is wrong for session 409).
- PHQ-8 has no self-harm item, so this says nothing about the crisis screen.
- 14 depressed people in test: each miss moves recall by 7 points, so the report gives 95% ranges.
- Pause detection on this audio relies on the noise-floor and speech-band rules in `app/prosody.py`, since gaps are only ~10 dB below speech. The transcript timing features (`tx_*`) are kept as a cross-check.
