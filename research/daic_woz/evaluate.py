"""Scores the app on DAIC-WOZ and trains a recall-first screening model, without touching test
until asked to.

    python -m research.daic_woz.evaluate            # train + dev only (cross-validated)
    python -m research.daic_woz.evaluate --final    # also scores the 47 test sessions, once

Two things are measured:
1. Baseline: today's app, unchanged. A session counts as flagged if the evaluator raised any
   moderate or severe symptom flag (protective factors aside) or any safety flag, or prosody
   flagged flat affect or psychomotor slowing.
2. Screening model: a small logistic regression on the app's prosody numbers, transcript timing
   and evaluator flag counts. Misses are weighted heavier than false alarms. Settings and the
   threshold are chosen by repeated cross-validation on train + dev, then the model is refit on
   train + dev and applied to test.

Test is opened once: --final writes a lock file and refuses to run again without --rerun-test,
because tuning after seeing test results makes them meaningless.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.daic_woz.data import DATA_ROOT, load_labels

PROSODY_FEATURES = ["f0_std_semitones", "pitch_cov_percent", "words_per_minute", "articulation_wpm", "pause_ratio"]
TRANSCRIPT_FEATURES = ["tx_pause_ratio", "tx_mean_pause_s", "tx_mean_latency_s", "tx_words_per_answer", "tx_wpm", "tx_filler_rate"]
EVALUATOR_FEATURES = ["ev_flags", "ev_moderate_plus", "ev_severe", "ev_safety", "ev_affect_mood",
                      "ev_behavior_coping", "ev_somatic", "ev_trauma_stressor", "ev_protective"]
FEATURE_SETS = {
    "voice": PROSODY_FEATURES + TRANSCRIPT_FEATURES,
    "evaluator": EVALUATOR_FEATURES,
    "combined": PROSODY_FEATURES + TRANSCRIPT_FEATURES + EVALUATOR_FEATURES,
}
C_GRID = [0.01, 0.1, 1.0]
MISS_WEIGHTS = [1.0, 3.0, 5.0]


# ---------- statistics ----------

def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% confidence interval for a proportion; stays sensible for small n and 0 or n successes."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def confusion(y: Sequence[int], pred: Sequence[int]) -> Dict[str, int]:
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    return {"tp": int((y & pred).sum()), "fn": int((y & ~pred).sum()),
            "fp": int((~y & pred).sum()), "tn": int((~y & ~pred).sum())}


def threshold_for_recall(y: Sequence[int], scores: Sequence[float], target: float) -> float:
    """The highest score cut-off whose recall is at least the target (fewest false alarms)."""
    y, scores = np.asarray(y, bool), np.asarray(scores, float)
    positives = np.sort(scores[y])[::-1]
    needed = math.ceil(target * len(positives))
    return float(positives[needed - 1]) if needed else float("inf")


# ---------- features ----------

def session_features(record: dict) -> Dict[str, float]:
    f: Dict[str, float] = {}
    pros = record.get("prosody") or {}
    for k in PROSODY_FEATURES:
        f[k] = float(pros.get(k, 0.0))
    for k in TRANSCRIPT_FEATURES:
        f[k] = float(record["transcript_features"].get(k, 0.0))
    f["app_prosody_flag"] = float(bool(pros.get("flat_affect_detected") or pros.get("psychomotor_retardation_risk")))

    ev = record.get("evaluator")
    if ev is not None:
        flags = ev["flags"]
        symptoms = [x for x in flags if x["four_p_factor"] != "protective"]
        f["ev_flags"] = len(symptoms)
        f["ev_moderate_plus"] = sum(x["symptom_severity"] in ("moderate", "severe") for x in symptoms)
        f["ev_severe"] = sum(x["symptom_severity"] == "severe" for x in symptoms)
        f["ev_safety"] = sum(x["safety_risk"] != "none" for x in flags)
        for cluster in ("affect_mood", "behavior_coping", "somatic", "trauma_stressor"):
            f[f"ev_{cluster}"] = sum(x["cluster"] == cluster for x in symptoms)
        f["ev_protective"] = len(flags) - len(symptoms)
    return f


def baseline_flag(f: Dict[str, float]) -> int:
    return int(f.get("ev_moderate_plus", 0) > 0 or f.get("ev_safety", 0) > 0 or f["app_prosody_flag"] > 0)


def load_records(root: str) -> Dict[int, dict]:
    folder = os.path.join(root, "derived", "sessions")
    records = {}
    for name in os.listdir(folder) if os.path.isdir(folder) else []:
        if name.endswith(".json"):
            with open(os.path.join(folder, name)) as fh:
                rec = json.load(fh)
            records[int(rec["session"])] = rec
    return records


# ---------- model ----------

def _model(c: float, miss_weight: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight={0: 1.0, 1: miss_weight}, max_iter=2000))


def out_of_fold_scores(X: np.ndarray, y: np.ndarray, c: float, w: float, repeats: int, seed: int) -> np.ndarray:
    from sklearn.model_selection import RepeatedStratifiedKFold

    total, counts = np.zeros(len(y)), np.zeros(len(y))
    for train_idx, held_idx in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X, y):
        model = _model(c, w).fit(X[train_idx], y[train_idx])
        total[held_idx] += model.predict_proba(X[held_idx])[:, 1]
        counts[held_idx] += 1
    return total / counts


def select_model(X, y, target, repeats, seed) -> dict:
    best = None
    for c in C_GRID:
        for w in MISS_WEIGHTS:
            scores = out_of_fold_scores(X, y, c, w, repeats, seed)
            thr = threshold_for_recall(y, scores, target)
            cm = confusion(y, scores >= thr)
            specificity = cm["tn"] / (cm["tn"] + cm["fp"])
            if best is None or specificity > best["specificity"]:
                best = {"C": c, "miss_weight": w, "threshold": thr, "specificity": specificity, "cm": cm, "scores": scores}
    return best


# ---------- report ----------

def describe(name: str, cm: Dict[str, int]) -> List[str]:
    pos, neg = cm["tp"] + cm["fn"], cm["tn"] + cm["fp"]
    rlo, rhi = wilson(cm["tp"], pos)
    slo, shi = wilson(cm["tn"], neg)
    return [f"| {name} | {cm['tp']}/{pos} = {cm['tp'] / pos:.0%} ({rlo:.0%} to {rhi:.0%}) | {cm['fn']} | "
            f"{cm['tn']}/{neg} = {cm['tn'] / neg:.0%} ({slo:.0%} to {shi:.0%}) | {cm['fp']} |"]


TABLE_HEAD = ["| Model | Recall (95% range) | Missed | Specificity (95% range) | False alarms |", "|---|---|---|---|---|"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DATA_ROOT)
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--repeats", type=int, default=20, help="Cross-validation repeats")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--final", action="store_true", help="Score the test sessions (once)")
    parser.add_argument("--rerun-test", action="store_true", help="Override the one-time test lock")
    args = parser.parse_args(argv)

    labels, records = load_labels(args.root), load_records(args.root)
    if not records:
        print("No cached sessions. Run `python -m research.daic_woz.extract` first.")
        return 1
    feats = {s: session_features(r) for s, r in records.items() if s in labels}
    modes = {r["evaluator"]["mode"] for r in records.values() if r.get("evaluator")}
    without_evaluator = sorted(s for s, r in records.items() if s in labels and not r.get("evaluator"))
    # Evaluator features only mean something if every session has them; a missing one would read as "no flags"
    has_evaluator = bool(modes) and not without_evaluator
    if not has_evaluator:
        feats = {s: {k: v for k, v in f.items() if not k.startswith("ev_")} for s, f in feats.items()}
        if args.final:
            print(f"Not scoring test: {len(without_evaluator)} sessions have no evaluator output yet. Test can only be "
                  "scored once, so finish `python -m research.daic_woz.extract` first.")
            return 2
    sets = {k: v for k, v in FEATURE_SETS.items() if has_evaluator or k == "voice"}

    dev_ids = sorted(s for s in feats if labels[s].split in ("train", "dev"))
    test_ids = sorted(s for s in feats if labels[s].split == "test")
    y_dev = np.array([labels[s].depressed for s in dev_ids], int)

    lines = [f"# DAIC-WOZ screening results ({dt.datetime.now():%Y-%m-%d %H:%M})", "",
             f"Sessions: {len(dev_ids)} train+dev ({int(y_dev.sum())} depressed), {len(test_ids)} test available.",
             f"Depressed = PHQ-8 score >= 10. Evaluator mode: {', '.join(sorted(modes)) or 'not run'}."
             + (" **Mixed modes: Ollama was unreachable for some sessions; re-run those with --force.**" if len(modes) > 1 else ""),
             f"Target recall for the screening model: {args.target_recall:.0%}.",
             (f"**{len(without_evaluator)} sessions have no evaluator output yet, so only voice features are used "
              "and the baseline counts prosody flags alone.**" if without_evaluator and modes else ""), "",
             "## Train + dev (cross-validated, never tuned on test)", ""] + TABLE_HEAD
    lines += describe("Today's app (baseline)", confusion(y_dev, [baseline_flag(feats[s]) for s in dev_ids]))

    chosen = {}
    for name, cols in sets.items():
        X = np.array([[feats[s].get(c, 0.0) for c in cols] for s in dev_ids])
        chosen[name] = select_model(X, y_dev, args.target_recall, args.repeats, args.seed)
        lines += describe(f"Screening model, {name} features (out-of-fold)", chosen[name]["cm"])
    best_name = max(chosen, key=lambda k: chosen[k]["specificity"])
    best = chosen[best_name]
    lines += ["", f"Chosen for test: **{best_name}** (C={best['C']}, miss weight={best['miss_weight']}, "
                  f"threshold={best['threshold']:.3f}), picked on train + dev only.", ""]

    missed = [s for s, sc in zip(dev_ids, best["scores"]) if labels[s].depressed and sc < best["threshold"]]
    lines += ["Missed on train + dev: " + (", ".join(f"{s} (PHQ {labels[s].phq8_score})" for s in missed) or "none"), ""]

    if args.final:
        lock = os.path.join(args.root, "derived", "reports", "test_lock.json")
        if os.path.exists(lock) and not args.rerun_test:
            print(f"Test was already scored (see {lock}). Re-scoring after changes makes the result optimistic; "
                  "pass --rerun-test only if nothing was tuned on the earlier test result.")
            return 2
        cols = sets[best_name]
        X_dev = np.array([[feats[s].get(c, 0.0) for c in cols] for s in dev_ids])
        X_test = np.array([[feats[s].get(c, 0.0) for c in cols] for s in test_ids])
        y_test = np.array([labels[s].depressed for s in test_ids], int)
        model = _model(best["C"], best["miss_weight"]).fit(X_dev, y_dev)
        test_scores = model.predict_proba(X_test)[:, 1]
        lines += ["## Test (47 sessions, scored once)", ""] + TABLE_HEAD
        lines += describe("Today's app (baseline)", confusion(y_test, [baseline_flag(feats[s]) for s in test_ids]))
        lines += describe(f"Screening model ({best_name})", confusion(y_test, test_scores >= best["threshold"]))
        test_missed = [s for s, sc in zip(test_ids, test_scores) if labels[s].depressed and sc < best["threshold"]]
        lines += ["", "Missed on test: " + (", ".join(f"{s} (PHQ {labels[s].phq8_score})" for s in test_missed) or "none"), ""]
        os.makedirs(os.path.dirname(lock), exist_ok=True)
        with open(lock, "w") as fh:
            json.dump({"scored_at": dt.datetime.now().isoformat(), "model": best_name, "C": best["C"],
                       "miss_weight": best["miss_weight"], "threshold": best["threshold"]}, fh, indent=1)

    lines += ["## Caveats", "",
              "- English, US lab recordings with a head-mounted mic; not evidence for Hindi, Arabic or Filipino.",
              "- The label is a self-reported PHQ-8 score, not a clinical diagnosis.",
              "- PHQ-8 has no self-harm question, so these numbers say nothing about the crisis screen.",
              "- Answers to Ellie's direct depression questions are dropped from the evaluator input by default.",
              "- Ranges are 95% Wilson intervals; with 14 depressed people in test each miss moves recall by 7 points."]

    report = "\n".join(lines) + "\n"
    out = os.path.join(args.root, "derived", "reports", f"report_{dt.datetime.now():%Y%m%d_%H%M%S}.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(report)
    print(report)
    print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
