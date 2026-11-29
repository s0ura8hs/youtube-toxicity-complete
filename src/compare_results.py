"""
compare_results.py — ONE comparison table from all results files.

Run:  .venv/bin/python src/compare_results.py
      (after at least one training script has run)

Reads outputs/results_*.json and prints:
  - Test macro-F1 / micro-F1 / Hamming loss per model
  - Per-label test F1 per model (side by side)
  - Test macro-F1 by language per model
  - HatemojiCheck toxic F1 per model

The MuRIL row is ALWAYS labelled PRETRAINED BASELINE.
Missing files are skipped (not faked as zero).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

# Display order: own models first, pretrained baseline LAST.
ORDER = ["tfidf_lr_own", "cnn_own", "bilstm_own", "muril_baseline_PRETRAINED"]
FILES = {
    "tfidf_lr_own": OUT / "results_tfidf_lr.json",
    "cnn_own": OUT / "results_cnn.json",
    "bilstm_own": OUT / "results_bilstm.json",
    "muril_baseline_PRETRAINED": OUT / "results_muril_BASELINE.json",
}


def load_reports():
    """Load every results file that exists. Returns {model: report}."""
    reports = {}
    for model, path in FILES.items():
        if path.exists():
            reports[model] = json.loads(path.read_text(encoding="utf-8"))
        else:
            print(f"  (missing, skipped: {path.name})")
    return reports


def main():
    print("=== Model comparison (TEST split, thresholds tuned on VAL) ===\n")
    reports = load_reports()
    if not reports:
        print("No results files found yet. Run a training script first.")
        return 1
    # Order: own models first, baseline last; unknown models after those.
    ordered = [m for m in ORDER if m in reports] + \
              [m for m in reports if m not in ORDER]

    # --- Headline table -------------------------------------------------
    print(f"{'model':28s} {'macro-F1':>9s} {'micro-F1':>9s} {'Hamming':>8s}  train rows")
    for model in ordered:
        r = reports[model]
        t = r["test"]
        n_train = r.get("training", {}).get("train_rows_used", "?")
        tag = "  <-- PRETRAINED BASELINE, comparison only" \
            if "PRETRAINED" in model or "BASELINE" in model else ""
        print(f"{model:28s} {t['macro_f1']:9.4f} {t['micro_f1']:9.4f} "
              f"{t['hamming_loss']:8.4f}  {n_train}{tag}")

    # --- Per-label F1 ----------------------------------------------------
    print("\nPer-label TEST F1 (tuned thresholds):")
    print(f"{'label':14s}" + "".join(f"{m:>24s}" for m in ordered))
    for label in LABELS:
        row = f"{label:14s}"
        for model in ordered:
            row += f"{reports[model]['test']['per_label'][label]['f1']:24.4f}"
        print(row)

    # --- By language ------------------------------------------------------
    print("\nTEST macro-F1 by language:")
    print(f"{'language':10s}" + "".join(f"{m:>24s}" for m in ordered))
    for lang in ["english", "hindi", "hinglish"]:
        row = f"{lang:10s}"
        for model in ordered:
            d = reports[model].get("test_by_language", {}).get(lang, {})
            row += f"{d.get('macro_f1', float('nan')):24.4f}"
        print(row)

    # --- Emoji test --------------------------------------------------------
    print("\nHatemojiCheck TEST toxic F1 (emoji robustness):")
    for model in ordered:
        d = reports[model].get("test_hatemoji_check") or {}
        print(f"  {model:28s} {d.get('toxic_f1', float('nan')):.4f} "
              f"(n={d.get('n_rows', '?')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
