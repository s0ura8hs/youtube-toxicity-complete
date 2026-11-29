"""
train_tfidf.py — train OWN model 1: TF-IDF + Logistic Regression.

Run:  .venv/bin/python src/train_tfidf.py

Trains on the FULL train split (218,116 rows) — TF-IDF+LR is fast
enough on CPU for the full data, so no subsampling is needed here.
(That is different from the deep models: see train_deep.py.)

Inputs:  data/unified/unified_train/val/test.parquet
Outputs:
  models/tfidf_vectorizer.pkl   (fitted TF-IDF, vocab from train only)
  models/tfidf_lr.pkl           (list of 6 Logistic Regressions)
  outputs/results_tfidf_lr.json (val + test report, thresholds tuned on val)
  outputs/proba_tfidf_val.npy / proba_tfidf_test.npy (for re-evaluation)

Labels: -1 rows are excluded per label (see models/tfidf_lr.py).
Text: text_demojized (emoji are :name: words for TF-IDF).
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import full_report, save_report  # noqa: E402
from models.tfidf_lr import (  # noqa: E402
    LABEL_COLS,
    predict_proba,
    top_words,
    train_tfidf_lr_per_label,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MODELS = ROOT / "models"


def load_split(name):
    """Load one unified split parquet, return (texts, Y, languages, is_check)."""
    df = pd.read_parquet(ROOT / "data" / "unified" / f"unified_{name}.parquet")
    texts = df["text_demojized"].fillna("").tolist()
    Y = df[LABEL_COLS].to_numpy(dtype=int)
    return texts, Y, df["language"].tolist(), df["is_hatemoji_check"].to_numpy()


def main():
    t0 = time.time()
    print("=== Train TF-IDF + Logistic Regression (OWN, full train) ===")
    X_train, Y_train, _, _ = load_split("train")
    X_val, Y_val, _, _ = load_split("val")
    X_test, Y_test, lang_test, check_test = load_split("test")
    print(f"  train {len(X_train):,} / val {len(X_val):,} / test {len(X_test):,}")

    print("Training 6 Logistic Regressions (one per label) ...")
    vectorizer, models = train_tfidf_lr_per_label(X_train, Y_train)
    print(f"  TF-IDF features: {len(vectorizer.vocabulary_):,}")
    print(f"  train time: {time.time() - t0:.1f}s")

    # Save the fitted models (pickle is fine for sklearn objects).
    with open(MODELS / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(MODELS / "tfidf_lr.pkl", "wb") as f:
        pickle.dump(models, f)
    print(f"Saved: {MODELS / 'tfidf_vectorizer.pkl'} and tfidf_lr.pkl")

    # Predict probabilities on val (for threshold tuning) and test.
    print("Predicting val + test ...")
    proba_val = predict_proba(vectorizer, models, X_val)
    proba_test = predict_proba(vectorizer, models, X_test)
    np.save(OUT / "proba_tfidf_val.npy", proba_val)
    np.save(OUT / "proba_tfidf_test.npy", proba_test)

    # Full report: thresholds tuned on val, test scored once.
    report = full_report("tfidf_lr_own", Y_val, proba_val, Y_test, proba_test,
                         lang_test, check_test)
    # Add interpretability: top words per label, for the report.
    report["top_words"] = {label: top_words(vectorizer, models, label, n=15)
                           for label in LABEL_COLS}
    save_report(report, OUT / "results_tfidf_lr.json")
    print(f"Saved: {OUT / 'results_tfidf_lr.json'}")
    print(f"  TEST macro-F1: {report['test']['macro_f1']:.4f}  "
          f"micro-F1: {report['test']['micro_f1']:.4f}")
    for label, m in report["test"]["per_label"].items():
        print(f"    {label:14s} F1 {m['f1']:.3f}  P {m['precision']:.3f}  "
              f"R {m['recall']:.3f}  (thr {m['threshold']:.2f}, n_pos {m['support_pos']:,})")
    print(f"  Test by language: {report['test_by_language']}")
    print(f"  HatemojiCheck toxic F1: {report['test_hatemoji_check']}")
    print(f"Total time: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
