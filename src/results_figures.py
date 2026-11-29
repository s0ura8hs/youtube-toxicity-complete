"""
results_figures.py — per-model result figures for the report (Chapter 7).

Reads the SAVED test/val probabilities (outputs/proba_<model>_{test,val}.npy)
and the SAVED val-tuned thresholds (outputs/results_<model>.json), and draws,
for each of the 3 own models (TF-IDF+LR, CNN, BiLSTM+Attention):
  1. Confusion matrices — one panel per label (test split, tuned threshold).
     Rows where the label is -1 (source never labelled it) are excluded.
  2. ROC curves — one line per label (test split), with AUC in the legend.
  3. Precision-recall curves — one line per label (test split), with AP.
  4. F1 vs threshold curves — one line per label (VAL split), with a dot at
     the chosen threshold. This is the figure that shows HOW the thresholds
     in results_*.json were picked.

Also prints a verification table: test macro-F1 recomputed from the saved
probabilities at the tuned thresholds must match the numbers in
results_*.json (TF-IDF 0.633, CNN 0.576, BiLSTM 0.574). If they do not match,
something is wrong — say so, do not hide it.

Run:  .venv/bin/python src/results_figures.py
      (from ~/workspace/youtube-toxicity/)
Figures go to outputs/results_figures/ (PNG, 150 dpi).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "results_figures"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
MODELS = [("tfidf", "tfidf_lr", "TF-IDF + Logistic Regression"),
          ("cnn", "cnn", "CNN"),
          ("bilstm", "bilstm", "BiLSTM + Attention")]

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def load_labels(split):
    """True labels for a split. Returns (n, 6) int array with -1 kept."""
    df = pd.read_parquet(ROOT / "data" / "unified" / f"unified_{split}.parquet",
                         columns=LABELS)
    return df[LABELS].to_numpy()


def f1_at_thresholds(y_true, proba, thresholds):
    """Per-label F1 at the tuned thresholds (known rows only)."""
    out = {}
    for j, lab in enumerate(LABELS):
        known = y_true[:, j] != -1
        pred = (proba[known, j] >= thresholds[lab]).astype(int)
        out[lab] = f1_score(y_true[known, j], pred, zero_division=0)
    return out


def fig_confusion(model_key, model_name, y_true, proba, thresholds):
    """Six confusion-matrix panels, one per label, at the tuned threshold."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for j, lab in enumerate(LABELS):
        ax = axes.flat[j]
        known = y_true[:, j] != -1
        pred = (proba[known, j] >= thresholds[lab]).astype(int)
        cm = confusion_matrix(y_true[known, j], pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{cm[a, b]:,}", ha="center", va="center",
                        color="white" if cm[a, b] > cm.max() / 2 else "black")
        ax.set_title(f"{lab} (thr {thresholds[lab]:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["0", "1"]); ax.set_yticklabels(["0", "1"])
    fig.suptitle(f"{model_name} — confusion matrices (test, n=31,193)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / f"cm_{model_key}.png")
    plt.close(fig)


def fig_roc(model_key, model_name, y_true, proba):
    """One ROC curve per label, AUC in the legend."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC 0.50)")
    for j, lab in enumerate(LABELS):
        known = y_true[:, j] != -1
        if y_true[known, j].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true[known, j], proba[known, j])
        a = roc_auc_score(y_true[known, j], proba[known, j])
        ax.plot(fpr, tpr, lw=1.5, label=f"{lab} (AUC {a:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{model_name} — ROC curves (test)")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(OUT / f"roc_{model_key}.png")
    plt.close(fig)


def fig_pr(model_key, model_name, y_true, proba):
    """One precision-recall curve per label, average precision in the legend."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for j, lab in enumerate(LABELS):
        known = y_true[:, j] != -1
        if y_true[known, j].sum() == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_true[known, j], proba[known, j])
        ap = average_precision_score(y_true[known, j], proba[known, j])
        base = y_true[known, j].mean()
        ax.plot(rec, prec, lw=1.5, label=f"{lab} (AP {ap:.3f}, base {base:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{model_name} — precision-recall curves (test)")
    ax.legend(fontsize=9, loc="lower left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(OUT / f"pr_{model_key}.png")
    plt.close(fig)


def fig_f1_threshold(model_key, model_name, y_val, proba_val, thresholds):
    """F1 vs threshold on VAL (where thresholds were tuned), dot at chosen."""
    grid = np.arange(0.05, 0.96, 0.05)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for j, lab in enumerate(LABELS):
        ax = axes.flat[j]
        known = y_val[:, j] != -1
        f1s = []
        for t in grid:
            pred = (proba_val[known, j] >= t).astype(int)
            f1s.append(f1_score(y_val[known, j], pred, zero_division=0))
        ax.plot(grid, f1s, marker="o", ms=3, lw=1.5)
        ax.axvline(thresholds[lab], color="red", ls="--", lw=1)
        ax.plot(thresholds[lab],
                f1_score(y_val[known, j],
                         (proba_val[known, j] >= thresholds[lab]).astype(int),
                         zero_division=0),
                "ro", ms=5)
        ax.set_title(f"{lab} (chosen {thresholds[lab]:.2f})")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("F1")
        ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{model_name} — F1 vs threshold (validation, n=27,264)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / f"f1_threshold_{model_key}.png")
    plt.close(fig)


def main():
    print("=== Results figures (Chapter 7) ===")
    y_test = load_labels("test")
    y_val = load_labels("val")
    print(f"test labels {y_test.shape}, val labels {y_val.shape}")
    for proba_key, results_key, model_name in MODELS:
        proba_test = np.load(ROOT / "outputs" / f"proba_{proba_key}_test.npy")
        proba_val = np.load(ROOT / "outputs" / f"proba_{proba_key}_val.npy")
        res = json.load(open(ROOT / "outputs" / f"results_{results_key}.json"))
        thresholds = {k: float(v) for k, v in res["thresholds"].items()}
        # Verification: recompute test macro-F1 at tuned thresholds.
        f1s = f1_at_thresholds(y_test, proba_test, thresholds)
        macro = float(np.mean(list(f1s.values())))
        stored = res["test"]["macro_f1"]
        status = "MATCH" if abs(macro - stored) < 0.005 else "MISMATCH — CHECK"
        print(f"{model_name}: recomputed test macro-F1 {macro:.4f} "
              f"vs stored {stored:.4f} [{status}]")
        print(f"  per-label F1: " +
              ", ".join(f"{k} {v:.3f}" for k, v in f1s.items()))
        fig_confusion(proba_key, model_name, y_test, proba_test, thresholds)
        fig_roc(proba_key, model_name, y_test, proba_test)
        fig_pr(proba_key, model_name, y_test, proba_test)
        fig_f1_threshold(proba_key, model_name, y_val, proba_val, thresholds)
        print(f"  wrote cm_{proba_key}.png, roc_{proba_key}.png, "
              f"pr_{proba_key}.png, f1_threshold_{proba_key}.png")
    print(f"All figures in {OUT}")


if __name__ == "__main__":
    main()
