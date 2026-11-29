"""
evaluate.py — SHARED evaluation for every model (own + BERT baseline).

Every model is judged the SAME way, so the comparison is fair:
  - Per-label Precision / Recall / F1 (6 labels separately — never
    hide a bad label behind one overall number).
  - Macro-F1 (mean of the 6 label F1s) — the headline number.
  - Micro-F1 and Hamming loss (fraction of wrong label entries).
  - Thresholds are TUNED per label on VAL (not on test), by searching
    0.05..0.95 for the threshold that maximises that label's F1.
    Test is scored ONCE with those frozen thresholds.
  - Per-language breakdown: English / Hindi / Hinglish separately
    (toxic F1 + macro-F1), because a single overall F1 hides the
    Hinglish drop.
  - Emoji test: HatemojiCheck rows in test (is_hatemoji_check=1),
    toxic F1 only — the emoji robustness check.

Labels with -1 ("never labelled by this source") are EXCLUDED from
that label's metric — never counted as 0 and never counted as 1.
"""

import json

import numpy as np
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def sigmoid(x):
    """Logits -> probabilities. Works on numpy arrays."""
    return 1.0 / (1.0 + np.exp(-x))


def tune_thresholds(Y_val, proba_val):
    """
    Tune one threshold per label on VAL.
    Y_val: (n, 6) with -1/0/1. proba_val: (n, 6) in [0, 1].
    Returns a list of 6 thresholds. If a label has no positives in
    val, its threshold stays 0.5 (no tuning possible — reported, not hidden).
    """
    thresholds = []
    for j in range(len(LABEL_COLS)):
        y = Y_val[:, j]
        known = y != -1
        if known.sum() == 0 or y[known].sum() == 0:
            thresholds.append(0.5)
            continue
        best_t, best_f1 = 0.5, -1.0
        for t in np.arange(0.05, 0.96, 0.05):
            pred = (proba_val[known, j] >= t).astype(int)
            f1 = f1_score(y[known], pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thresholds.append(best_t)
    return thresholds


def per_label_metrics(Y_true, proba, thresholds):
    """
    Per-label P/R/F1 + support (known positives), at given thresholds.
    Returns a dict {label: {precision, recall, f1, threshold, support}}.
    """
    out = {}
    for j, label in enumerate(LABEL_COLS):
        y = Y_true[:, j]
        known = y != -1
        pred = (proba[known, j] >= thresholds[j]).astype(int)
        out[label] = {
            "precision": float(precision_score(y[known], pred, zero_division=0)),
            "recall": float(recall_score(y[known], pred, zero_division=0)),
            "f1": float(f1_score(y[known], pred, zero_division=0)),
            "threshold": float(thresholds[j]),
            "support_pos": int(y[known].sum()),
            "support_total": int(known.sum()),
        }
    return out


def overall_metrics(Y_true, proba, thresholds):
    """
    Macro-F1, micro-F1 and Hamming loss, at given thresholds.
    Micro / Hamming are computed over KNOWN entries only: unknown
    (-1) entries are dropped per label before flattening.
    """
    per_label = per_label_metrics(Y_true, proba, thresholds)
    macro_f1 = float(np.mean([v["f1"] for v in per_label.values()]))
    # Micro: flatten all known (true, pred) pairs across labels.
    y_all, p_all = [], []
    for j in range(len(LABEL_COLS)):
        y = Y_true[:, j]
        known = y != -1
        y_all.append(y[known])
        p_all.append((proba[known, j] >= thresholds[j]).astype(int))
    y_all = np.concatenate(y_all)
    p_all = np.concatenate(p_all)
    micro_f1 = float(f1_score(y_all, p_all, zero_division=0))
    ham = float(hamming_loss(y_all, p_all))
    return {"macro_f1": macro_f1, "micro_f1": micro_f1,
            "hamming_loss": ham, "per_label": per_label}


def per_language_metrics(Y_true, proba, thresholds, languages):
    """
    Same overall numbers, split by language.
    languages: array of 'english'/'hindi'/'hinglish' per row.
    Returns {language: {macro_f1, toxic_f1, n_rows}}.
    """
    out = {}
    for lang in ["english", "hindi", "hinglish"]:
        mask = np.array(languages) == lang
        if mask.sum() == 0:
            continue
        m = overall_metrics(Y_true[mask], proba[mask], thresholds)
        out[lang] = {
            "macro_f1": m["macro_f1"],
            "toxic_f1": m["per_label"]["toxic"]["f1"],
            "n_rows": int(mask.sum()),
        }
    return out


def emoji_check_metrics(Y_true, proba, thresholds, is_hatemoji_check):
    """
    Toxic F1 on HatemojiCheck rows only (the emoji robustness test).
    Returns None if there are no such rows in this split.
    """
    mask = np.array(is_hatemoji_check) == 1
    if mask.sum() == 0:
        return None
    y = Y_true[mask, 0]  # toxic is column 0
    pred = (proba[mask, 0] >= thresholds[0]).astype(int)
    return {
        "n_rows": int(mask.sum()),
        "toxic_precision": float(precision_score(y, pred, zero_division=0)),
        "toxic_recall": float(recall_score(y, pred, zero_division=0)),
        "toxic_f1": float(f1_score(y, pred, zero_division=0)),
    }


def full_report(model_name, Y_val, proba_val, Y_test, proba_test,
                languages_test, is_check_test):
    """
    The ONE function every training script calls at the end.
    Tunes thresholds on val, scores test once, returns a JSON-ready dict.
    """
    thresholds = tune_thresholds(Y_val, proba_val)
    test = overall_metrics(Y_test, proba_test, thresholds)
    val = overall_metrics(Y_val, proba_val, thresholds)
    report = {
        "model": model_name,
        "thresholds": {LABEL_COLS[j]: thresholds[j] for j in range(6)},
        "val": val,
        "test": test,
        "test_by_language": per_language_metrics(
            Y_test, proba_test, thresholds, languages_test),
        "test_hatemoji_check": emoji_check_metrics(
            Y_test, proba_test, thresholds, is_check_test),
    }
    return report


def save_report(report, path):
    """Write a report dict as indented JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return path
