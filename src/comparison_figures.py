"""
comparison_figures.py — model-comparison figures for the report (Chapter 8).

Reads the SAVED results (outputs/results_*.json) — nothing is hardcoded —
and draws:
  1. cmp_f1_by_label.png — grouped bars: per-label F1 for the 3 models.
  2. cmp_overall.png — two panels: macro/micro F1 (higher better) and
     Hamming loss (lower better) for the 3 models.
  3. cmp_language.png — grouped bars: toxic F1 by language (English, Hindi,
     Hinglish) for the 3 models, with the test row counts in the caption.

Run:  .venv/bin/python src/comparison_figures.py
      (from ~/workspace/youtube-toxicity/)
Figures go to outputs/comparison_figures/ (PNG, 150 dpi).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "comparison_figures"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
MODELS = [("tfidf_lr", "TF-IDF + LR", "#1f77b4"),
          ("cnn", "CNN", "#ff7f0e"),
          ("bilstm", "BiLSTM + Attn", "#2ca02c")]

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def load():
    data = {}
    for key, name, color in MODELS:
        r = json.load(open(ROOT / "outputs" / f"results_{key}.json"))
        data[key] = {"name": name, "color": color, "results": r}
    return data


def fig_f1_by_label(data):
    x = np.arange(len(LABELS))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (key, name, color) in enumerate(MODELS):
        f1s = [data[key]["results"]["test"]["per_label"][lab]["f1"] for lab in LABELS]
        ax.bar(x + (i - 1) * w, f1s, w, label=name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=20, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("Per-label F1 on the test split (31,193 rows) — three own models")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cmp_f1_by_label.png")
    plt.close(fig)


def fig_overall(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    names = [data[k]["name"] for k, _, _ in MODELS]
    colors = [data[k]["color"] for k, _, _ in MODELS]
    macro = [data[k]["results"]["test"]["macro_f1"] for k, _, _ in MODELS]
    micro = [data[k]["results"]["test"]["micro_f1"] for k, _, _ in MODELS]
    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w / 2, macro, w, label="Macro-F1", color="#1f77b4")
    axes[0].bar(x + w / 2, micro, w, label="Micro-F1", color="#7fb3d5")
    for xi, v in zip(x - w / 2, macro):
        axes[0].text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    for xi, v in zip(x + w / 2, micro):
        axes[0].text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names)
    axes[0].set_ylabel("F1"); axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Macro-F1 and micro-F1 (higher is better)")
    axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
    ham = [data[k]["results"]["test"]["hamming_loss"] for k, _, _ in MODELS]
    axes[1].bar(names, ham, color=colors)
    for xi, v in zip(x, ham):
        axes[1].text(xi, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)
    axes[1].set_ylabel("Hamming loss"); axes[1].set_ylim(0, 0.07)
    axes[1].set_title("Hamming loss (lower is better)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Overall test scores — three own models", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "cmp_overall.png")
    plt.close(fig)


def fig_language(data):
    langs = ["english", "hindi", "hinglish"]
    lang_names = ["English\n(n=28,245)", "Hindi\n(n=1,558)", "Hinglish\n(n=1,390)"]
    x = np.arange(len(langs))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (key, name, color) in enumerate(MODELS):
        vals = [data[key]["results"]["test_by_language"][lg]["toxic_f1"] for lg in langs]
        ax.bar(x + (i - 1) * w, vals, w, label=name, color=color)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(lang_names)
    ax.set_ylabel("Toxic F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("Toxic F1 by language on the test split — three own models")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cmp_language.png")
    plt.close(fig)


def main():
    print("=== Comparison figures (Chapter 8) ===")
    data = load()
    fig_f1_by_label(data)
    fig_overall(data)
    fig_language(data)
    for f in sorted(OUT.glob("*.png")):
        print(f"  wrote {f.name}")
    print(f"All figures in {OUT}")


if __name__ == "__main__":
    main()
