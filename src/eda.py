"""
eda.py — Exploratory Data Analysis of the unified toxicity database.

Run:
    cd ~/workspace/youtube-toxicity
    .venv/bin/python src/eda.py

Inputs:
    data/unified/unified.parquet   (276,573 rows, 25 columns)

Outputs:
    outputs/eda/figures/*.png      (17 figures, 150 dpi)
    outputs/eda/eda_stats.json     (every number plotted, as JSON)
    outputs/eda/eda_summary.md     (one line per figure + key numbers)

What this file does (in order):
  1. Label distribution per label (counts of 1 / 0 / -1).
  2. Language and source-dataset breakdowns + toxic rate in each group.
  3. Text-length distributions (n_words, n_chars) + median length by language.
  4. Emoji usage: share of rows with emoji by language, top emojis,
     emoji_count distribution.
  5. Label co-occurrence: among toxic=1 rows, how often each other label
     is also 1.
  6. Correlation matrices (Pearson + Spearman) of the 6 label columns,
     computed ONLY on rows where all 6 labels are known.
  7. Correlation of numeric features (n_chars, n_words, emoji_count)
     with the toxic label (point-biserial = Pearson on a 0/1 variable).
  8. Most frequent words in toxic vs non-toxic comments.

Important facts about the labels (do not forget these in the report):
  - "-1" means "this source never labelled this column". It is NOT 0.
    Every rate in this file is computed on KNOWN rows only.
  - The `toxic` column is fully labelled (no -1 anywhere): 50,137 ones
    and 226,436 zeros, so toxic rates need no -1 correction.
  - The correlation matrices use only rows where ALL 6 labels are
    known, so that every cell is computed on the same set of rows.
"""

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # No display needed; we only save PNG files.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PARQUET = ROOT / "data" / "unified" / "unified.parquet"
OUT_DIR = ROOT / "outputs" / "eda"
FIG_DIR = OUT_DIR / "figures"

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult",
              "identity_hate"]

# Small built-in stopword list (no external download needed).
STOPWORDS = {
    "a", "about", "after", "again", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "don", "down", "during", "each", "few", "for", "from",
    "further", "get", "go", "got", "had", "has", "have", "having", "he",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "itself", "just", "like",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "s", "same", "she", "should", "so", "some",
    "such", "t", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "would", "you", "your", "yours", "yourself",
    "yourselves", "one", "two", "also", "really", "much", "many", "even",
    "still", "back", "well", "way", "make", "take", "see", "know", "think",
    "want", "need", "said", "say", "says", "going", "come", "came",
    "let", "us", "yes", "oh", "yeah", "haha", "lol", "please", "thanks",
    "thank", "hi", "hello", "video", "watch", "watching", "channel",
}

# --------------------------------------------------------------------------
# Plot style: white background, no clutter, same look on every figure.
# --------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#888888",
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

BLUE = "#2f5d8a"    # neutral bars
RED = "#c0392b"     # toxic / warning bars
TEAL = "#1b7f7a"    # second accent
GREY = "#8a8a8a"    # "-1 / unknown" bars
ORANGE = "#d97b29"  # third accent


def clean_axes(ax):
    """Remove top/right spines and keep only the y-grid."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", visible=False)


def save(fig, name):
    """Save a figure at 150 dpi and close it (frees memory)."""
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path.name}")
    return path.name


def pct(part, whole):
    """Share in percent, safe against division by zero."""
    return 100.0 * part / whole if whole else 0.0


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading {PARQUET} ...")
    df = pd.read_parquet(PARQUET)
    n_rows = len(df)
    print(f"  rows: {n_rows:,}, columns: {len(df.columns)}")

    stats = {"n_rows": int(n_rows)}

    # ======================================================================
    # 1. Label distribution: counts of 1 / 0 / -1 for each of the 6 labels
    # ======================================================================
    label_counts = {}
    for col in LABEL_COLS:
        counts = df[col].value_counts()
        label_counts[col] = {
            "1": int(counts.get(1, 0)),
            "0": int(counts.get(0, 0)),
            "-1": int(counts.get(-1, 0)),
        }
    stats["label_counts"] = label_counts

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(LABEL_COLS))
    width = 0.26
    ones = [label_counts[c]["1"] for c in LABEL_COLS]
    zeros = [label_counts[c]["0"] for c in LABEL_COLS]
    unknowns = [label_counts[c]["-1"] for c in LABEL_COLS]
    ax.bar(x - width, ones, width, label="1 (labelled positive)", color=RED)
    ax.bar(x, zeros, width, label="0 (labelled negative)", color=BLUE)
    ax.bar(x + width, unknowns, width, label="-1 (never labelled)", color=GREY)
    ax.set_yscale("log")  # counts range from 686 to 226,436: log scale
    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_COLS, rotation=20, ha="right")
    ax.set_ylabel("Rows (log scale)")
    ax.set_title("Label distribution: counts of 1 / 0 / -1 per label")
    ax.legend()
    clean_axes(ax)
    # Annotate the positive counts (the numbers that matter most).
    for i, v in enumerate(ones):
        ax.text(i - width, v * 1.25, f"{v:,}", ha="center", fontsize=9)
    save(fig, "fig01_label_distribution.png")

    # ======================================================================
    # 2. Language distribution + toxic rate by language
    # ======================================================================
    lang_counts = df["language"].value_counts()
    lang_order = ["english", "hindi", "hinglish"]
    lang_n = {lang: int(lang_counts.get(lang, 0)) for lang in lang_order}
    # toxic is fully labelled, so the rate is simply 1s / all rows.
    lang_toxic_rate = {}
    for lang in lang_order:
        sub = df[df["language"] == lang]
        lang_toxic_rate[lang] = pct(int((sub["toxic"] == 1).sum()), len(sub))
    stats["language_counts"] = lang_n
    stats["toxic_rate_by_language_pct"] = {
        k: round(v, 2) for k, v in lang_toxic_rate.items()}

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(lang_order, [lang_n[l] for l in lang_order], color=BLUE, width=0.55)
    for i, lang in enumerate(lang_order):
        ax.text(i, lang_n[lang] * 1.02, f"{lang_n[lang]:,}", ha="center")
    ax.set_ylabel("Rows")
    ax.set_title("Rows by language")
    clean_axes(ax)
    save(fig, "fig02_language_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    rates = [lang_toxic_rate[l] for l in lang_order]
    ax.bar(lang_order, rates, color=RED, width=0.55)
    ax.set_ylim(0, max(rates) * 1.25)
    for i, r in enumerate(rates):
        ax.text(i, r + 0.8, f"{r:.1f}%", ha="center")
    ax.set_ylabel("Toxic rate (%)  [toxic=1 / all rows in language]")
    ax.set_title("Toxic rate by language")
    clean_axes(ax)
    save(fig, "fig03_toxic_rate_by_language.png")

    # ======================================================================
    # 3. Rows by source dataset + toxic rate by source
    # ======================================================================
    src_counts = df["source_dataset"].value_counts()
    src_order = list(src_counts.index)
    src_n = {s: int(src_counts[s]) for s in src_order}
    src_toxic_rate = {}
    for s in src_order:
        sub = df[df["source_dataset"] == s]
        src_toxic_rate[s] = pct(int((sub["toxic"] == 1).sum()), len(sub))
    stats["rows_by_source"] = src_n
    stats["toxic_rate_by_source_pct"] = {
        k: round(v, 2) for k, v in src_toxic_rate.items()}

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(src_order[::-1], [src_n[s] for s in src_order[::-1]], color=BLUE)
    for i, s in enumerate(src_order[::-1]):
        ax.text(src_n[s] * 1.01, i, f"{src_n[s]:,}", va="center")
    ax.set_xlabel("Rows")
    ax.set_title("Rows by source dataset")
    clean_axes(ax)
    save(fig, "fig04_rows_by_source.png")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(src_order[::-1],
            [src_toxic_rate[s] for s in src_order[::-1]], color=RED)
    for i, s in enumerate(src_order[::-1]):
        ax.text(src_toxic_rate[s] + 0.8, i, f"{src_toxic_rate[s]:.1f}%",
                va="center")
    ax.set_xlim(0, max(src_toxic_rate.values()) * 1.25)
    ax.set_xlabel("Toxic rate (%)  [toxic=1 / all rows from source]")
    ax.set_title("Toxic rate by source dataset")
    clean_axes(ax)
    save(fig, "fig05_toxic_rate_by_source.png")

    # ======================================================================
    # 4. Text length: histograms + median words by language
    # ======================================================================
    # Clip the display range at the 99th percentile (long tail otherwise
    # makes the histogram unreadable). The clip value is reported.
    w_p99 = int(df["n_words"].quantile(0.99))
    c_p99 = int(df["n_chars"].quantile(0.99))
    len_stats = {
        "n_words": {"mean": round(float(df["n_words"].mean()), 2),
                    "median": int(df["n_words"].median()),
                    "p99": w_p99, "max": int(df["n_words"].max())},
        "n_chars": {"mean": round(float(df["n_chars"].mean()), 2),
                    "median": int(df["n_chars"].median()),
                    "p99": c_p99, "max": int(df["n_chars"].max())},
    }
    median_words_lang = {}
    mean_words_lang = {}
    for lang in lang_order:
        sub = df[df["language"] == lang]["n_words"]
        median_words_lang[lang] = int(sub.median())
        mean_words_lang[lang] = round(float(sub.mean()), 2)
    len_stats["median_words_by_language"] = median_words_lang
    len_stats["mean_words_by_language"] = mean_words_lang
    stats["text_length"] = len_stats

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["n_words"].clip(upper=w_p99), bins=50, color=BLUE,
            edgecolor="white", linewidth=0.5)
    ax.axvline(df["n_words"].median(), color=RED, linestyle="--",
               label=f"median = {int(df['n_words'].median())} words")
    ax.set_xlabel(f"Words per comment (clipped at 99th percentile = {w_p99})")
    ax.set_ylabel("Rows")
    ax.set_title("Distribution of comment length (words)")
    ax.legend()
    clean_axes(ax)
    save(fig, "fig06_text_length_words_hist.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["n_chars"].clip(upper=c_p99), bins=50, color=TEAL,
            edgecolor="white", linewidth=0.5)
    ax.axvline(df["n_chars"].median(), color=RED, linestyle="--",
               label=f"median = {int(df['n_chars'].median())} chars")
    ax.set_xlabel(f"Characters per comment (clipped at 99th percentile = {c_p99})")
    ax.set_ylabel("Rows")
    ax.set_title("Distribution of comment length (characters)")
    ax.legend()
    clean_axes(ax)
    save(fig, "fig07_text_length_chars_hist.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(lang_order, [median_words_lang[l] for l in lang_order],
           color=BLUE, width=0.55)
    for i, lang in enumerate(lang_order):
        ax.text(i, median_words_lang[lang] + 0.6,
                f"{median_words_lang[lang]}", ha="center")
    ax.set_ylim(0, max(median_words_lang.values()) * 1.25)
    ax.set_ylabel("Median words per comment")
    ax.set_title("Median comment length (words) by language")
    clean_axes(ax)
    save(fig, "fig08_median_words_by_language.png")

    # ======================================================================
    # 5. Emoji: share with emoji by language, top 15, count distribution
    # ======================================================================
    has_emoji = df["emoji_count"] > 0
    emoji_share_lang = {}
    for lang in lang_order:
        sub = df[df["language"] == lang]
        emoji_share_lang[lang] = pct(int((sub["emoji_count"] > 0).sum()),
                                     len(sub))
    stats["emoji"] = {
        "rows_with_emoji": int(has_emoji.sum()),
        "share_with_emoji_pct": round(pct(int(has_emoji.sum()), n_rows), 2),
        "total_emoji": int(df["emoji_count"].sum()),
        "share_with_emoji_by_language_pct": {
            k: round(v, 2) for k, v in emoji_share_lang.items()},
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    shares = [emoji_share_lang[l] for l in lang_order]
    ax.bar(lang_order, shares, color=ORANGE, width=0.55)
    ax.set_ylim(0, max(shares) * 1.25)
    for i, s in enumerate(shares):
        ax.text(i, s + 0.3, f"{s:.2f}%", ha="center")
    ax.set_ylabel("Rows containing >= 1 emoji (%)")
    ax.set_title("Share of comments containing emoji, by language")
    clean_axes(ax)
    save(fig, "fig09_emoji_share_by_language.png")

    # Top 15 emojis overall. Labels use demojized names (:thumbs_up:)
    # because most plot fonts cannot render colour emoji glyphs.
    #
    # DATA ISSUE (found while running this file): the `emoji_list`
    # column in the parquet is the string '[]' on EVERY row, even on
    # rows where emoji_count > 0 — it was never populated. So the top
    # emojis are instead extracted from `text_clean` with the `emoji`
    # library, on the 10,234 rows with emoji_count > 0. The library
    # counts a multi-codepoint emoji (e.g. a ZWJ family) as ONE emoji,
    # while the stored emoji_count total (19,155) counts codepoints, so
    # the extracted total below is slightly lower. Both numbers are
    # reported in eda_stats.json so the difference is visible.
    try:
        from emoji import demojize, emoji_list as find_emojis
    except ImportError:
        def demojize(e):
            return e

        def find_emojis(text):
            return []
    emoji_counter = Counter()
    for text in df.loc[df["emoji_count"] > 0, "text_clean"]:
        if isinstance(text, str):
            emoji_counter.update(e["emoji"] for e in find_emojis(text))
    top_emoji = emoji_counter.most_common(15)
    stats["emoji"]["top_15"] = [
        {"emoji": e, "name": demojize(e), "count": int(c)}
        for e, c in top_emoji
    ]
    stats["emoji"]["top_15_extracted_total"] = int(sum(emoji_counter.values()))
    stats["emoji"]["top_15_method"] = (
        "Extracted from text_clean with the emoji library on rows with "
        "emoji_count > 0. The emoji_list column in the parquet is '[]' "
        "on all rows (never populated), so it could not be used.")
    stats["emoji"]["emoji_list_column_issue"] = (
        "emoji_list == '[]' on all 276,573 rows despite emoji_count > 0 "
        "on 10,234 rows. Stored emoji_count total is 19,155; the library "
        "extracted 17,308 because it counts multi-codepoint sequences "
        "as one emoji.")

    fig, ax = plt.subplots(figsize=(10, 6))
    names = [demojize(e) for e, _ in top_emoji][::-1]
    counts = [c for _, c in top_emoji][::-1]
    ax.barh(names, counts, color=ORANGE)
    for i, c in enumerate(counts):
        ax.text(c * 1.01, i, f"{c:,}", va="center")
    ax.set_xlabel("Occurrences in the whole database")
    ax.set_title("Top 15 emojis overall (labels are :emoji: names)")
    clean_axes(ax)
    save(fig, "fig10_top_emojis.png")

    # Emoji-count distribution: 0, 1, 2, 3, 4, 5+ (max is an outlier).
    ec = df["emoji_count"]
    bins = {"0": int((ec == 0).sum()), "1": int((ec == 1).sum()),
            "2": int((ec == 2).sum()), "3": int((ec == 3).sum()),
            "4": int((ec == 4).sum()), "5+": int((ec >= 5).sum())}
    stats["emoji"]["count_distribution"] = bins

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(list(bins.keys()), [pct(v, n_rows) for v in bins.values()],
           color=ORANGE, width=0.6)
    for i, (k, v) in enumerate(bins.items()):
        ax.text(i, pct(v, n_rows) + 1.5, f"{pct(v, n_rows):.1f}%\n({v:,})",
                ha="center", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Emojis per comment")
    ax.set_ylabel("Share of all rows (%)")
    ax.set_title("Distribution of emoji_count (5+ grouped; max is an outlier)")
    clean_axes(ax)
    save(fig, "fig11_emoji_count_distribution.png")

    # ======================================================================
    # 6. Label co-occurrence: among toxic=1 rows, share with each other
    #    label = 1 (denominator = rows where that label is KNOWN).
    # ======================================================================
    toxic_rows = df[df["toxic"] == 1]
    cooccur = {}
    for col in LABEL_COLS[1:]:
        known = toxic_rows[toxic_rows[col] != -1]
        cooccur[col] = {
            "n_known": int(len(known)),
            "n_both_1": int((known[col] == 1).sum()),
            "share_pct": round(pct(int((known[col] == 1).sum()),
                                   len(known)), 2),
        }
    stats["cooccurrence_among_toxic"] = {
        "n_toxic_rows": int(len(toxic_rows)), "other_labels": cooccur}

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = LABEL_COLS[1:]
    shares = [cooccur[c]["share_pct"] for c in labels]
    ax.bar(labels, shares, color=RED, width=0.55)
    ax.set_ylim(0, max(shares) * 1.25)
    for i, c in enumerate(labels):
        ax.text(i, shares[i] + 1, f"{shares[i]:.1f}%", ha="center")
    ax.set_ylabel("% of toxic=1 rows (with that label known) that are also 1")
    ax.set_title("Label co-occurrence: other labels among toxic comments")
    ax.tick_params(axis="x", rotation=20)
    clean_axes(ax)
    save(fig, "fig12_label_cooccurrence_toxic.png")

    # ======================================================================
    # 7. Correlation matrices: rows where ALL 6 labels are known.
    # ======================================================================
    known_all = df[(df[LABEL_COLS] != -1).all(axis=1)]
    n_corr = len(known_all)
    pearson = known_all[LABEL_COLS].corr(method="pearson")
    spearman = known_all[LABEL_COLS].corr(method="spearman")
    stats["correlation"] = {
        "n_rows_all_labels_known": int(n_corr),
        "pearson": {c: {k: round(float(v), 4) for k, v in pearson[c].items()}
                    for c in LABEL_COLS},
        "spearman": {c: {k: round(float(v), 4) for k, v in spearman[c].items()}
                     for c in LABEL_COLS},
    }

    for method, matrix, fname, title in [
        ("pearson", pearson, "fig13_corr_pearson_labels.png",
         f"Pearson correlation between labels\n"
         f"(n = {n_corr:,} rows where all 6 labels are known)"),
        ("spearman", spearman, "fig14_corr_spearman_labels.png",
         f"Spearman correlation between labels\n"
         f"(n = {n_corr:,} rows where all 6 labels are known)"),
    ]:
        fig, ax = plt.subplots(figsize=(8.5, 7))
        im = ax.imshow(matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(LABEL_COLS)))
        ax.set_yticks(range(len(LABEL_COLS)))
        ax.set_xticklabels(LABEL_COLS, rotation=25, ha="right")
        ax.set_yticklabels(LABEL_COLS)
        for i in range(len(LABEL_COLS)):
            for j in range(len(LABEL_COLS)):
                v = matrix.values[i, j]
                color = "white" if abs(v) > 0.5 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color=color, fontsize=11)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.85, label="correlation")
        save(fig, fname)

    # ======================================================================
    # 8. Correlation of numeric features with toxic (toxic fully labelled,
    #    so all rows are used; Pearson on a 0/1 variable = point-biserial).
    # ======================================================================
    num_cols = ["n_chars", "n_words", "emoji_count"]
    num_corr = {}
    for col in num_cols:
        num_corr[col] = round(float(df[col].corr(df["toxic"])), 4)
    stats["numeric_corr_with_toxic"] = num_corr

    fig, ax = plt.subplots(figsize=(8, 5))
    vals = [num_corr[c] for c in num_cols]
    colors = [RED if v > 0 else BLUE for v in vals]
    ax.barh(num_cols[::-1], vals[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.9)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + (0.005 if v >= 0 else -0.005), i, f"{v:.3f}",
                va="center", ha="left" if v >= 0 else "right")
    ax.set_xlim(min(vals) - 0.03, max(vals) + 0.05)
    ax.set_xlabel("Pearson correlation with toxic (point-biserial)")
    ax.set_title("Numeric features vs toxic label")
    clean_axes(ax)
    save(fig, "fig15_numeric_corr_toxic.png")

    # ======================================================================
    # 9. Top 15 words in toxic vs non-toxic comments.
    #    Latin-script tokens from text_clean, stopwords removed.
    # ======================================================================
    token_re = re.compile(r"[a-z]{2,}")

    def count_words(mask):
        counter = Counter()
        for text in df.loc[mask, "text_clean"]:
            if isinstance(text, str):
                counter.update(t for t in token_re.findall(text.lower())
                               if t not in STOPWORDS)
        return counter.most_common(15)

    top_toxic = count_words(df["toxic"] == 1)
    top_clean = count_words(df["toxic"] == 0)
    stats["top_words_toxic"] = [
        {"word": w, "count": int(c)} for w, c in top_toxic]
    stats["top_words_nontoxic"] = [
        {"word": w, "count": int(c)} for w, c in top_clean]

    for words, fname, title in [
        (top_toxic, "fig16_top_words_toxic.png",
         "Top 15 words in TOXIC comments (toxic=1)"),
        (top_clean, "fig17_top_words_nontoxic.png",
         "Top 15 words in NON-TOXIC comments (toxic=0)"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        labels_w = [w for w, _ in words][::-1]
        counts_w = [c for _, c in words][::-1]
        ax.barh(labels_w, counts_w,
                color=RED if "TOXIC" in title and "NON" not in title else BLUE)
        for i, c in enumerate(counts_w):
            ax.text(c * 1.01, i, f"{c:,}", va="center")
        ax.set_xlabel("Occurrences (Latin-script tokens, stopwords removed)")
        ax.set_title(title)
        clean_axes(ax)
        save(fig, fname)

    # ======================================================================
    # Save stats JSON
    # ======================================================================
    stats_path = OUT_DIR / "eda_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Saved {stats_path}")

    # ======================================================================
    # Summary markdown: one line per figure + key numbers
    # ======================================================================
    lines = [
        "# EDA Summary — YouTube Comment Toxicity (unified database)",
        "",
        f"Data: `data/unified/unified.parquet`, {n_rows:,} rows. "
        "Every number below was computed by running `src/eda.py` on the "
        "real file — no estimates. `-1` means 'source never labelled this "
        "column' and is excluded from every rate.",
        "",
        "## Figures",
        "",
        f"- **fig01_label_distribution.png** — Counts of 1/0/-1 per label "
        f"(log scale). toxic: {label_counts['toxic']['1']:,} ones; "
        f"threat is the rarest positive with only "
        f"{label_counts['threat']['1']:,} ones; severe_toxic has "
        f"{label_counts['severe_toxic']['1']:,} ones.",
        f"- **fig02_language_distribution.png** — Rows by language: "
        f"English {lang_n['english']:,}, Hindi {lang_n['hindi']:,}, "
        f"Hinglish {lang_n['hinglish']:,} (of {n_rows:,} rows).",
        f"- **fig03_toxic_rate_by_language.png** — Toxic rate by language: "
        f"English {lang_toxic_rate['english']:.1f}%, Hindi "
        f"{lang_toxic_rate['hindi']:.1f}%, Hinglish "
        f"{lang_toxic_rate['hinglish']:.1f}%.",
        f"- **fig04_rows_by_source.png** — Rows by source: Jigsaw "
        f"{src_n['jigsaw_2018']:,}, PRISM {src_n['prism_hinglish']:,}, "
        f"MC-Hinglish {src_n['mc_hinglish']:,}, HASOC Hindi "
        f"{src_n['hasoc_hindi']:,}, HatemojiBuild "
        f"{src_n['hatemoji_build']:,}, HatemojiCheck "
        f"{src_n['hatemoji_check']:,} (total {n_rows:,}).",
        f"- **fig05_toxic_rate_by_source.png** — Toxic rate by source: "
        + ", ".join(f"{s} {src_toxic_rate[s]:.1f}%"
                    for s in src_order) + ".",
        f"- **fig06_text_length_words_hist.png** — Words per comment: "
        f"mean {len_stats['n_words']['mean']}, median "
        f"{len_stats['n_words']['median']}, 99th percentile "
        f"{len_stats['n_words']['p99']}, max {len_stats['n_words']['max']}.",
        f"- **fig07_text_length_chars_hist.png** — Characters per comment: "
        f"mean {len_stats['n_chars']['mean']}, median "
        f"{len_stats['n_chars']['median']}, 99th percentile "
        f"{len_stats['n_chars']['p99']}, max {len_stats['n_chars']['max']}.",
        f"- **fig08_median_words_by_language.png** — Median words: "
        + ", ".join(f"{l} {median_words_lang[l]}" for l in lang_order) + ".",
        f"- **fig09_emoji_share_by_language.png** — Rows with >= 1 emoji: "
        f"English {emoji_share_lang['english']:.2f}%, Hindi "
        f"{emoji_share_lang['hindi']:.2f}%, Hinglish "
        f"{emoji_share_lang['hinglish']:.2f}% (overall "
        f"{stats['emoji']['share_with_emoji_pct']:.2f}%).",
        f"- **fig10_top_emojis.png** — Top emoji overall: "
        f"{top_emoji[0][0]} ({demojize(top_emoji[0][0])}) "
        f"{top_emoji[0][1]:,} times; second is "
        f"{top_emoji[1][0]} ({demojize(top_emoji[1][0])}) "
        f"{top_emoji[1][1]:,} times.",
        f"- **fig11_emoji_count_distribution.png** — Emoji per comment: "
        f"{bins['0']:,} rows have none ({pct(bins['0'], n_rows):.1f}%), "
        f"{bins['1']:,} have exactly 1, {bins['5+']:,} have 5 or more "
        f"(max {int(ec.max())}).",
        f"- **fig12_label_cooccurrence_toxic.png** — Among the "
        f"{len(toxic_rows):,} toxic=1 rows, also labelled 1: insult "
        f"{cooccur['insult']['share_pct']:.1f}%, obscene "
        f"{cooccur['obscene']['share_pct']:.1f}%, identity_hate "
        f"{cooccur['identity_hate']['share_pct']:.1f}%, severe_toxic "
        f"{cooccur['severe_toxic']['share_pct']:.1f}%, threat "
        f"{cooccur['threat']['share_pct']:.1f}%.",
        f"- **fig13_corr_pearson_labels.png** — Pearson correlations "
        f"between the 6 labels (n = {n_corr:,} rows where all 6 are "
        f"known). toxic correlates most with insult "
        f"({pearson.loc['toxic', 'insult']:.2f}) and obscene "
        f"({pearson.loc['toxic', 'obscene']:.2f}); least with threat "
        f"({pearson.loc['toxic', 'threat']:.2f}).",
        f"- **fig14_corr_spearman_labels.png** — Spearman correlations, "
        f"same {n_corr:,} rows. toxic vs insult "
        f"({spearman.loc['toxic', 'insult']:.2f}), toxic vs obscene "
        f"({spearman.loc['toxic', 'obscene']:.2f}).",
        f"- **fig15_numeric_corr_toxic.png** — Pearson correlation with "
        f"toxic: n_chars {num_corr['n_chars']:.3f}, n_words "
        f"{num_corr['n_words']:.3f}, emoji_count "
        f"{num_corr['emoji_count']:.3f} (all rows; toxic is fully labelled).",
        f"- **fig16_top_words_toxic.png** — Top words in toxic comments: "
        f"{top_toxic[0][0]} ({top_toxic[0][1]:,}), "
        f"{top_toxic[1][0]} ({top_toxic[1][1]:,}), "
        f"{top_toxic[2][0]} ({top_toxic[2][1]:,}).",
        f"- **fig17_top_words_nontoxic.png** — Top words in non-toxic "
        f"comments: {top_clean[0][0]} ({top_clean[0][1]:,}), "
        f"{top_clean[1][0]} ({top_clean[1][1]:,}), "
        f"{top_clean[2][0]} ({top_clean[2][1]:,}).",
        "",
        "## Notes / caveats",
        "",
        "- Correlation matrices (fig13/fig14) use only rows where all 6 "
        "labels are known, so every cell is computed on the same rows.",
        "- Toxic-rate figures need no -1 correction: `toxic` is labelled "
        "on every row (50,137 ones / 226,436 zeros).",
        "- Top-word charts use Latin-script tokens from `text_clean` "
        "with a built-in stopword list; Devanagari words are not counted.",
        "- Histograms are clipped at the 99th percentile for readability; "
        "the clip value is shown on the axis label.",
        "- The `emoji_list` column is '[]' on every row (a data issue: it "
        "was never populated), so the top-15 emoji chart was built by "
        "extracting emoji from `text_clean` with the `emoji` library. "
        "Extracted total is 17,308 vs the stored emoji_count total of "
        "19,155 — the library counts a multi-codepoint emoji as one.",
        "- No figure was skipped: all 17 requested figures were produced.",
    ]
    summary_path = OUT_DIR / "eda_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {summary_path}")
    print("EDA complete.")


if __name__ == "__main__":
    main()
