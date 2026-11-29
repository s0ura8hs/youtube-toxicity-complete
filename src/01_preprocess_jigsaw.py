"""
01_preprocess_jigsaw.py — English multi-label data (Jigsaw 2018).

Run:  .venv/bin/python src/01_preprocess_jigsaw.py
      (from ~/workspace/youtube-toxicity, after src/download_data.py)

Input  (data/raw/):
    jigsaw_train.csv.gz       — 159,571 rows, 8 cols
    jigsaw_test.csv.gz        — 153,164 rows, 2 cols (id, comment_text)
    jigsaw_test_labels.csv.gz — same ids, 7 cols (id + 6 labels)

Output (data/processed/):
    jigsaw_train_clean.parquet
    jigsaw_test_clean.parquet   (test + test_labels joined on id)
    outputs/stats_jigsaw.json

Labels (all 0/1, independent — one comment can have several):
    toxic, severe_toxic, obscene, threat, insult, identity_hate
    + is_toxic_any (1 if ANY of the six is 1)
    + n_labels     (how many of the six are 1)

Cleaning (see src/common.py for the shared rules):
    1. text_raw = comment_text exactly as downloaded.
    2. text_clean / text_demojized / emoji_list = clean_text(text_raw).
       Emoji are KEPT. URLs removed, @user masked, #tag -> tag.
    3. Drop rows with empty text after cleaning.
    4. Drop exact duplicate text_clean rows (keep first).
    5. Test set: rows whose id is "-1" in test_labels.csv have NO gold
       label (Kaggle withheld them). They are dropped from the labelled
       test set and the count is reported — never treated as "not toxic".
"""

import sys
from pathlib import Path

import pandas as pd

# Allow "from common import ..." when run as `python src/01_...py`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    add_text_features,
    clean_text,
    dedup_by_text,
    detect_language,
    detect_script,
    drop_bad_rows,
    label_counts,
    write_stats,
)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def clean_frame(df, source_split):
    """
    Apply the shared cleaning to ONE Jigsaw dataframe.
    Returns the cleaned dataframe with the standard columns.
    """
    df = df.copy()
    # --- 1. Keep the raw text for audit -------------------------------
    df["text_raw"] = df["comment_text"].astype(str)
    # --- 2. Shared cleaning: returns 3 new columns at once -----------
    cleaned = df["text_raw"].apply(clean_text)
    df["text_clean"] = [c[0] for c in cleaned]
    df["text_demojized"] = [c[1] for c in cleaned]
    df["emoji_list"] = [c[2] for c in cleaned]
    # --- 3. Language / script (Jigsaw is English, but verify it) -----
    df["language"] = df["text_clean"].apply(lambda t: detect_language(t, "english"))
    df["script"] = df["text_clean"].apply(detect_script)
    # --- 4. Derived size / emoji features ------------------------------
    df = add_text_features(df)
    # --- 5. Multi-label helpers ----------------------------------------
    for col in LABEL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    if all(c in df.columns for c in LABEL_COLS):
        df["is_toxic_any"] = (df[LABEL_COLS].sum(axis=1) > 0).astype(int)
        df["n_labels"] = df[LABEL_COLS].sum(axis=1).astype(int)
    df["source_dataset"] = "jigsaw_2018"
    df["source_split"] = source_split
    return df


def main():
    print("=== 01 — Jigsaw 2018 (English, multi-label) ===")

    # ---- TRAIN ---------------------------------------------------------
    train_path = RAW / "jigsaw_train.csv.gz"
    print(f"Reading {train_path} ...")
    train = pd.read_csv(train_path)
    n_train_raw = len(train)
    print(f"  raw train rows: {n_train_raw:,}, columns: {list(train.columns)}")

    train = clean_frame(train, "train")
    train, n_dropped_empty = drop_bad_rows(train)
    print(f"  dropped {n_dropped_empty:,} empty rows after cleaning")
    train, n_dedup = dedup_by_text(train)
    print(f"  dropped {n_dedup:,} exact-duplicate comments")
    print(f"  clean train rows: {len(train):,}")

    # ---- TEST (+ labels, joined on id) ---------------------------------
    test = pd.read_csv(RAW / "jigsaw_test.csv.gz")
    labels = pd.read_csv(RAW / "jigsaw_test_labels.csv.gz")
    n_test_raw = len(test)
    print(f"\nReading test: {n_test_raw:,} rows, labels file: {len(labels):,} rows")
    # Join: test has the text, test_labels has the 6 gold labels.
    test = test.merge(labels, on="id", how="left")
    # Kaggle's test_labels uses -1 = "label withheld". Those rows have
    # NO gold label and must NOT be counted as clean / not-toxic.
    n_withheld = int((test[LABEL_COLS] == -1).any(axis=1).sum())
    print(f"  rows with withheld labels (-1): {n_withheld:,} — dropping them")
    test = test[~(test[LABEL_COLS] == -1).any(axis=1)].copy()
    test = clean_frame(test, "test")
    test, n_test_empty = drop_bad_rows(test)
    test, n_test_dedup = dedup_by_text(test)
    print(f"  dropped {n_test_empty:,} empty, {n_test_dedup:,} duplicates")
    print(f"  clean test rows: {len(test):,}")

    # ---- Save -----------------------------------------------------------
    # Keep only the columns the combine step needs, in a fixed order.
    keep_cols = (
        ["id", "text_raw", "text_clean", "text_demojized", "emoji_list",
         "language", "script", "n_chars", "n_words", "emoji_count",
         "source_dataset", "source_split"]
        + LABEL_COLS + ["is_toxic_any", "n_labels"]
    )
    train_out = OUT / "jigsaw_train_clean.parquet"
    test_out = OUT / "jigsaw_test_clean.parquet"
    train[keep_cols].to_parquet(train_out, index=False)
    test[keep_cols].to_parquet(test_out, index=False)
    print(f"\nSaved: {train_out} ({len(train):,} rows)")
    print(f"Saved: {test_out} ({len(test):,} rows)")

    # ---- Stats (evidence for the README) -------------------------------
    stats = {
        "dataset": "jigsaw_2018",
        "language": "english",
        "train_raw_rows": int(n_train_raw),
        "train_clean_rows": int(len(train)),
        "train_dropped_empty": int(n_dropped_empty),
        "train_dropped_duplicates": int(n_dedup),
        "test_raw_rows": int(n_test_raw),
        "test_withheld_labels_dropped": int(n_withheld),
        "test_clean_rows": int(len(test)),
        "test_dropped_empty": int(n_test_empty),
        "test_dropped_duplicates": int(n_test_dedup),
        "train_label_counts": label_counts(train, LABEL_COLS),
        "test_label_counts": label_counts(test, LABEL_COLS),
        "train_is_toxic_any": {
            "toxic_any_1": int(train["is_toxic_any"].sum()),
            "toxic_any_0": int((train["is_toxic_any"] == 0).sum()),
        },
        "train_emoji": {
            "rows_with_emoji": int((train["emoji_count"] > 0).sum()),
            "total_emoji": int(train["emoji_count"].sum()),
        },
        "notes": [
            "Labels are 0/1, independent (multi-label).",
            "Test rows with -1 labels were dropped, not treated as 0.",
            "Emoji kept in text_clean; see text_demojized for the word form.",
        ],
    }
    stats_path = write_stats("jigsaw", stats, ROOT / "outputs")
    print(f"Stats: {stats_path}")
    print(f"Train toxic-any: {stats['train_is_toxic_any']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
