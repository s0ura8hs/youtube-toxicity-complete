"""
02_preprocess_hinglish.py — Hindi / Hinglish data (3 sources, 1 script).

Run:  .venv/bin/python src/02_preprocess_hinglish.py

Inputs (data/raw/):
  A. prism_cleaned.csv
       PRISM / Code-Mixed Hinglish Hate Speech, cleaned HF copy.
       Columns (verified 2026-11-29 — NOT label/lang, as the HF
       train.csv split uses): text, hate_label (0=non-hate, 1=hate),
       source, profanity_score, language (english/hindi/hinglish)
       Rows: 29,550. WARNING (from Kaggle): flagged as synthetically
       generated — keep it, but the README must say so.
       DATA-QUALITY CATCH: 209 rows have source == 'profanity_list'.
       They are SINGLE WORDS from a lexicon (e.g. 'chutiya'), not
       comments, all labelled hate=1. They are DROPPED here — keeping
       them would teach the model "one word = hate".
  B. mc_hinglish_train.csv + mc_hinglish_test.csv
       MC-Hinglish1.0 — 8,400 Hinglish tweets, 7 classes.
       Columns: tweets, cyberbullying_type
       Classes: not-cyberbullying, age, gender, religion, mockery,
                offensive, abusive
  C. hatespeechmix_train.parquet + hatespeechmix_test.parquet
       HateSpeechMix — unified multilingual set. We take ONLY the
       Hindi rows (language == 'hi', 5,982 rows). These are the
       HASOC 2019 Hindi rows, already normalised.
       Columns used: text, label (0=neutral,1=offensive,2=hate),
                     fine_label (e.g. 'profane'), language

Outputs (data/processed/):
    prism_clean.parquet, mc_hinglish_clean.parquet, hasoc_hindi_clean.parquet
    outputs/stats_hinglish.json

Label mapping — READ THIS, it is the whole point of this file:
  The three sources do NOT share a label scheme, so we map each one
  onto the SAME 6 Jigsaw columns, and use -1 = "this source never
  labelled this column". -1 is NOT 0. A training script must mask -1
  (ignore it in the loss), not treat it as "not toxic".

  PRISM (binary hate):
      toxic = label, all other five columns = -1.
  MC-Hinglish (7-class, single label per row):
      not-cyberbullying -> toxic=0, all others 0
      abusive          -> toxic=1, insult=1, others -1
      offensive        -> toxic=1, obscene=1, others -1
      mockery          -> toxic=1, insult=1, others -1
      gender/religion/age -> toxic=1, identity_hate=1, others -1
  HateSpeechMix Hindi (label + fine_label):
      label 0 neutral   -> toxic=0, all others 0
      label 1 offensive -> toxic=1, insult=1
      label 2 hate      -> toxic=1, identity_hate=1
      fine_label 'profane' -> obscene=1 (in addition to the above)
      every column not set above = -1.

Cleaning is the SAME as Jigsaw (src/common.py): emoji kept,
URLs removed, @user masked, duplicates + empty rows dropped.
"""

import sys
from pathlib import Path

import pandas as pd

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
# -1 everywhere to start; each source then fills in what it actually knows.
UNKNOWN = -1


def base_clean(df, text_series, source_dataset, source_split):
    """
    Shared part for all three Hinglish sources.
    text_series: the raw text column (any name). Returns a dataframe
    with text_raw / text_clean / text_demojized / emoji_list / language
    / script / n_chars / n_words / emoji_count, plus the 6 label cols
    initialised to -1 (unknown) and is_toxic_any / n_labels left to the
    caller (they depend on the mapping, which differs per source).
    """
    out = pd.DataFrame()
    out["text_raw"] = text_series.astype(str)
    cleaned = out["text_raw"].apply(clean_text)
    out["text_clean"] = [c[0] for c in cleaned]
    out["text_demojized"] = [c[1] for c in cleaned]
    out["emoji_list"] = [c[2] for c in cleaned]
    out["script"] = out["text_clean"].apply(detect_script)
    out = add_text_features(out)
    for col in LABEL_COLS:
        out[col] = UNKNOWN
    out["source_dataset"] = source_dataset
    out["source_split"] = source_split
    return out


def finish_labels(df):
    """After mapping, add is_toxic_any / n_labels from KNOWN labels only."""
    df = df.copy()
    # Known labels are 0/1; -1 means "not labelled". is_toxic_any is 1
    # if ANY known label is 1, else 0. n_labels counts known 1s only.
    known = df[LABEL_COLS].where(df[LABEL_COLS] >= 0, 0)
    df["is_toxic_any"] = (known.sum(axis=1) > 0).astype(int)
    df["n_labels"] = known.sum(axis=1).astype(int)
    return df


# ---------------------------------------------------------------------------
# A. PRISM — binary hate (0/1)
# ---------------------------------------------------------------------------
def process_prism():
    print("\n--- A. PRISM (Hinglish / Hindi / English, binary) ---")
    df_raw = pd.read_csv(RAW / "prism_cleaned.csv")
    n_raw_file = len(df_raw)
    print(f"  raw rows: {n_raw_file:,}, columns: {list(df_raw.columns)}")
    print(f"  raw hate_label counts: {df_raw['hate_label'].value_counts(dropna=False).to_dict()}")
    print(f"  raw language counts:  {df_raw['language'].value_counts(dropna=False).to_dict()}")
    print(f"  raw source counts:    {df_raw['source'].value_counts(dropna=False).to_dict()}")
    # DROP the 209 profanity-list rows: single lexicon words, not comments.
    # See the docstring at the top of this file for why.
    n_lexicon = int((df_raw["source"] == "profanity_list").sum())
    print(f"  dropping {n_lexicon:,} source=='profanity_list' rows (single words, not comments)")
    df_raw = df_raw[df_raw["source"] != "profanity_list"].copy()

    df = base_clean(df_raw, df_raw["text"], "prism_hinglish", "all")
    # Keep the dataset's own language label (it knows Hinglish vs Hindi).
    df["language"] = [
        detect_language(t, g) for t, g in zip(df["text_clean"], df_raw["language"])
    ]
    # Mapping: toxic = hate_label, everything else stays -1 (unknown).
    df["toxic"] = pd.to_numeric(df_raw["hate_label"], errors="coerce").fillna(0).astype(int)
    df = finish_labels(df)
    df, n_empty = drop_bad_rows(df)
    df, n_dup = dedup_by_text(df)
    print(f"  dropped {n_empty:,} empty, {n_dup:,} duplicates -> {len(df):,} clean")
    return df, {"raw_file": int(n_raw_file), "dropped_profanity_list_words": int(n_lexicon),
                "raw": int(len(df_raw)), "empty": int(n_empty), "dup": int(n_dup),
                "label_counts": label_counts(df, LABEL_COLS)}


# ---------------------------------------------------------------------------
# B. MC-Hinglish1.0 — 7-class cyberbullying
# ---------------------------------------------------------------------------
MC_MAP = {
    # class -> {column: value}  (columns not listed stay -1)
    # Verified 2026-11-29: the CSVs use 'not_cyberbullying' (underscore).
    "not_cyberbullying": {"toxic": 0, "severe_toxic": 0, "obscene": 0,
                          "threat": 0, "insult": 0, "identity_hate": 0},
    "not-cyberbullying": {"toxic": 0, "severe_toxic": 0, "obscene": 0,
                          "threat": 0, "insult": 0, "identity_hate": 0},
    "not cyberbullying": {"toxic": 0, "severe_toxic": 0, "obscene": 0,
                          "threat": 0, "insult": 0, "identity_hate": 0},
    "abusive":   {"toxic": 1, "insult": 1},
    "offensive": {"toxic": 1, "obscene": 1},
    "mockery":   {"toxic": 1, "insult": 1},
    "gender":    {"toxic": 1, "identity_hate": 1},
    "religion":  {"toxic": 1, "identity_hate": 1},
    "age":       {"toxic": 1, "identity_hate": 1},
}


def process_mc_hinglish():
    print("\n--- B. MC-Hinglish1.0 (7-class cyberbullying) ---")
    frames = []
    for fname, split in [("mc_hinglish_train.csv", "train"),
                         ("mc_hinglish_test.csv", "test")]:
        frames.append(pd.read_csv(RAW / fname).assign(_split=split))
    df_raw = pd.concat(frames, ignore_index=True)
    print(f"  raw rows: {len(df_raw):,}, columns: {list(df_raw.columns)}")
    print(f"  raw class counts: {df_raw['cyberbullying_type'].value_counts(dropna=False).to_dict()}")

    df = base_clean(df_raw, df_raw["tweets"], "mc_hinglish", df_raw["_split"])
    # Fix source_split: base_clean took the whole Series; set it properly.
    df["source_split"] = df_raw["_split"].values
    df["language"] = "hinglish"  # the whole dataset is Hinglish by design
    # Apply the mapping row by row.
    for i, cls in enumerate(df_raw["cyberbullying_type"].astype(str).str.strip().str.lower()):
        mapping = MC_MAP.get(cls, {})
        for col, val in mapping.items():
            df.iat[i, df.columns.get_loc(col)] = val
    df = finish_labels(df)
    df, n_empty = drop_bad_rows(df)
    df, n_dup = dedup_by_text(df)
    print(f"  dropped {n_empty:,} empty, {n_dup:,} duplicates -> {len(df):,} clean")
    return df, {"raw": int(len(df_raw)), "empty": int(n_empty), "dup": int(n_dup),
                "label_counts": label_counts(df, LABEL_COLS)}


# ---------------------------------------------------------------------------
# C. HateSpeechMix — Hindi rows only (HASOC 2019 Hindi)
# ---------------------------------------------------------------------------
def process_hasoc_hindi():
    print("\n--- C. HateSpeechMix Hindi only (= HASOC 2019 Hindi) ---")
    frames = []
    for fname, split in [("hatespeechmix_train.parquet", "train"),
                         ("hatespeechmix_test.parquet", "test")]:
        d = pd.read_parquet(RAW / fname)
        d["_split"] = split
        frames.append(d)
    df_raw = pd.concat(frames, ignore_index=True)
    print(f"  raw rows (all languages): {len(df_raw):,}, columns: {list(df_raw.columns)}")
    print(f"  raw language counts: {df_raw['language'].value_counts(dropna=False).to_dict()}")
    # Keep Hindi only.
    df_raw = df_raw[df_raw["language"] == "hi"].copy()
    print(f"  Hindi-only rows: {len(df_raw):,}")
    print(f"  Hindi label counts: {df_raw['label'].value_counts(dropna=False).to_dict()}")
    if "fine_label" in df_raw.columns:
        print(f"  Hindi fine_label counts: {df_raw['fine_label'].value_counts(dropna=False).to_dict()}")

    df = base_clean(df_raw, df_raw["text"], "hasoc_hindi", df_raw["_split"])
    df["source_split"] = df_raw["_split"].values
    df["language"] = "hindi"
    # Mapping from (label, fine_label).
    for i, (lab, fine) in enumerate(zip(df_raw["label"], df_raw.get("fine_label", [""] * len(df_raw)))):
        lab = int(lab)
        if lab == 0:  # neutral
            for col in LABEL_COLS:
                df.iat[i, df.columns.get_loc(col)] = 0
        elif lab == 1:  # offensive
            df.iat[i, df.columns.get_loc("toxic")] = 1
            df.iat[i, df.columns.get_loc("insult")] = 1
        elif lab == 2:  # hate
            df.iat[i, df.columns.get_loc("toxic")] = 1
            df.iat[i, df.columns.get_loc("identity_hate")] = 1
        # Profanity is an extra signal, on top of the label above.
        if isinstance(fine, str) and fine.strip().lower() == "profane":
            df.iat[i, df.columns.get_loc("obscene")] = 1
    df = finish_labels(df)
    df, n_empty = drop_bad_rows(df)
    df, n_dup = dedup_by_text(df)
    print(f"  dropped {n_empty:,} empty, {n_dup:,} duplicates -> {len(df):,} clean")
    return df, {"raw_hindi": int(len(df_raw)), "empty": int(n_empty), "dup": int(n_dup),
                "label_counts": label_counts(df, LABEL_COLS)}


def main():
    print("=== 02 — Hindi / Hinglish (PRISM + MC-Hinglish + HASOC Hindi) ===")
    keep_cols = (["text_raw", "text_clean", "text_demojized", "emoji_list",
                  "language", "script", "n_chars", "n_words", "emoji_count",
                  "source_dataset", "source_split"]
                 + LABEL_COLS + ["is_toxic_any", "n_labels"])
    stats = {"dataset": "hinglish_combined"}

    prism, s1 = process_prism()
    prism[keep_cols].to_parquet(OUT / "prism_clean.parquet", index=False)
    stats["prism"] = s1
    print(f"Saved: {OUT / 'prism_clean.parquet'} ({len(prism):,} rows)")

    mc, s2 = process_mc_hinglish()
    mc[keep_cols].to_parquet(OUT / "mc_hinglish_clean.parquet", index=False)
    stats["mc_hinglish"] = s2
    print(f"Saved: {OUT / 'mc_hinglish_clean.parquet'} ({len(mc):,} rows)")

    hasoc, s3 = process_hasoc_hindi()
    hasoc[keep_cols].to_parquet(OUT / "hasoc_hindi_clean.parquet", index=False)
    stats["hasoc_hindi"] = s3
    print(f"Saved: {OUT / 'hasoc_hindi_clean.parquet'} ({len(hasoc):,} rows)")

    stats["total_clean_rows"] = int(len(prism) + len(mc) + len(hasoc))
    stats["notes"] = [
        "PRISM is flagged by Kaggle as synthetically generated — see README.",
        "Label -1 = 'this source never labelled this column', NOT 0.",
        "MC-Hinglish mapping and HASOC mapping are in the docstring above.",
    ]
    stats_path = write_stats("hinglish", stats, ROOT / "outputs")
    print(f"\nTotal Hinglish clean rows: {stats['total_clean_rows']:,}")
    print(f"Stats: {stats_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
