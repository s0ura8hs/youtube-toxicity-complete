"""
04_combine_unified_db.py — combine ALL cleaned datasets into ONE database.

Run:  .venv/bin/python src/04_combine_unified_db.py
      (after 01, 02 and 03 have all run)

Inputs (data/processed/, all Parquet, all with the SAME text columns):
    jigsaw_train_clean.parquet   (English, 6 labels known)
    jigsaw_test_clean.parquet    (English, 6 labels known)
    prism_clean.parquet          (Hinglish/Hindi/English, toxic only)
    mc_hinglish_clean.parquet    (Hinglish, mapped — see 02 docstring)
    hasoc_hindi_clean.parquet    (Hindi, mapped — see 02 docstring)
    hatemoji_build_clean.parquet (English + emoji, toxic only)
    hatemoji_check_clean.parquet (TEST ONLY — kept OUT of train/val,
                                  kept IN the DB with split='test'
                                  and a flag is_hatemoji_check=1)

Outputs (data/unified/):
    unified.parquet          — ONE table, every row, every dataset
    unified.sqlite           — SAME table in SQLite (table name: comments)
                               + a second table: label_map (the mapping
                               rules, so the DB documents itself)
    unified_train.parquet / unified_val.parquet / unified_test.parquet
                             — stratified 80 / 10 / 10 splits, by
                               (language, is_toxic_any), seed 42.
                               HatemojiCheck rows are FORCED to test,
                               never to train/val.
    outputs/stats_unified.json

Unified schema — every row has every column:
    uid               — "jigsaw_2018_000001" etc. (source + row number)
    text_raw, text_clean, text_demojized, emoji_list (as JSON string),
    emoji_count, n_chars, n_words
    language          — english / hindi / hinglish / unknown
    script            — latin / devanagari / mixed / other
    source_dataset, source_split
    toxic, severe_toxic, obscene, threat, insult, identity_hate
                      — each -1 / 0 / 1.  -1 = "this source never
                        labelled this column". NEVER treat -1 as 0.
    is_toxic_any      — 1 if any KNOWN label is 1, else 0
    n_labels          — count of KNOWN labels that are 1
    is_hatemoji_check — 1 only for HatemojiCheck rows (test only)
    split             — train / val / test (from the stratified split)

Dedup across datasets:
    The same comment can appear in two sources (e.g. a Jigsaw comment
    quoted in Hatemoji). We dedup on text_clean GLOBALLY, keeping the
    row from the source with the MOST known labels (Jigsaw first,
    then HASOC/MC, then PRISM/Hatemoji). The dropped count is reported.

Hinglish upgrade (roman Hindi detection):
    PRISM's own lang column already says hinglish for Roman Hindi.
    For rows where language == 'english' but the text contains common
    Roman-Hindi words (tu, tum, tera, meri, kya, hai, nahi, chutiya,
    madarchod, bsdk, bkl, ...), we upgrade language to 'hinglish'.
    This is a heuristic — it is listed in stats, not hidden.
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import label_counts, write_stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "unified"
OUT.mkdir(parents=True, exist_ok=True)

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

# Priority for cross-dataset dedup: more known labels wins.
# Jigsaw labels all 6; HASOC/MC label 2-3; PRISM/Hatemoji label 1.
SOURCE_PRIORITY = {
    "jigsaw_2018": 0,
    "hasoc_hindi": 1,
    "mc_hinglish": 1,
    "prism_hinglish": 2,
    "hatemoji_build": 2,
    "hatemoji_check": 3,
}

# Small Roman-Hindi word list for the language upgrade (see docstring).
# These are common Hinglish words / slurs that appear in Roman script.
HINGLISH_WORDS = {
    "tu", "tum", "tera", "teri", "tere", "mera", "meri", "mere", "kya", "kyu",
    "kyun", "hai", "hain", "nahi", "nahin", "matlab", "bhai", "yaar", "acha",
    "accha", "bahut", "bohot", "kuch", "kabhi", "abhi", "jao", "ja", "kar",
    "karo", "chutiya", "madarchod", "behenchod", "bsdk", "bkl", "mc", "bc",
    "gandu", "harami", "saala", "kutta", "kutti", "bakwas", "pagal",
}


def load_processed():
    """Load every cleaned Parquet file. Returns {name: dataframe}."""
    files = {
        "jigsaw_train": PROC / "jigsaw_train_clean.parquet",
        "jigsaw_test": PROC / "jigsaw_test_clean.parquet",
        "prism": PROC / "prism_clean.parquet",
        "mc_hinglish": PROC / "mc_hinglish_clean.parquet",
        "hasoc_hindi": PROC / "hasoc_hindi_clean.parquet",
        "hatemoji_build": PROC / "hatemoji_build_clean.parquet",
        "hatemoji_check": PROC / "hatemoji_check_clean.parquet",
    }
    frames = {}
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run 01/02/03 first (or src/run_all.py).")
        df = pd.read_parquet(path)
        frames[name] = df
        print(f"  loaded {name}: {len(df):,} rows")
    return frames


def normalise_frame(df):
    """
    Make one processed frame fit the unified schema:
      - emoji_list (list) -> JSON string (SQLite cannot store lists)
      - add uid later (needs global ordering)
      - add is_hatemoji_check flag
      - add the extra Hatemoji columns only if present, else ""
    """
    df = df.copy()
    # BUG FIX (2026-11-29): pd.read_parquet returns pyarrow list columns as
    # numpy.ndarray, NOT list. The old isinstance(x, (list, tuple)) check
    # was False for every row, so every emoji_list became "[]" and the
    # emoji data was silently lost in the unified DB (emoji_count, computed
    # earlier from the real lists, stayed correct — that is how the bug was
    # caught). Accept ndarrays too.
    df["emoji_list"] = df["emoji_list"].apply(
        lambda x: json.dumps(list(x), ensure_ascii=False)
        if isinstance(x, (list, tuple, np.ndarray)) else "[]")
    df["is_hatemoji_check"] = (df["source_dataset"] == "hatemoji_check").astype(int)
    for col in ["type", "target", "functionality"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype(str)
    return df


def upgrade_hinglish(df):
    """
    Upgrade 'english' -> 'hinglish' when the text is Roman script but
    contains Roman-Hindi words. Returns (df, n_upgraded).
    Only applies to latin-script rows currently labelled english.
    """
    def is_hinglish(text):
        words = set(str(text).lower().split())
        return len(words & HINGLISH_WORDS) >= 1

    mask = (df["language"] == "english") & (df["script"] == "latin")
    to_check = df.loc[mask, "text_clean"]
    upgraded = to_check.apply(is_hinglish)
    n_upgraded = int(upgraded.sum())
    df.loc[mask, "language"] = df.loc[mask, "language"].where(~upgraded, "hinglish")
    return df, n_upgraded


def main():
    print("=== 04 — Combine into ONE unified database ===")
    frames = load_processed()

    # ---- 1. Concatenate --------------------------------------------------
    print("\nConcatenating ...")
    all_df = pd.concat([normalise_frame(df) for df in frames.values()],
                       ignore_index=True)
    n_before_dedup = len(all_df)
    print(f"  rows before cross-dataset dedup: {n_before_dedup:,}")

    # ---- 2. Cross-dataset dedup ----------------------------------------
    # Sort so the best-labelled source comes first, then drop duplicates.
    all_df["n_known"] = all_df[LABEL_COLS].apply(lambda r: (r >= 0).sum(), axis=1)
    all_df["_priority"] = all_df["source_dataset"].map(SOURCE_PRIORITY).fillna(99).astype(int)
    all_df = all_df.sort_values(["text_clean", "_priority", "n_known"],
                                ascending=[True, True, False])
    all_df = all_df.drop_duplicates(subset=["text_clean"], keep="first")
    n_dedup = n_before_dedup - len(all_df)
    print(f"  dropped {n_dedup:,} cross-dataset duplicates -> {len(all_df):,} rows")
    all_df = all_df.drop(columns=["n_known", "_priority"])

    # ---- 3. Hinglish upgrade --------------------------------------------
    all_df, n_upgraded = upgrade_hinglish(all_df)
    print(f"  upgraded {n_upgraded:,} english(latin) rows -> hinglish (word-list heuristic)")

    # ---- 4. UID + final column order -------------------------------------
    all_df = all_df.reset_index(drop=True)
    all_df["uid"] = [f"{src}_{i:06d}" for i, src in enumerate(all_df["source_dataset"], start=1)]
    cols = (["uid", "text_raw", "text_clean", "text_demojized", "emoji_list",
             "emoji_count", "n_chars", "n_words", "language", "script",
             "source_dataset", "source_split", "type", "target", "functionality"]
            + LABEL_COLS + ["is_toxic_any", "n_labels", "is_hatemoji_check"])
    # Some frames lack 'type' etc. — normalise_frame already added them.
    all_df = all_df[cols]

    # ---- 5. Stratified train / val / test --------------------------------
    # HatemojiCheck is FORCED to test. Everything else is split 80/10/10,
    # stratified by (language, is_toxic_any) so each split has the same
    # language + toxicity mix.
    print("\nSplitting 80/10/10 (stratified, seed 42) ...")
    check_mask = all_df["is_hatemoji_check"] == 1
    rest = all_df[~check_mask].copy()
    check_df = all_df[check_mask].copy()
    # Stratify key: language + toxic flag. Small groups (<2 rows) cannot
    # be stratified, so fall back to plain random split for them — the
    # code handles that instead of crashing.
    rest["strat_key"] = rest["language"].astype(str) + "_" + rest["is_toxic_any"].astype(str)
    counts = rest["strat_key"].value_counts()
    small_keys = set(counts[counts < 10].index)
    big = rest[~rest["strat_key"].isin(small_keys)]
    small = rest[rest["strat_key"].isin(small_keys)]
    train_big, temp_big = train_test_split(big, test_size=0.20, random_state=42,
                                           stratify=big["strat_key"])
    val_big, test_big = train_test_split(temp_big, test_size=0.50, random_state=42,
                                         stratify=temp_big["strat_key"])
    if len(small):
        train_s, temp_s = train_test_split(small, test_size=0.20, random_state=42)
        val_s, test_s = train_test_split(temp_s, test_size=0.50, random_state=42)
        train = pd.concat([train_big, train_s], ignore_index=True)
        val = pd.concat([val_big, val_s], ignore_index=True)
        test = pd.concat([test_big, test_s], ignore_index=True)
    else:
        train, val, test = train_big, val_big, test_big
    # Force HatemojiCheck into test.
    test = pd.concat([test, check_df], ignore_index=True)
    # Write the split back onto the full table.
    split_map = {}
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        for uid in split_df["uid"]:
            split_map[uid] = split_name
    all_df["split"] = all_df["uid"].map(split_map)
    # Re-order: split at the end, after is_hatemoji_check.
    cols = cols + ["split"]
    all_df = all_df[cols]
    train = all_df[all_df["split"] == "train"]
    val = all_df[all_df["split"] == "val"]
    test = all_df[all_df["split"] == "test"]
    print(f"  train: {len(train):,}, val: {len(val):,}, test: {len(test):,} "
          f"(incl. {len(check_df):,} HatemojiCheck rows forced to test)")

    # ---- 6. Save Parquet + splits ----------------------------------------
    all_df.to_parquet(OUT / "unified.parquet", index=False)
    train.to_parquet(OUT / "unified_train.parquet", index=False)
    val.to_parquet(OUT / "unified_val.parquet", index=False)
    test.to_parquet(OUT / "unified_test.parquet", index=False)
    print(f"\nSaved: {OUT / 'unified.parquet'} ({len(all_df):,} rows)")
    print(f"Saved: {OUT / 'unified_train.parquet'} / unified_val / unified_test")

    # ---- 7. Save SQLite (same table + label_map table) -------------------
    sqlite_path = OUT / "unified.sqlite"
    if sqlite_path.exists():
        sqlite_path.unlink()
    con = sqlite3.connect(sqlite_path)
    all_df.to_sql("comments", con, index=False, if_exists="replace")
    # Document the label mapping INSIDE the database.
    label_map = pd.DataFrame([
        {"source_dataset": "jigsaw_2018", "source_label": "toxic/severe_toxic/obscene/threat/insult/identity_hate",
         "unified_label": "same 6 columns, 0/1", "note": "Native multi-label; all 6 known."},
        {"source_dataset": "prism_hinglish", "source_label": "label 0/1",
         "unified_label": "toxic=label, others=-1", "note": "Binary only; Kaggle flags this set as synthetically generated."},
        {"source_dataset": "mc_hinglish", "source_label": "cyberbullying_type (7 classes)",
         "unified_label": "see 02_preprocess_hinglish.py MC_MAP", "note": "abusive/mockery->insult; offensive->obscene; gender/religion/age->identity_hate."},
        {"source_dataset": "hasoc_hindi", "source_label": "label 0/1/2 + fine_label",
         "unified_label": "0->all 0; 1->toxic+insult; 2->toxic+identity_hate; profane->obscene=1",
         "note": "HASOC 2019 Hindi via HateSpeechMix."},
        {"source_dataset": "hatemoji_build", "source_label": "label_gold 0/1",
         "unified_label": "toxic=label_gold, others=-1", "note": "Emoji hate; train/val/test kept."},
        {"source_dataset": "hatemoji_check", "source_label": "label_gold 0/1",
         "unified_label": "toxic=label_gold, others=-1", "note": "TEST ONLY. Forced to split=test."},
    ])
    label_map.to_sql("label_map", con, index=False, if_exists="replace")
    con.execute("CREATE INDEX idx_comments_split ON comments(split)")
    con.execute("CREATE INDEX idx_comments_language ON comments(language)")
    con.execute("CREATE INDEX idx_comments_source ON comments(source_dataset)")
    con.commit()
    con.close()
    print(f"Saved: {sqlite_path} (tables: comments, label_map)")

    # ---- 8. Stats ---------------------------------------------------------
    stats = {
        "total_rows_before_dedup": int(n_before_dedup),
        "total_rows_after_dedup": int(len(all_df)),
        "cross_dataset_duplicates_dropped": int(n_dedup),
        "hinglish_upgraded_rows": int(n_upgraded),
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "by_source": all_df["source_dataset"].value_counts().to_dict(),
        "by_language": all_df["language"].value_counts().to_dict(),
        "by_script": all_df["script"].value_counts().to_dict(),
        "by_split": all_df["split"].value_counts().to_dict(),
        "by_split_and_language": all_df.groupby(["split", "language"]).size().to_dict(),
        "label_counts_all": label_counts(all_df, LABEL_COLS),
        "label_counts_train": label_counts(train, LABEL_COLS),
        "rows_with_emoji": int((all_df["emoji_count"] > 0).sum()),
        "total_emoji": int(all_df["emoji_count"].sum()),
        "rows_with_emoji_by_language": all_df[all_df["emoji_count"] > 0]["language"].value_counts().to_dict(),
        "notes": [
            "-1 = 'this source never labelled this column'. Mask -1 in training loss; do NOT treat as 0.",
            "HatemojiCheck rows are forced to test (is_hatemoji_check=1).",
            "Hinglish upgrade is a word-list heuristic; count is reported above.",
        ],
    }
    # JSON keys must be strings — groupby keys are tuples, convert them.
    stats["by_split_and_language"] = {f"{k[0]}|{k[1]}": int(v)
                                      for k, v in all_df.groupby(["split", "language"]).size().items()}
    stats_path = write_stats("unified", stats, ROOT / "outputs")
    print(f"Stats: {stats_path}")
    print(f"\nBy language: {stats['by_language']}")
    print(f"By source: {stats['by_source']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
