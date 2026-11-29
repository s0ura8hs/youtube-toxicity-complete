"""
03_preprocess_emoji.py — emoji-based hate (HatemojiBuild + HatemojiCheck).

Run:  .venv/bin/python src/03_preprocess_emoji.py

Inputs (data/raw/, cloned from GitHub — see src/download_data.py):
    hatemoji_build_train.csv       — 4,742 rows
    hatemoji_build_validation.csv  —   592 rows
    hatemoji_build_test.csv        —   594 rows
    hatemoji_check_test.csv        — 3,930 rows

Outputs (data/processed/):
    hatemoji_build_clean.parquet   (train + validation + test, with split kept)
    hatemoji_check_clean.parquet   (TEST ONLY — never train on this file)
    outputs/stats_emoji.json

What Hatemoji is:
  - HatemojiBuild: 5,912 adversarial examples (paper count; verified
    2026-11-29 by pandas: train 4,728 + validation 591 + test 593
    = 5,912 exactly. A plain `wc -l` counts 5,928 lines because some
    rows contain embedded newlines inside quotes — do not use wc -l
    for CSV row counts.)
    Created by human-and-model-in-the-loop: annotators wrote sentences
    the model got wrong. Columns kept: text, type, target, label_gold.
    'type' is e.g. threateninglanguage, dehumanising, etc.
    'target' is e.g. ['women'], ['mus'], ['bla'] — the attacked group.
  - HatemojiCheck: 3,930 hand-written test cases, 7 functionalities
    (e.g. verb_swap, identity_swap), 6 identities. TEST ONLY.
    Columns kept: text, target, functionality, label_gold.

Label mapping:
    label_gold 1 = hate, 0 = not hate.
    toxic = label_gold, all other five Jigsaw columns = -1 (unknown).
    Hatemoji never labels obscene / threat / insult separately, so we
    do NOT guess them. -1, not 0.

Emoji handling — this is the whole point of this file:
    text_clean KEEPS emoji. text_demojized spells them out.
    emoji_list / emoji_count are the features a model can use to learn
    that "🔪" in "I want to 🔪 all women" is a threat verb, not decoration.
    We also record n_emoji_types and has_emoji for quick analysis.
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


def clean_hatemoji_frame(df_raw, source_dataset, source_split, extra_cols):
    """
    Shared cleaning for one Hatemoji CSV.
    extra_cols: list of extra columns to keep (type/target/functionality).
    """
    df = pd.DataFrame()
    df["text_raw"] = df_raw["text"].astype(str)
    cleaned = df["text_raw"].apply(clean_text)
    df["text_clean"] = [c[0] for c in cleaned]
    df["text_demojized"] = [c[1] for c in cleaned]
    df["emoji_list"] = [c[2] for c in cleaned]
    df["language"] = df["text_clean"].apply(lambda t: detect_language(t, "english"))
    df["script"] = df["text_clean"].apply(detect_script)
    df = add_text_features(df)
    # Extra Hatemoji metadata — kept as strings, for error analysis.
    for col in extra_cols:
        if col in df_raw.columns:
            df[col] = df_raw[col].astype(str)
    for col in LABEL_COLS:
        df[col] = -1  # unknown, except toxic below
    df["toxic"] = pd.to_numeric(df_raw["label_gold"], errors="coerce").fillna(0).astype(int)
    df["is_toxic_any"] = df["toxic"].astype(int)
    df["n_labels"] = df["toxic"].astype(int)
    df["source_dataset"] = source_dataset
    df["source_split"] = source_split
    return df


def main():
    print("=== 03 — Emoji hate (HatemojiBuild + HatemojiCheck) ===")

    # ---- HatemojiBuild: train + validation + test -----------------------
    build_parts = []
    build_raw_total = 0
    for fname, split in [("hatemoji_build_train.csv", "train"),
                         ("hatemoji_build_validation.csv", "validation"),
                         ("hatemoji_build_test.csv", "test")]:
        d_raw = pd.read_csv(RAW / fname)
        build_raw_total += len(d_raw)
        print(f"  Build {split}: {len(d_raw):,} rows, cols {list(d_raw.columns)}")
        d = clean_hatemoji_frame(d_raw, "hatemoji_build", split,
                                 extra_cols=["type", "target"])
        build_parts.append(d)
    build = pd.concat(build_parts, ignore_index=True)
    print(f"  Build raw total: {build_raw_total:,}")
    build, n_empty = drop_bad_rows(build)
    build, n_dup = dedup_by_text(build)
    print(f"  dropped {n_empty:,} empty, {n_dup:,} duplicates -> {len(build):,} clean")
    print(f"  Build rows with emoji: {(build['emoji_count'] > 0).sum():,} / {len(build):,}")
    print(f"  Build label counts: {build['toxic'].value_counts().to_dict()}")

    # ---- HatemojiCheck: TEST ONLY ---------------------------------------
    check_raw = pd.read_csv(RAW / "hatemoji_check_test.csv")
    print(f"\n  Check raw: {len(check_raw):,} rows, cols {list(check_raw.columns)}")
    check = clean_hatemoji_frame(check_raw, "hatemoji_check", "test",
                                 extra_cols=["target", "functionality"])
    check, c_empty = drop_bad_rows(check)
    check, c_dup = dedup_by_text(check)
    print(f"  dropped {c_empty:,} empty, {c_dup:,} duplicates -> {len(check):,} clean")
    print(f"  Check rows with emoji: {(check['emoji_count'] > 0).sum():,} / {len(check):,}")
    print(f"  Check label counts: {check['toxic'].value_counts().to_dict()}")

    # ---- Save ------------------------------------------------------------
    keep_build = (["text_raw", "text_clean", "text_demojized", "emoji_list",
                   "language", "script", "n_chars", "n_words", "emoji_count",
                   "type", "target", "source_dataset", "source_split"]
                  + LABEL_COLS + ["is_toxic_any", "n_labels"])
    keep_check = (["text_raw", "text_clean", "text_demojized", "emoji_list",
                   "language", "script", "n_chars", "n_words", "emoji_count",
                   "target", "functionality", "source_dataset", "source_split"]
                  + LABEL_COLS + ["is_toxic_any", "n_labels"])
    build[keep_build].to_parquet(OUT / "hatemoji_build_clean.parquet", index=False)
    check[keep_check].to_parquet(OUT / "hatemoji_check_clean.parquet", index=False)
    print(f"\nSaved: {OUT / 'hatemoji_build_clean.parquet'} ({len(build):,} rows)")
    print(f"Saved: {OUT / 'hatemoji_check_clean.parquet'} ({len(check):,} rows)")

    stats = {
        "dataset": "hatemoji",
        "language": "english",
        "build_raw_rows": int(build_raw_total),
        "build_clean_rows": int(len(build)),
        "build_dropped_empty": int(n_empty),
        "build_dropped_duplicates": int(n_dup),
        "build_label_counts": label_counts(build, LABEL_COLS),
        "build_rows_with_emoji": int((build["emoji_count"] > 0).sum()),
        "build_total_emoji": int(build["emoji_count"].sum()),
        "check_raw_rows": int(len(check_raw)),
        "check_clean_rows": int(len(check)),
        "check_dropped_empty": int(c_empty),
        "check_dropped_duplicates": int(c_dup),
        "check_label_counts": label_counts(check, LABEL_COLS),
        "check_rows_with_emoji": int((check["emoji_count"] > 0).sum()),
        "notes": [
            "HatemojiCheck is TEST ONLY — never train on it, or the emoji test is meaningless.",
            "HatemojiBuild = 5,912 rows verified by pandas (train 4728 + val 591 + test 593). wc -l overcounts due to embedded newlines in quoted text.",
            "Only 'toxic' is labelled; other five columns are -1 (unknown).",
        ],
    }
    stats_path = write_stats("emoji", stats, ROOT / "outputs")
    print(f"Stats: {stats_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
