"""
fix_emoji_list.py — repair the emoji_list column in the unified database.

THE BUG (found by the EDA step, 2026-11-29):
  In 04_combine_unified_db.py, normalise_frame() converted emoji_list with
      isinstance(x, (list, tuple)) -> json.dumps(...) else "[]"
  But pd.read_parquet returns pyarrow list columns as numpy.ndarray, not
  list — so the check was False for EVERY row and every emoji_list became
  the string "[]". emoji_count was computed earlier (from the real lists),
  so it stayed correct — that mismatch is how the bug was caught.
  The bug is fixed in 04_combine_unified_db.py and common.py; this script
  repairs the ALREADY-BUILT unified files without re-running the whole
  pipeline (which would re-download everything).

WHAT THIS SCRIPT DOES:
  For each of data/unified/unified.parquet, unified_train/val/test.parquet
  and the comments table in data/unified/unified.sqlite:
    1. Recompute emoji_list from text_clean with the SAME extraction the
       pipeline originally used: [c for c in text if c in emoji.EMOJI_DATA]
       (character-by-character, so multi-codepoint emoji are split into
       parts — e.g. a skin-tone modifier appears on its own. That is a
       known limitation, documented in the EDA summary; it is NOT changed
       here, because changing the extraction would change emoji_count too.)
    2. Verify len(recomputed) == stored emoji_count on EVERY row and
       report any mismatch (a mismatch would mean the repair is wrong).
    3. Store emoji_list as a JSON string (same format the combine step
       intended) and write the file back in place.

Run:  .venv/bin/python src/fix_emoji_list.py
      (from ~/workspace/youtube-toxicity/)
"""

import json
import sqlite3
import sys
from pathlib import Path

import emoji
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
UNIFIED = ROOT / "data" / "unified"


def extract_emoji_list(text):
    """
    The pipeline's original extraction, exactly as in common.clean_text:
    one entry per character that is a key in emoji.EMOJI_DATA.
    Non-string input -> [].
    """
    if not isinstance(text, str):
        return []
    return [c for c in text if c in emoji.EMOJI_DATA]


def repair_parquet(path):
    """Repair emoji_list in one parquet file. Returns (n_rows, n_with_emoji, n_mismatch)."""
    df = pd.read_parquet(path)
    # Recompute from text_clean (whitespace collapse does not affect emoji).
    recomputed = df["text_clean"].apply(extract_emoji_list)
    lengths = recomputed.apply(len)
    mismatches = (lengths != df["emoji_count"]).sum()
    df["emoji_list"] = recomputed.apply(
        lambda x: json.dumps(list(x), ensure_ascii=False))
    df.to_parquet(path, index=False)
    n_with = int((lengths > 0).sum())
    print(f"  {path.name}: {len(df):,} rows, {n_with:,} with emoji, "
          f"mismatches vs emoji_count: {int(mismatches)}")
    return len(df), n_with, int(mismatches)


def repair_sqlite(path):
    """Repair emoji_list in the sqlite comments table. Returns (n_rows, n_with_emoji)."""
    con = sqlite3.connect(path)
    df = pd.read_sql("SELECT rowid, text_clean, emoji_count FROM comments", con)
    recomputed = df["text_clean"].apply(extract_emoji_list)
    lengths = recomputed.apply(len)
    mismatches = int((lengths != df["emoji_count"]).sum())
    payload = [(json.dumps(list(x), ensure_ascii=False), int(rid))
               for x, rid in zip(recomputed, df["rowid"])]
    con.executemany("UPDATE comments SET emoji_list = ? WHERE rowid = ?", payload)
    con.commit()
    n_with = int((lengths > 0).sum())
    con.close()
    print(f"  {path.name} (comments): {len(df):,} rows, {n_with:,} with emoji, "
          f"mismatches vs emoji_count: {mismatches}")
    return len(df), n_with, mismatches


def main():
    print("=== Fix emoji_list in the unified database ===")
    total_mismatch = 0
    for name in ["unified.parquet", "unified_train.parquet",
                 "unified_val.parquet", "unified_test.parquet"]:
        _, _, m = repair_parquet(UNIFIED / name)
        total_mismatch += m
    _, _, m = repair_sqlite(UNIFIED / "unified.sqlite")
    total_mismatch += m
    # Spot check: show a few repaired rows with emoji.
    df = pd.read_parquet(UNIFIED / "unified.parquet",
                         columns=["text_clean", "emoji_list", "emoji_count"])
    sample = df[df["emoji_count"] > 0].head(3)
    for _, row in sample.iterrows():
        print(f"  sample: count={row['emoji_count']} list={row['emoji_list'][:80]}")
    if total_mismatch == 0:
        print("OK: every repaired emoji_list length matches the stored emoji_count.")
    else:
        print(f"WARNING: {total_mismatch} rows where len(emoji_list) != emoji_count.")
    return 0 if total_mismatch == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
