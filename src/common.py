"""
common.py — shared cleaning helpers for ALL datasets in this project.

Rule 0 (the most important rule in this project):
    NEVER delete emoji in text_clean.
    Emoji can BE the insult ("I want to 🔪 all women") or the target
    ("some 👳🏾"). Deleting them deletes the label signal.
    We keep three versions of every comment:
        text_raw        — exactly as downloaded (for audit)
        text_clean      — cleaned, emoji KEPT
        text_demojized  — emoji replaced by their English name, e.g. :knife:
                          (so a word-only model can still see them)

Every other cleaning step is the SAME for every dataset, so results
are comparable. If you change a rule here, re-run all 01/02/03 scripts.
"""

import html
import json
import re
import unicodedata
from pathlib import Path

import emoji
import numpy as np

# ---------------------------------------------------------------------------
# Regexes — compiled once, reused everywhere
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
# Control characters, zero-width chars, etc. — but NOT normal punctuation.
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
MULTI_SPACE_RE = re.compile(r"\s+")
# Devanagari block U+0900–U+097F. Used only to say which script a comment uses.
DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")


def clean_text(text):
    """
    Clean ONE comment. Returns (text_clean, text_demojized, emoji_list).

    Steps, in order — each step is deliberately small so you can explain it:
      1. If it is not a string (NaN / None / number) -> return empty.
      2. html.unescape: "&amp;" -> "&", "&quot;" -> '"' (Wikipedia data has these).
      3. Remove control / zero-width characters (invisible, break tokenisers).
      4. Remove URLs -> "" (a link is not toxicity, and every URL is unique,
         so keeping them only adds noise / leaks the video id).
      5. @mention -> "@user" (keep the fact someone was mentioned, drop the name).
      6. #hashtag -> "hashtag" (keep the word, drop the #).
      7. Collapse 2+ spaces / newlines / tabs into ONE space, strip ends.
      8. Emoji are NOT removed. emoji_list is extracted first, then
         text_demojized is built with emoji.demojize().
    """
    if text is None:
        return "", "", []
    # pandas reads empty cells as float NaN — str(NaN) would become "nan".
    if not isinstance(text, str):
        return "", "", []
    # 1. HTML entities.
    t = html.unescape(text)
    # 2. Invisible control characters.
    t = CONTROL_RE.sub("", t)
    # 3. URLs.
    t = URL_RE.sub("", t)
    # 4. Mentions -> placeholder (keeps the signal, removes the identity).
    t = MENTION_RE.sub("@user", t)
    # 5. Hashtags -> keep the word.
    t = HASHTAG_RE.sub(r"\1", t)
    # 6. Emoji list BEFORE any other change, in the order they appear.
    emoji_list = [c for c in t if c in emoji.EMOJI_DATA]
    # 7. Demojized copy: "🔪" -> ":knife:" — readable by a word-only model.
    t_demojized = emoji.demojize(t)
    # 8. Whitespace: newlines/tabs/multiple spaces -> one space, strip ends.
    t_clean = MULTI_SPACE_RE.sub(" ", t).strip()
    t_demojized = MULTI_SPACE_RE.sub(" ", t_demojized).strip()
    return t_clean, t_demojized, emoji_list


def detect_script(text_clean):
    """
    Very small script detector — no model, no language library needed.
    Returns one of: 'devanagari', 'latin', 'mixed', 'other'.
      - Devanagari chars present + Latin chars present -> 'mixed'
      - Only Devanagari -> 'devanagari'
      - Only Latin letters -> 'latin'
      - Neither (only emoji / digits / punctuation) -> 'other'
    This is a SCRIPT label, not a language label. Roman Hinglish
    ("tu chutiya hai") is 'latin' script but Hindi language.
    """
    if not text_clean:
        return "other"
    has_deva = bool(DEVANAGARI_RE.search(text_clean))
    has_latin = bool(re.search(r"[A-Za-z]", text_clean))
    if has_deva and has_latin:
        return "mixed"
    if has_deva:
        return "devanagari"
    if has_latin:
        return "latin"
    return "other"


def detect_language(text_clean, given_lang=None):
    """
    Language label for the unified database. Priority:
      1. The dataset's own 'lang' column, when it is trustworthy
         (PRISM gives en / hi / hinglish per row — use it).
      2. Otherwise, script heuristic:
         devanagari present -> 'hindi' (Devanagari Hindi in this project)
         latin only         -> 'english' by default; the combine step
                               upgrades clear Roman-Hindi rows to 'hinglish'
                               using a small word list (see 04_combine).
    Returns 'english' | 'hindi' | 'hinglish' | 'unknown'.
    """
    if given_lang:
        g = str(given_lang).strip().lower()
        if g in ("en", "english"):
            return "english"
        if g in ("hi", "hindi"):
            return "hindi"
        if g in ("hinglish", "hi-en", "code-mixed", "code_mixed", "roman hindi"):
            return "hinglish"
    if not text_clean:
        return "unknown"
    if DEVANAGARI_RE.search(text_clean):
        return "hindi"
    return "english"


def add_text_features(df, text_col="text_clean"):
    """
    Add the same derived columns to every processed dataframe:
        n_chars, n_words, emoji_count, emoji_list (as a string, for CSV/Parquet)
    Expects text_clean / text_demojized / emoji_list columns to exist already.
    """
    df = df.copy()
    df["n_chars"] = df[text_col].str.len().fillna(0).astype(int)
    # n_words: split on whitespace. Empty text -> 0 words, not 1.
    df["n_words"] = df[text_col].fillna("").apply(lambda s: len(s.split()) if s.strip() else 0)
    # Accept list/tuple/ndarray: after a parquet round-trip the column comes
    # back as numpy arrays, not lists (same bug as in 04_combine, fixed there).
    df["emoji_count"] = df["emoji_list"].apply(
        lambda x: len(x) if isinstance(x, (list, tuple, np.ndarray)) else 0)
    return df


def drop_bad_rows(df, min_words=1):
    """
    Drop rows that cannot be trained on, and REPORT how many were dropped.
    A row is dropped if:
      - text_clean is empty, OR
      - it has fewer than min_words words (default 1 — a single emoji
        like "💀" is kept, because it can carry meaning; "" is not).
    Returns (df_kept, n_dropped). The caller prints n_dropped.
    """
    before = len(df)
    df = df[df["text_clean"].notna() & (df["text_clean"].str.strip() != "")]
    df = df[df["n_words"] >= min_words]
    return df, before - len(df)


def dedup_by_text(df, keep="first"):
    """
    Drop exact duplicate text_clean rows (same comment posted twice).
    Keeps the FIRST occurrence. Returns (df_deduped, n_duplicates_removed).
    NOTE: this is exact-match dedup only. Near-duplicates ("hate u" vs
    "hate  u") are already normalised by clean_text, so most collapse here.
    """
    before = len(df)
    df = df.drop_duplicates(subset=["text_clean"], keep=keep)
    return df, before - len(df)


def write_stats(name, stats, out_dir):
    """
    Write one small JSON stats file per dataset, e.g.
        outputs/stats_jigsaw.json
    Stats are the EVIDENCE for the README: rows before/after, drops,
    label counts. Always write them — never quote a number from memory.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"stats_{name}.json"
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def label_counts(df, label_cols):
    """Return {col: {0: n, 1: n, -1: n}} for the given label columns."""
    out = {}
    for c in label_cols:
        if c in df.columns:
            vc = df[c].value_counts(dropna=False).to_dict()
            out[c] = {str(k): int(v) for k, v in sorted(vc.items())}
    return out
