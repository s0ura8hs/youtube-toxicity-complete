# EDA Summary — YouTube Comment Toxicity (unified database)

Data: `data/unified/unified.parquet`, 276,573 rows. Every number below was computed by running `src/eda.py` on the real file — no estimates. `-1` means 'source never labelled this column' and is excluded from every rate.

## Figures

- **fig01_label_distribution.png** — Counts of 1/0/-1 per label (log scale). toxic: 50,137 ones; threat is the rarest positive with only 686 ones; severe_toxic has 1,959 ones.
- **fig02_language_distribution.png** — Rows by language: English 247,097, Hindi 15,572, Hinglish 13,904 (of 276,573 rows).
- **fig03_toxic_rate_by_language.png** — Toxic rate by language: English 13.9%, Hindi 47.0%, Hinglish 61.0%.
- **fig04_rows_by_source.png** — Rows by source: Jigsaw 223,249, PRISM 29,153, MC-Hinglish 8,386, HASOC Hindi 5,952, HatemojiBuild 5,905, HatemojiCheck 3,928 (total 276,573).
- **fig05_toxic_rate_by_source.png** — Toxic rate by source: jigsaw_2018 9.6%, prism_hinglish 46.0%, mc_hinglish 79.9%, hasoc_hindi 51.4%, hatemoji_build 50.2%, hatemoji_check 67.5%.
- **fig06_text_length_words_hist.png** — Words per comment: mean 58.68, median 30, 99th percentile 515, max 2321.
- **fig07_text_length_chars_hist.png** — Characters per comment: mean 332.13, median 160, 99th percentile 3063, max 6201.
- **fig08_median_words_by_language.png** — Median words: english 32, hindi 27, hinglish 15.
- **fig09_emoji_share_by_language.png** — Rows with >= 1 emoji: English 4.14%, Hindi 0.04%, Hinglish 0.02% (overall 3.70%).
- **fig10_top_emojis.png** — Top emoji overall: ♥ (:heart_suit:) 915 times; second is ❤️ (:red_heart:) 727 times.
- **fig11_emoji_count_distribution.png** — Emoji per comment: 266,339 rows have none (96.3%), 6,324 have exactly 1, 455 have 5 or more (max 575).
- **fig12_label_cooccurrence_toxic.png** — Among the 50,137 toxic=1 rows, also labelled 1: insult 58.8%, obscene 58.9%, identity_hate 23.9%, severe_toxic 9.2%, threat 3.0%.
- **fig13_corr_pearson_labels.png** — Pearson correlations between the 6 labels (n = 227,829 rows where all 6 are known). toxic correlates most with insult (0.67) and obscene (0.70); least with threat (0.16).
- **fig14_corr_spearman_labels.png** — Spearman correlations, same 227,829 rows. toxic vs insult (0.67), toxic vs obscene (0.70).
- **fig15_numeric_corr_toxic.png** — Pearson correlation with toxic: n_chars -0.137, n_words -0.129, emoji_count 0.049 (all rows; toxic is fully labelled).
- **fig16_top_words_toxic.png** — Top words in toxic comments: fuck (20,462), nigger (6,511), fucking (5,626).
- **fig17_top_words_nontoxic.png** — Top words in non-toxic comments: article (79,602), page (59,526), wikipedia (57,272).

## Notes / caveats

- Correlation matrices (fig13/fig14) use only rows where all 6 labels are known, so every cell is computed on the same rows.
- Toxic-rate figures need no -1 correction: `toxic` is labelled on every row (50,137 ones / 226,436 zeros).
- Top-word charts use Latin-script tokens from `text_clean` with a built-in stopword list; Devanagari words are not counted.
- Histograms are clipped at the 99th percentile for readability; the clip value is shown on the axis label.
- The `emoji_list` column was '[]' on every row when the EDA ran (a bug in `04_combine_unified_db.py`: `pd.read_parquet` returns list columns as numpy arrays, so the `isinstance(x, (list, tuple))` check failed for every row). The top-15 emoji chart was therefore built by extracting emoji from `text_clean` with the `emoji` library. Extracted total is 17,308 vs the stored emoji_count total of 19,155 — the library counts a multi-codepoint emoji as one, while the pipeline counts codepoints. FIXED 2026-11-29 by `src/fix_emoji_list.py`: the column was repaired in all 5 unified files (parquet + splits + sqlite), verified with 0 mismatches against emoji_count; the bug is also fixed in `04_combine_unified_db.py` and `common.py` for future re-runs.
- No figure was skipped: all 17 requested figures were produced.