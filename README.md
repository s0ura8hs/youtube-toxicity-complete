# YouTube Comment Toxicity — English + Hindi/Hinglish + Emoji

Multi-label toxicity detection for YouTube comments. One comment can be
both `insult` and `obscene`, so this is **multi-label**, not multi-class.

## What this folder is

**Step 1: data loading + preprocessing + one unified database.**
**Step 2: our own models, trained on that database** (see "Step 2" below).
No downloaded model is the main model — the main models are ours.

```
Step 1 — data
src/download_data.py          — download all raw datasets (single files)
src/common.py                 — shared cleaning (emoji KEPT, URLs removed, …)
src/01_preprocess_jigsaw.py   — English, Jigsaw 2018, 6 labels
src/02_preprocess_hinglish.py — Hindi/Hinglish: PRISM + MC-Hinglish + HASOC Hindi
src/03_preprocess_emoji.py    — Emoji hate: HatemojiBuild + HatemojiCheck
src/04_combine_unified_db.py  — combine everything into ONE database
src/run_all.py                — run 0 → 4 in order, one command

Step 2 — our own models (training)
models/tokenizer.py           — OUR tokenizer + vocab (built from train only)
models/tfidf_lr.py            — OWN model 1: TF-IDF + Logistic Regression
models/cnn.py                 — OWN model 2: CNN (Kim-style, learned embeddings)
models/bilstm_attention.py    — OWN model 3: BiLSTM + Attention (MAIN model)
models/bert_baseline.py       — PRETRAINED MuRIL baseline ONLY (comparison)
src/build_vocab.py            — build models/vocab.json from train
src/train_tfidf.py            — train TF-IDF+LR (full 218k train, CPU)
src/train_deep.py             — train CNN / BiLSTM (default 60k subset, CPU)
src/train_bert.py             — fine-tune MuRIL baseline (default 8k, CPU)
src/evaluate.py               — shared evaluation (per-label, per-language)
src/compare_results.py        — one comparison table from all results files
src/predict.py                — score new comments with a trained own model
src/run_training.py           — run all of Step 2 in order, one command
```

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/run_all.py
```

Or run the steps one by one if you want to see each dataset's cleaning:

```bash
.venv/bin/python src/download_data.py
.venv/bin/python src/01_preprocess_jigsaw.py
.venv/bin/python src/02_preprocess_hinglish.py
.venv/bin/python src/03_preprocess_emoji.py
.venv/bin/python src/04_combine_unified_db.py
```

No Kaggle account or token is needed. Hatemoji is gated on Hugging Face,
so it is cloned from its public GitHub repo instead (see `download_data.py`).

## Datasets used

| Dataset | Language | Size (raw) | Labels | Source |
| :--- | :--- | :--- | :--- | :--- |
| Jigsaw Toxic Comment 2018 | English | 159,571 train + 153,164 test | 6: toxic, severe_toxic, obscene, threat, insult, identity_hate | HF mirror `Heliosoph/Jigsaw-Toxic-Comments` |
| PRISM / Code-Mixed Hinglish Hate Speech | Hinglish/Hindi/English | 29,550 in file → 29,175 clean | binary hate (0/1) | HF `pankajbiswas6/prism-hinglish-hate-speech` |
| MC-Hinglish1.0 | Hinglish | 8,400 → 8,387 clean | 7-class cyberbullying | HF `sahinurlaskar/MC-Hinglish1.0` |
| HateSpeechMix — Hindi only (= HASOC 2019 Hindi) | Hindi | 5,982 → 5,952 clean | neutral / offensive / hate + profane | HF `villacu/hatespeechmix` |
| HatemojiBuild | English + emoji | 5,912 (verified by pandas) | binary hate | GitHub `HannahKirk/Hatemoji` |
| HatemojiCheck | English + emoji | 3,930 | binary hate | GitHub `HannahKirk/Hatemoji` |

See `data/raw/MANIFEST.json` for exact files, sizes and SHA-256 hashes.

## Cleaning rules (same for every dataset — see `src/common.py`)

1. Keep `text_raw` exactly as downloaded (audit trail).
2. `text_clean`: HTML unescaped, control chars removed, URLs removed,
   `@mention` → `@user`, `#hashtag` → `hashtag`, whitespace collapsed.
3. **Emoji are NEVER deleted.** `text_clean` keeps them.
   `text_demojized` spells them out (`🔪` → `:knife:`).
   `emoji_list` / `emoji_count` are stored as features.
4. Drop rows with empty text after cleaning.
5. Drop exact duplicate `text_clean` rows (keep first).
6. Jigsaw test rows with label `-1` (withheld by Kaggle) are dropped,
   not treated as "not toxic".

## Label mapping — read this before training

The sources do **not** share a label scheme. Each one is mapped onto the
same 6 Jigsaw columns, and **`-1` means "this source never labelled this
column"**. It is NOT 0. A training script must mask `-1` in the loss.

- PRISM: `toxic = label`, other 5 columns = `-1`.
- MC-Hinglish: `abusive`/`mockery` → `toxic + insult`;
  `offensive` → `toxic + obscene`;
  `gender`/`religion`/`age` → `toxic + identity_hate`;
  `not-cyberbullying` → all 6 = `0`.
- HASOC Hindi: `neutral` → all 0; `offensive` → `toxic + insult`;
  `hate` → `toxic + identity_hate`; `fine_label = profane` → `obscene = 1`.
- Hatemoji: `toxic = label_gold`, other 5 = `-1`.

The full mapping is also stored **inside** the SQLite DB, table `label_map`.

## Unified database

`data/unified/unified.parquet` — one table, every row, every dataset.
`data/unified/unified.sqlite` — same table (`comments`) + `label_map`.
`data/unified/unified_train.parquet` / `unified_val.parquet` / `unified_test.parquet`
— stratified 80/10/10 split by (language, is_toxic_any), seed 42.
HatemojiCheck rows are **forced to test** (`is_hatemoji_check = 1`) —
never train on them, or the emoji test is meaningless.

Unified columns: `uid, text_raw, text_clean, text_demojized, emoji_list,
emoji_count, n_chars, n_words, language, script, source_dataset,
source_split, type, target, functionality, toxic, severe_toxic, obscene,
threat, insult, identity_hate, is_toxic_any, n_labels, is_hatemoji_check, split`

Actual row counts are in `outputs/stats_*.json` — quote those, not this README.

## Verified results (run here, 2026-11-29)

| Step | Raw | Clean | What was dropped |
| :--- | :--- | :--- | :--- |
| Jigsaw train | 159,571 | 159,349 | 7 empty, 215 duplicates |
| Jigsaw test | 153,164 | 63,931 | 89,186 withheld labels (-1), 3 empty, 44 duplicates |
| PRISM | 29,550 | 29,175 | 209 profanity-list single words, 1 empty, 165 duplicates |
| MC-Hinglish | 8,400 | 8,387 | 1 empty, 12 duplicates |
| HASOC Hindi | 5,982 | 5,952 | 30 duplicates |
| HatemojiBuild | 5,912 | 5,905 | 7 duplicates |
| HatemojiCheck | 3,930 | 3,930 | nothing |
| **Unified DB** | **276,629** | **276,573** | **56 cross-dataset duplicates** |

Unified DB: **276,573 rows** — English 247,097, Hindi 15,572, Hinglish 13,904.
Splits (stratified, seed 42): train 218,116 / val 27,264 / test 31,193.
Toxic (label `toxic=1`): 50,137 rows (18.1%). The other five labels have
44k–49k `-1` (unknown) each — by design, see the mapping section above.
Emoji: 10,234 rows contain emoji (19,155 emoji total). **But almost all
of them are English (10,225 rows); only 9 Hindi/Hinglish rows contain
emoji.** Emoji training is therefore English-only in this data — a
Hinglish+emoji augmentation step is still needed before training
(see Limitations).

## Step 2 — Our own models (training)

**Own models vs pretrained baseline — the rule for this project:**
the main models are trained from scratch on our data (random weights,
our tokenizer, our vocabulary). MuRIL is a *pretrained baseline for
comparison only* — it is never presented as our model. If a teacher
asks "where is your model?", the answer is `models/tfidf_lr.py`,
`models/cnn.py` and `models/bilstm_attention.py`, plus the trained
files `models/tfidf_lr.pkl`, `models/cnn.pt`, `models/bilstm.pt`.

```bash
# All of Step 2, one command (CPU-only machine):
.venv/bin/python src/run_training.py
# Or step by step:
.venv/bin/python src/build_vocab.py
.venv/bin/python src/train_tfidf.py
.venv/bin/python src/train_deep.py --model both --max-train 60000 --epochs 3
.venv/bin/python src/train_bert.py --max-train 8000 --epochs 1
# Score a new comment:
.venv/bin/python src/predict.py --model tfidf_lr --text "you are a chutiya"
```

**Why the deep models train on 60,000 rows here (and why it is stated):**
this machine has no GPU. A BiLSTM epoch on the full 218,116 train rows
would take hours here. The 60k subset is stratified by (language, toxic),
seed 42, so it keeps the language mix and the 17.4% toxic rate. TF-IDF+LR
trains on the full 218k (it is fast enough). The full-data deep run is a
free Colab T4 job with the same code:
`src/train_deep.py --model both --max-train 0 --epochs 3`
and the full MuRIL run is
`src/train_bert.py --max-train 0 --epochs 3 --batch-size 32`.

### Measured results (test split, thresholds tuned on val)

Run here, 2026-11-29, CPU-only. Full numbers in `outputs/results_*.json`.
The MuRIL baseline was not run: the full-precision run was OOM-killed
and the memory-light retry was stopped by the user before it finished.
The script (`src/train_bert.py`) is kept for a future Colab-GPU run.

| Model | Train rows | Test macro-F1 | Test micro-F1 | Toxic F1 | Obscene F1 | Threat F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + LR (own)** | 218,116 (full) | **0.633** | 0.731 | 0.747 | 0.755 | 0.470 |
| **CNN (own)** | 60,000 | 0.576 | 0.681 | 0.696 | 0.719 | 0.364 |
| **BiLSTM + Attn (own)** | 60,000 | 0.574 | 0.689 | 0.702 | 0.735 | 0.303 |
| MuRIL baseline (pretrained, comparison only) | — | *not run — stopped by user 2026-11-29* | — | — | — | — |

**Read this table honestly:** TF-IDF+LR leads here *because it saw 3.6x
more training data* (218k vs 60k) and 3 epochs of from-scratch
embeddings are not enough for the deep models to overtake it. That is a
real, reportable finding — not a bug. The deep models are expected to
catch up on the full-data Colab run. The weakest labels everywhere are
`severe_toxic` (F1 0.42–0.46) and `threat` (0.30–0.47): `threat` has only
60 positive rows in the test set, so its F1 is noisy, and both labels are
rare in training (1,959 / 686 positives in the whole DB).

### How the models perform on Hinglish comments (required note)

Per-language **toxic F1** on the test set (the comparable number —
per-language macro-F1 is not comparable across languages, because
different labels are labelled per source: PRISM rows, for example, only
ever have `toxic` labelled):

| Model | English toxic F1 | Hindi toxic F1 | Hinglish toxic F1 |
| :--- | :---: | :---: | :---: |
| TF-IDF + LR (own) | 0.752 | 0.652 | 0.820 |
| CNN (own) | 0.688 | 0.646 | 0.797 |
| BiLSTM + Attn (own) | 0.697 | 0.642 | 0.796 |

Three things to say in the viva:
1. **Hindi is the weakest language** (toxic F1 ~0.64–0.65 vs ~0.69–0.75
   English) — only 15,572 Hindi rows in the DB, and HASOC Hindi is a
   small, formal dataset, not YouTube slang.
2. **Hinglish looks strongest (0.80), but do not over-claim it.** Most
   Hinglish training rows come from PRISM, which Kaggle flags as
   synthetically generated — synthetic Hinglish has cleaner, more
   distinctive abuse patterns than real YouTube Hinglish. The 0.80 is
   real on this test set, but it likely overstates real-YouTube Hinglish.
3. **Emoji:** HatemojiCheck toxic F1 is 0.789 (TF-IDF), 0.718 (CNN),
   0.737 (BiLSTM). But emoji learning is English-only in this data
   (only 9 Hindi/Hinglish rows contain emoji) — a Hinglish+emoji
   augmentation step is still missing.

## Honest limitations (for the README / viva)

- **PRISM is flagged by Kaggle as synthetically generated.** It is useful
  for Hinglish coverage, but it is not pure real-world YouTube data.
  Its labels are noisy — some plainly non-hate rows are labelled 1.
- **No Hindi emoji dataset exists.** Hatemoji is English-only. The
  Hinglish+emoji coverage comes from keeping emoji in the Hinglish rows
  plus the word-list Hinglish upgrade in `04_combine_unified_db.py`
  (a heuristic, count reported in stats).
- **Jigsaw is Wikipedia talk pages, not YouTube.** Domain shift is real:
  expect lower scores on real YouTube comments than on Jigsaw test.
- **HatemojiBuild is 5,912 rows, verified by pandas**
  (train 4,728 + val 591 + test 593). A plain `wc -l` counts 5,928
  lines because some rows contain embedded newlines inside quotes —
  do not use `wc -l` for CSV row counts.
- **Emoji are almost absent from the Hindi/Hinglish data**
  (9 rows out of 29,476 Hindi+Hinglish rows). The model will learn
  emoji-toxicity from English Hatemoji only, unless you add a
  Hinglish+emoji augmentation step.
- **Hinglish is hard.** Published MuRIL results on the Kaggle Hinglish
  set are around macro-F1 0.55–0.65, far below English Jigsaw scores.
  Report per-language scores separately — a single overall F1 hides this.

## Step 3 — EDA, website, report (added 2026-11-29)

- **EDA:** `src/eda.py` → 17 figures in `outputs/eda/figures/` (label distribution, language/source, text length, emoji, co-occurrence, **Pearson + Spearman correlation matrices**), numbers in `outputs/eda/eda_stats.json`, one line per figure in `outputs/eda/eda_summary.md`. Key findings: toxic–obscene 0.70, toxic–insult 0.67, toxic–threat 0.16 (n=227,829); toxic rates English 13.9% / Hindi 47.0% / Hinglish 61.0% (driven by source composition); emoji in 3.7% of rows, almost all English.
- **Bug found by the EDA and fixed:** `emoji_list` was `'[]'` on all 276,573 rows — `04_combine_unified_db.py` tested `isinstance(x, (list, tuple))` but `read_parquet` returns lists as numpy arrays. Fixed in `04_combine_unified_db.py` + `common.py`, and repaired in all 5 unified files by `src/fix_emoji_list.py` (0 mismatches vs `emoji_count`).
- **Results figures:** `src/results_figures.py` → 12 figures in `outputs/results_figures/` (confusion matrices, ROC, PR, F1-vs-threshold per model). Recomputed test macro-F1 matches stored values exactly (0.6332 / 0.5757 / 0.5738). `src/comparison_figures.py` → 3 comparison figures in `outputs/comparison_figures/`.
- **Website:** `website/` — Flask, no YouTube API key (yt-dlp), 3 own models, live progress bar, one CSV per model (toxic comments with username + time), standalone HTML report with charts. Max comments raised to 5,000 (was 500). Tested on a real video (Despacito, 98 comments): TF-IDF 16, CNN 12, BiLSTM 33 toxic — see `website/README.md` and Chapter 9 of the report for the honest false-positive caveat.
- **Emoji Guard (added 2026-11-29):** `models/emoji_guard.py` — a second-stage verifier, not a retrain. The models flag hype emoji (❤️ 🔥 😂) as toxic; the guard re-scores flagged comments with the emoji removed (TF-IDF as arbiter — the BiLSTM scores "beautiful" alone 0.75 toxic, so it cannot judge its own flags) and clears flags caused only by emoji. Negative emoji (🔪 💣 🖕 😡) always keep the flag. Self-test: `.venv/bin/python models/emoji_guard.py` → `FAILURES: 0`. Website option, on by default; cleared comments are listed with reasons, and the CSVs contain only comments still toxic after the guard. Measured on Despacito, 990 comments: 588 flags → 311 cleared → TF-IDF 59, CNN 63, BiLSTM 155 toxic. The guard-off path was also tested (20 comments): results page and report both say the guard was off. HTML report (updated 2026-11-29): top 100 most toxic comments across all 3 models (ranked by each comment's highest toxic probability), and the report is ALWAYS built from guard-cleaned data — even with the option off, the guard runs on a copy just for the report. Verified live both ways: guard-on run shows exactly 100 rows in the top table; guard-off run's report still shows the guard section, not the 'guard was off' text.
- **Run commands:** `run_models.md` — PowerShell commands for a Windows laptop, nothing else.
- **Report:** `report/main.tex` + `report/main.pdf` — 63 pages in the Assam v4 LaTeX template (Sourabh, Ayush Pandey, Anirudh Jain, Shreyansh Chauhan; mentor Dr Vasantha Gowri): problem statement + literature review, dataset methodology, EDA, evaluation, per-model maths + training, results, comparison, website chapter, limitations + future scope. Compiles clean with `pdflatex`.
- **BERT / MuRIL:** described only (Chapter 6.4 + Chapter 8). No MuRIL model was trained here and no MuRIL score exists in this project.
