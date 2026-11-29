# YouTube Comment Toxicity Analyser — Website

Paste a YouTube video URL. The site fetches the public comments (no API
key) and scores every comment with our 3 **own** trained models:
TF-IDF + Logistic Regression, CNN, BiLSTM + Attention. No BERT/MuRIL.

## Run it on your laptop (Windows PowerShell)

Open PowerShell in the folder that contains this project
(`youtube-toxicity`) and run these commands, in order.

```powershell
# 1. Go into the project folder (change the path to where you unzipped it)
cd C:\Users\YourName\Downloads\youtube-toxicity

# 2. Make a virtual environment (first time only)
py -3.12 -m venv .venv

# 3. Activate it
.\.venv\Scripts\Activate.ps1

# 4. Install everything (first time only; torch comes from the CPU index)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 5. Start the website
cd website
python app.py

# 6. Open this in your browser:
#    http://127.0.0.1:5000
```

To stop the server: press `Ctrl+C` in PowerShell. To start it again
later, only steps 3, 5 and 6 are needed (activate, `cd website`,
`python app.py`).

> Python 3.12 is required. If `py -3.12` does not work, use `python`
> instead — but make sure `python --version` shows 3.12.x.

## What it does

1. **Home page** — paste a video URL, pick max comments (default 200,
   max 5,000), tick or untick the **Emoji guard** (on by default),
   click **Analyse**.
2. **Progress page** — live bar: Fetching comments → Loading models →
   Scoring TF-IDF → Scoring CNN → Scoring BiLSTM → Checking emoji
   flags → Done.
3. **Results page** — one summary card per model (toxic count, toxic %,
   average toxic probability), a table of all comments with each model's
   verdict, and a toxic-only filter.
4. **Downloads** — one CSV per model (toxic comments only, with username,
   time, comment, toxic probability, predicted labels), a zip of all 3,
   and a standalone HTML report with bar/line charts, the top 100 most
   toxic comments (ranked across all 3 models), and the Emoji Guard
   section. The report is always built from guard-cleaned comments —
   even when the guard option is unticked, the report is cleaned on a
   copy of the results, so the charts and the top-100 table never show
   a comment the guard cleared. The results page and the CSVs follow
   the option as ticked.

## The Emoji guard (on by default)

The models flag hype emoji as toxic — "❤️❤️❤️❤️❤️" or "🔥🔥🔥 this
song is fire" come back toxic, because emoji-heavy training comments
are often toxic. The guard is a second stage that fixes this without
retraining anything (see `../models/emoji_guard.py`):

- For each comment a model flagged toxic, it lists the emoji.
- A **negative** emoji (🔪 knife, 💣 bomb, 🖕 middle finger, 😡 angry
  face) means the flag is **kept** — a threat with a knife emoji is
  still a threat. An emoji the guard does not know also keeps the flag.
- If **every** emoji is hype/positive (❤️ 🔥 👏 😂 ✨ 🎉 👍), the
  comment is re-scored with the emoji removed, using the TF-IDF model
  as the judge. If the words alone are clean, the flag is **cleared**.
- Emoji-only comments made of positive emoji are cleared outright.

The guard never adds a flag, only clears one. Every cleared comment
is listed on the results page with its reason, and in the HTML report
— nothing is hidden. The CSVs contain only the comments that are
still toxic after the guard.

Why TF-IDF judges, not the flagging model: the BiLSTM is badly
calibrated on short text — it scores the single word "beautiful"
0.75 toxic and "this song is fire" 0.82 toxic with no emoji at all,
so it cannot clear its own flags. The TF-IDF model is our best model
and scores those phrases 0.39 and 0.25. Measured 2026-11-29; see the
self-test at the bottom of `emoji_guard.py` (run it with
`.venv/bin/python models/emoji_guard.py` — it must print
`FAILURES: 0`).

Untick the guard on the home page to see the raw model output with no
correction.

## Files

| File | What it is |
|---|---|
| `app.py` | Flask app: routes, background jobs, CSV/zip/report downloads |
| `fetcher.py` | yt-dlp comment fetching (no API key) |
| `report.py` | Standalone HTML report with Chart.js charts |
| `../models/emoji_guard.py` | Emoji Guard: second-stage verifier for emoji-driven false positives |
| `templates/` | `base.html`, `index.html`, `progress.html`, `results.html` |
| `static/style.css` | The minimal styling (one accent colour) |
| `reports/` | Generated HTML reports (`report_<video_id>_<time>.html`) |
| `data/` | Generated CSVs, one folder per analysis job |

The trained models live in `../models/` (`tfidf_vectorizer.pkl`,
`tfidf_lr.pkl`, `cnn.pt`, `bilstm.pt`, `vocab.json`) and the scoring code
in `../src/predict.py`. The website imports that scoring code — it does
not re-implement it.

## Notes

- Comments are top-level only, sorted by most liked first (YouTube's
  "top comments"). Replies are not fetched.
- Max comments is 5,000. Fetching that many takes a couple of minutes,
  and YouTube may return fewer than asked for — the site shows how many
  it actually got. Scoring 5,000 comments takes a few minutes on a CPU.
- Jobs live in memory only. If you restart the server, old result pages
  and downloads are gone — run the analysis again.
- If YouTube blocks the fetch ("Could not load the video"), wait a few
  minutes and try another public video.
- The first analysis takes ~30–60 seconds extra: the 3 models load into
  memory once, then stay loaded.
