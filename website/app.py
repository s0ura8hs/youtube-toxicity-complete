"""
app.py — YouTube Comment Toxicity Analyser (Flask).

Paste a YouTube URL, get every comment scored by our 3 OWN models:
TF-IDF + Logistic Regression, CNN, BiLSTM + Attention.
No API key, no pretrained BERT/MuRIL — the models were trained by us
on the unified toxicity dataset (see ../README.md).

Run (Windows PowerShell — see website/README.md):
  cd youtube-toxicity\\website
  ..\\.venv\\Scripts\\Activate.ps1
  python app.py
  then open http://127.0.0.1:5000
"""

import copy
import csv
import io
import json
import os
import sys
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, \
    send_file, url_for

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetcher import extract_video_id, fetch_comments  # noqa: E402
from models.emoji_guard import review_flags  # noqa: E402
from report import MODEL_DISPLAY, MODEL_KEYS, save_report  # noqa: E402
from src.predict import LABEL_COLS, OwnModelScorer, load_thresholds  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
DATA_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

# One job per analysis. In-memory only — a restart clears them.
JOBS = {}
# The 3 scorers, loaded once, shared by all jobs.
SCORERS = {}
SCORERS_LOCK = threading.Lock()


def save_job(job):
    """Write a finished job to disk, so a server restart does not lose it.

    Jobs live in memory while they run. Once one finishes, its results
    (rows, summaries, file paths) are also saved as job.json in its own
    folder, so the results page and every download keep working after
    the server restarts (a redeploy, or the host recycling the app).
    """
    keep = {k: v for k, v in job.items() if k != "csv_paths" and k != "report_path"}
    keep["csv_paths"] = {k: str(v) for k, v in (job.get("csv_paths") or {}).items()}
    keep["report_path"] = str(job["report_path"]) if job.get("report_path") else None
    job_dir = DATA_DIR / job["id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    with open(job_dir / "job.json", "w", encoding="utf-8") as f:
        json.dump(keep, f)


def load_job(job_id):
    """The job from memory, or from disk if the server restarted since."""
    job = JOBS.get(job_id)
    if job:
        return job
    if not job_id.isalnum():
        return None
    path = DATA_DIR / job_id / "job.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        job = json.load(f)
    JOBS[job_id] = job
    return job


def get_scorers():
    """Load the 3 own models on first use (takes a few seconds)."""
    with SCORERS_LOCK:
        if not SCORERS:
            for key in MODEL_KEYS:
                SCORERS[key] = OwnModelScorer(key)
        return SCORERS


def score_all(texts, job):
    """Score every comment with all 3 models. Updates job progress."""
    scorers = get_scorers()
    job["stage"] = "Loading models"
    job["percent"] = 30
    # predict_proba returns (n, 6) per model; 'toxic' is column 0.
    spans = {"tfidf_lr": (30, 50), "cnn": (50, 70), "bilstm": (70, 90)}
    probas = {}
    for key in MODEL_KEYS:
        job["stage"] = f"Scoring with {MODEL_DISPLAY[key]}"
        lo, hi = spans[key]
        job["percent"] = lo
        probas[key] = scorers[key].predict_proba(texts)
        job["percent"] = hi
    return probas


def build_rows(comments, probas):
    """Merge comments + per-model probabilities into result rows."""
    rows = []
    for i, c in enumerate(comments):
        entry = {"username": c["username"], "time": c["time"],
                 "timestamp": c["timestamp"], "text": c["text"],
                 "likes": c["likes"], "models": {}}
        for key in MODEL_KEYS:
            p = probas[key][i]
            thresholds = SCORERS[key].thresholds
            labels = [LABEL_COLS[j] for j in range(len(LABEL_COLS))
                      if p[j] >= thresholds[j]]
            entry["models"][key] = {
                "toxic_prob": float(p[0]),
                "toxic": bool("toxic" in labels),
                "labels": labels,
                "probs": {LABEL_COLS[j]: float(p[j])
                          for j in range(len(LABEL_COLS))},
                # Filled in by apply_emoji_guard when a flag is cleared.
                "guard_cleared": False,
                "guard_reason": None,
            }
        rows.append(entry)
    return rows


def apply_emoji_guard(rows):
    """Second-stage Emoji Guard: review every model's toxic flags.

    Clears flags that were caused only by hype emoji (hearts, fire,
    applause) and keeps real threats. The TF-IDF scorer is the arbiter
    for the text-only re-score — see models/emoji_guard.py for why.
    Runs AFTER build_rows and BEFORE build_summaries/write_csvs, so
    the summaries, the CSVs and the report all see the corrected flags.
    Returns {model: {"reviewed": n, "cleared": n}}.
    """
    arbiter = SCORERS["tfidf_lr"]
    stats = {}
    for key in MODEL_KEYS:
        flagged = [i for i, r in enumerate(rows) if r["models"][key]["toxic"]]
        if not flagged:
            stats[key] = {"reviewed": 0, "cleared": 0}
            continue
        texts = [rows[i]["text"] for i in flagged]
        decisions = review_flags(texts, SCORERS[key], arbiter=arbiter)
        cleared = 0
        for i, d in zip(flagged, decisions):
            if d["clear"]:
                rows[i]["models"][key]["toxic"] = False
                rows[i]["models"][key]["guard_cleared"] = True
                rows[i]["models"][key]["guard_reason"] = d["reason"]
                cleared += 1
        stats[key] = {"reviewed": len(flagged), "cleared": cleared}
    return stats


def build_summaries(rows):
    """Per-model summary: total, toxic count, toxic %, avg toxic prob."""
    summaries = {}
    for key in MODEL_KEYS:
        toxic = [r for r in rows if r["models"][key]["toxic"]]
        probs = [r["models"][key]["toxic_prob"] for r in rows]
        summaries[key] = {
            "total": len(rows),
            "toxic_count": len(toxic),
            "toxic_rate": (100.0 * len(toxic) / len(rows)) if rows else 0.0,
            "avg_toxic_prob": (sum(probs) / len(probs)) if probs else 0.0,
        }
    return summaries


def write_csvs(job_id, rows):
    """One CSV per model (toxic comments only). Returns {model: path}."""
    job_dir = DATA_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in MODEL_KEYS:
        path = job_dir / f"toxic_comments_{key}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["username", "published_time", "comment_text",
                        "toxic_probability", "predicted_labels", "model"])
            for r in rows:
                m = r["models"][key]
                if not m["toxic"]:
                    continue
                w.writerow([r["username"], r["time"], r["text"],
                            round(m["toxic_prob"], 4),
                            ";".join(m["labels"]), MODEL_DISPLAY[key]])
        paths[key] = path
    return paths


def run_job(job_id, url, max_comments, use_guard=True):
    """Background worker: fetch -> score -> emoji guard -> CSVs + report.

    The HTML report is ALWAYS built from guard-cleaned rows, even when
    the guard option is off: with the guard on, the page rows are already
    cleaned; with it off, the guard runs on a copy of the rows just for
    the report, so the results page and CSVs stay raw while the report
    is cleaned. Nothing in the report is ever written before the guard.
    """
    job = JOBS[job_id]
    try:
        job["stage"] = "Fetching comments"
        job["percent"] = 5
        video = fetch_comments(url, max_comments=max_comments)
        job["video"] = video
        job["percent"] = 25

        texts = [c["text"] for c in video["comments"]]
        probas = score_all(texts, job)
        rows = build_rows(video["comments"], probas)
        if use_guard:
            job["stage"] = "Checking emoji flags"
            job["percent"] = 90
            job["guard_stats"] = apply_emoji_guard(rows)
            report_rows = rows
            report_guard_stats = job["guard_stats"]
        else:
            job["guard_stats"] = None
            report_rows = copy.deepcopy(rows)
            report_guard_stats = apply_emoji_guard(report_rows)
        summaries = build_summaries(rows)
        report_summaries = build_summaries(report_rows)
        job["rows"] = rows
        job["summaries"] = summaries

        job["stage"] = "Writing files"
        job["percent"] = 92
        job["csv_paths"] = write_csvs(job_id, rows)
        report_path, report_name = save_report(
            video, report_summaries, report_rows, REPORTS_DIR,
            guard_stats=report_guard_stats)
        job["report_path"] = report_path
        job["report_name"] = report_name

        job["stage"] = "Done"
        job["percent"] = 100
        job["done"] = True
        try:
            save_job(job)
        except Exception:
            pass  # the in-memory job still works; only restarts lose it
    except Exception as e:
        job["stage"] = "Error"
        job["error"] = str(e)
        job["done"] = True


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyse", methods=["POST"])
def analyse():
    url = (request.form.get("url") or "").strip()
    try:
        max_comments = int(request.form.get("max_comments") or 200)
    except ValueError:
        max_comments = 200
    max_comments = max(1, min(5000, max_comments))
    # Checkbox: sends "on" only when ticked (absent when unticked).
    # Tick is on by default in the form; unticking scores the raw model
    # output with no guard.
    use_guard = request.form.get("emoji_guard") == "on"
    if not extract_video_id(url):
        return render_template(
            "index.html",
            error="That does not look like a YouTube video URL. "
                  "Paste a link like https://www.youtube.com/watch?v=VIDEO_ID",
            url=url, max_comments=max_comments)
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"id": job_id, "url": url, "max_comments": max_comments,
                    "use_guard": use_guard, "guard_stats": None,
                    "stage": "Starting", "percent": 0, "done": False,
                    "error": None, "video": None, "rows": [],
                    "summaries": {}, "csv_paths": {}, "report_path": None,
                    "report_name": None}
    thread = threading.Thread(target=run_job,
                              args=(job_id, url, max_comments, use_guard),
                              daemon=True)
    thread.start()
    return redirect(url_for("progress", job_id=job_id))


@app.route("/progress/<job_id>")
def progress(job_id):
    job = load_job(job_id)
    if not job:
        return redirect(url_for("index"))
    return render_template("progress.html", job=job)


@app.route("/api/progress/<job_id>")
def api_progress(job_id):
    job = load_job(job_id)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    return jsonify({"stage": job["stage"], "percent": job["percent"],
                    "done": job["done"], "error": job["error"]})


@app.route("/results/<job_id>")
def results(job_id):
    job = load_job(job_id)
    if not job:
        return redirect(url_for("index"))
    if not job["done"]:
        return redirect(url_for("progress", job_id=job_id))
    if job["error"]:
        return render_template("index.html", error=job["error"],
                               url=job["url"],
                               max_comments=job["max_comments"])
    # Each model's toxic cut-off, so the page can explain its scores
    cutoffs = {key: load_thresholds(key)[0] for key in MODEL_KEYS}
    return render_template("results.html", job=job, cutoffs=cutoffs,
                           models=MODEL_KEYS, display=MODEL_DISPLAY)


@app.route("/download/<job_id>/<model>.csv")
def download_csv(job_id, model):
    job = load_job(job_id)
    if not job or model not in MODEL_KEYS:
        return redirect(url_for("index"))
    path = job["csv_paths"].get(model)
    if not path or not Path(path).exists():
        return redirect(url_for("results", job_id=job_id))
    return send_file(path, as_attachment=True,
                     download_name=f"toxic_comments_{model}.csv",
                     mimetype="text/csv")


@app.route("/download/<job_id>/all.zip")
def download_all(job_id):
    job = load_job(job_id)
    if not job:
        return redirect(url_for("index"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for key in MODEL_KEYS:
            path = job["csv_paths"].get(key)
            if path and Path(path).exists():
                z.write(path, arcname=f"toxic_comments_{key}.csv")
    buf.seek(0)
    return send_file(buf, as_attachment=True,
                     download_name="toxic_comments_all_models.zip",
                     mimetype="application/zip")


@app.route("/report/<job_id>")
def download_report(job_id):
    job = load_job(job_id)
    if not job or not job.get("report_path"):
        return redirect(url_for("index"))
    return send_file(job["report_path"], as_attachment=True,
                     download_name=job["report_name"],
                     mimetype="text/html")


if __name__ == "__main__":
    # Hosting-ready: bind all interfaces and take the port from the
    # environment (Render / Hugging Face / Docker set $PORT). Locally this
    # is still http://127.0.0.1:5000. For a quick demo on your own Wi-Fi,
    # open http://<your-laptop-ip>:5000 from another device.
    port = int(os.environ.get("PORT", 5000))
    print(f"Toxicity Analyser — open http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
