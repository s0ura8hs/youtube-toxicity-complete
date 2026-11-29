"""
report.py — build a standalone HTML report for one analysis.

The report is a single .html file: text + tables + charts (Chart.js
from CDN). It is saved under website/reports/ and offered as a download
from the results page.

Charts:
  1. Bar — toxic comments found by each model.
  2. Bar — toxic rate (%) by model.
  3. Line — toxic comments over time (bucketed by month, all 3 models).
"""

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

MODEL_DISPLAY = {
    "tfidf_lr": "TF-IDF + LR",
    "cnn": "CNN",
    "bilstm": "BiLSTM + Attention",
}
MODEL_KEYS = ["tfidf_lr", "cnn", "bilstm"]

# Chart.js is inlined into the report so the file is truly standalone
# (works offline and behind proxies). Falls back to the CDN if the
# vendored copy is missing for any reason.
_CHART_JS_PATH = Path(__file__).resolve().parent / "static" / "chart.umd.min.js"
if _CHART_JS_PATH.exists():
    _CHART_JS_TAG = "<script>\n" + _CHART_JS_PATH.read_text(
        encoding="utf-8") + "\n</script>"
else:
    _CHART_JS_TAG = ('<script src="https://cdn.jsdelivr.net/npm/'
                     'chart.js@4.4.1/dist/chart.umd.min.js"></script>')


def build_report_html(video, summaries, rows, generated_at,
                      guard_stats=None):
    """Return the full HTML text of the report.

    guard_stats is the Emoji Guard output ({model: {"reviewed", "cleared"}})
    or None when the guard was off. When present, a short section is added
    so the report shows how many flags the guard cleared — the toxic
    counts above are already post-guard.
    """
    n = len(rows)
    labels = [MODEL_DISPLAY[k] for k in MODEL_KEYS]
    toxic_counts = [summaries[k]["toxic_count"] for k in MODEL_KEYS]
    toxic_rates = [summaries[k]["toxic_rate"] for k in MODEL_KEYS]

    # Toxic comments over time, bucketed by month (YYYY-MM).
    monthly = defaultdict(lambda: {k: 0 for k in MODEL_KEYS})
    for r in rows:
        ts = r.get("timestamp")
        if not ts:
            continue
        month = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m")
        for k in MODEL_KEYS:
            if r["models"][k]["toxic"]:
                monthly[month][k] += 1
    months = sorted(monthly)
    monthly_series = {
        k: [monthly[m][k] for m in months] for k in MODEL_KEYS
    }

    # Top 100 most toxic comments across ALL 3 models for the table:
    # rank every comment by the highest toxic probability any model gave
    # it, keep the top 100 that at least one model still flags toxic.
    # (A TF-IDF-only top 100 would show fewer than 100 rows whenever
    # TF-IDF flags fewer than 100 — on the Despacito test it flags 59.)
    # `rows` here are already guard-cleaned (see app.py), so this table
    # never shows a comment the guard cleared.
    def _max_prob(r):
        return max(r["models"][k]["toxic_prob"] for k in MODEL_KEYS)

    def _max_model(r):
        return max(MODEL_KEYS,
                   key=lambda k: r["models"][k]["toxic_prob"])

    top = sorted(
        (r for r in rows
         if any(r["models"][k]["toxic"] for k in MODEL_KEYS)),
        key=_max_prob, reverse=True)[:100]

    def esc(s):
        return (str(s).replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace('"', "&quot;"))

    summary_rows = "".join(
        f"<tr><td>{MODEL_DISPLAY[k]}</td><td>{summaries[k]['total']}</td>"
        f"<td>{summaries[k]['toxic_count']}</td>"
        f"<td>{summaries[k]['toxic_rate']:.1f}%</td>"
        f"<td>{summaries[k]['avg_toxic_prob']:.3f}</td></tr>"
        for k in MODEL_KEYS)

    if guard_stats is not None:
        guard_rows = "".join(
            f"<tr><td>{MODEL_DISPLAY[k]}</td>"
            f"<td>{guard_stats[k]['reviewed']}</td>"
            f"<td>{guard_stats[k]['cleared']}</td></tr>"
            for k in MODEL_KEYS)
        guard_section = f"""
<h2>Emoji guard</h2>
<p>This report is built only after the Emoji Guard has cleaned the
results, so every number and comment in it is post-guard. The models
flag hype emoji (hearts, fire, applause) as toxic, because emoji-heavy
training comments are often toxic. The guard re-scores each flagged
comment with the emoji removed, using the TF-IDF model as the arbiter,
and clears the flag when the words alone are clean. Threats with
negative emoji (knife, bomb, ...) are always kept.</p>
<table><tr><th>Model</th><th>Flags reviewed</th><th>Cleared</th></tr>
{guard_rows}</table>"""
    else:
        guard_section = """
<h2>Emoji guard</h2>
<p>The Emoji Guard was off for this analysis, so the counts above are the
raw model output, including flags caused only by emoji.</p>"""

    top_rows = "".join(
        f"<tr><td>{esc(r['username'])}</td><td>{esc(r['time'])}</td>"
        f"<td>{esc(r['text'][:160])}</td>"
        f"<td>{_max_prob(r):.2f}</td>"
        f"<td>{MODEL_DISPLAY[_max_model(r)]}</td></tr>"
        for r in top) or "<tr><td colspan='5'>No toxic comments found.</td></tr>"

    data_json = json.dumps({
        "labels": labels,
        "toxic_counts": toxic_counts,
        "toxic_rates": toxic_rates,
        "months": months,
        "monthly": {MODEL_DISPLAY[k]: monthly_series[k] for k in MODEL_KEYS},
    })

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Toxicity report — {esc(video['title'])}</title>
{_CHART_JS_TAG}
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:900px;margin:0 auto;padding:32px 20px;color:#1f2937}}
h1{{font-size:24px;margin:0 0 4px}} p.sub{{color:#6b7280;margin:0 0 24px}}
h2{{font-size:18px;margin:32px 0 12px}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.card{{border:1px solid #e5e7eb;border-radius:12px;padding:16px}}
.card .big{{font-size:28px;font-weight:700}} .card .lbl{{color:#6b7280;font-size:13px}}
.chart{{height:280px;margin:8px 0 24px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{text-align:left;padding:8px;border-bottom:1px solid #e5e7eb;vertical-align:top}}
th{{color:#6b7280;font-weight:600}}
footer{{color:#9ca3af;font-size:12px;margin-top:32px}}
</style></head><body>
<h1>Comment toxicity report</h1>
<p class="sub">{esc(video['title'])} — {esc(video.get('uploader',''))}<br>
<a href="{esc(video['url'])}">{esc(video['url'])}</a> · {n} comments analysed · {esc(generated_at)}</p>

<div class="cards">
{''.join(f'<div class="card"><div class="lbl">{MODEL_DISPLAY[k]} — toxic</div><div class="big">{summaries[k]["toxic_count"]}</div><div class="lbl">{summaries[k]["toxic_rate"]:.1f}% of comments · avg prob {summaries[k]["avg_toxic_prob"]:.2f}</div></div>' for k in MODEL_KEYS)}
</div>

<h2>Toxic comments by model</h2>
<div class="chart"><canvas id="c1"></canvas></div>
<h2>Toxic rate by model (%)</h2>
<div class="chart"><canvas id="c2"></canvas></div>
<h2>Toxic comments over time (by month)</h2>
<div class="chart"><canvas id="c3"></canvas></div>

<h2>Summary</h2>
<table><tr><th>Model</th><th>Comments</th><th>Toxic</th><th>Toxic rate</th><th>Avg toxic prob.</th></tr>
{summary_rows}</table>

{guard_section}

<h2>Most toxic comments (top 100, all models)</h2>
<table><tr><th>User</th><th>Time</th><th>Comment</th><th>Toxic prob.</th><th>Model</th></tr>
{top_rows}</table>

<footer>Models are our own, trained on the unified YouTube-toxicity dataset
(TF-IDF + Logistic Regression, CNN, BiLSTM + Attention). No pretrained
BERT/MuRIL model was used. Generated by the YouTube Toxicity Analyser.</footer>

<script>
const D = {data_json};
const ACCENT = ['#4f46e5','#0ea5e9','#f59e0b'];
new Chart(document.getElementById('c1'), {{type:'bar',
  data:{{labels:D.labels, datasets:[{{label:'Toxic comments', data:D.toxic_counts, backgroundColor:ACCENT}}]}},
  options:{{responsive:true, maintainAspectRatio:false, plugins:{{legend:{{display:false}}}}}}}});
new Chart(document.getElementById('c2'), {{type:'bar',
  data:{{labels:D.labels, datasets:[{{label:'Toxic rate %', data:D.toxic_rates, backgroundColor:ACCENT}}]}},
  options:{{responsive:true, maintainAspectRatio:false, plugins:{{legend:{{display:false}}}}}}}});
new Chart(document.getElementById('c3'), {{type:'line',
  data:{{labels:D.months, datasets:Object.keys(D.monthly).map((k,i)=>({{label:k, data:D.monthly[k], borderColor:ACCENT[i], backgroundColor:ACCENT[i], tension:0.2}}))}},
  options:{{responsive:true, maintainAspectRatio:false}}}});
</script>
</body></html>"""


def save_report(video, summaries, rows, reports_dir, guard_stats=None):
    """Write the report file. Returns (path, filename)."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{video['video_id']}_{stamp}.html"
    path = reports_dir / filename
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    path.write_text(build_report_html(video, summaries, rows, generated_at,
                                      guard_stats=guard_stats),
                    encoding="utf-8")
    return path, filename
