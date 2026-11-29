# Hosting the Toxicity Analyser Website

The website is the Flask app in `website/`. It needs `src/`, `models/` and
`website/` only — the 688 MB `data/` folder is **not** needed at runtime.

## Option A — Render (free, recommended)

Free tier: 512 MB RAM. The app was measured at ~360 MB with all 3 models
loaded, so it fits, with some headroom. Free services sleep after 15
minutes with no visitors; the first visit after that takes ~1 minute
while it wakes up and loads the models.

1. Push this project to GitHub (`.gitignore` already excludes `.venv/`
   and `data/`, so the repo is ~30 MB):
   ```powershell
   git init
   git add .
   git commit -m "YouTube toxicity analyser"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/youtube-toxicity.git
   git push -u origin main
   ```
2. Go to https://dashboard.render.com → **New +** → **Web Service** →
   pick the repo. Render reads `render.yaml` and fills in everything.
3. Click **Create Web Service**. The first build takes ~5–10 minutes
   (CPU torch is a big download). Wait for "Live".
4. Open the URL Render gives you, e.g.
   `https://youtube-toxicity-analyser.onrender.com`.

That is it. No API key, no settings to change.

## Option B — Hugging Face Spaces (free, more RAM)

If Render ever runs out of memory, use a Space instead: free CPU Spaces
have 16 GB RAM. Create a Space with the **Docker** SDK, and push these
files: `website/`, `src/`, `models/`, `requirements.txt`, plus a
`Dockerfile` with:
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt
COPY src/ ./src/
COPY models/ ./models/
COPY website/ ./website/
WORKDIR /app/website
CMD ["gunicorn", "-w", "1", "--threads", "4", "--bind", "0.0.0.0:7860", "app:app"]
```

## Option C — quick demo on your own Wi-Fi (no hosting)

To show it to someone in the same room, no hosting is needed. Run it
and open your laptop's IP address from their phone:
```powershell
cd website
python app.py
```
Then open `http://<your-laptop-IP>:5000` (find the IP with `ipconfig`).
This works only while your laptop is on and the app is running.

## Things to know before you host

- **YouTube fetching is less reliable on a server than on your laptop.**
  Datacentre IPs get YouTube's bot challenge more often. The fetcher
  already tries the Android client first and retries once; if YouTube
  still blocks it, the site shows a plain error. It works, but not
  100% of the time.
- **Jobs live in memory.** If the server restarts, old result pages and
  downloads are gone — run the analysis again. Never run more than
  1 gunicorn worker, or the progress page breaks.
- **First visit is slow.** The 3 models load on first use (~10 seconds
  here, longer on a small free server). After that, scoring is fast.
- **HTTPS is included.** Render gives you a free `https://` URL.
- **Cost:** $0 on Render free. If you outgrow it, Render's paid plans
  start at $7/month.
