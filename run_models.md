# Run the Models on Your Laptop — Windows PowerShell

Open PowerShell inside the unzipped project folder (`youtube-toxicity`).

## 1. First-time setup

```powershell
cd C:\Users\YourName\Downloads\youtube-toxicity
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

If `py -3.12` does not work, use `python` instead (must be Python 3.12).
If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, then activate again.

Every command below runs with the venv activated, from the project folder.

## 2. Data — only if you want to rebuild it (the dataset is already in `data\unified\`)

```powershell
python src\run_all.py
```

Or step by step:

```powershell
python src\download_data.py
python src\01_preprocess_jigsaw.py
python src\02_preprocess_hinglish.py
python src\03_preprocess_emoji.py
python src\04_combine_unified_db.py
python src\fix_emoji_list.py
```

## 3. EDA (figures + correlation matrices)

```powershell
python src\eda.py
```

Figures go to `outputs\eda\figures\`, numbers to `outputs\eda\eda_stats.json`.

## 4. Train the models

```powershell
python src\build_vocab.py
python src\train_tfidf.py
python src\train_deep.py --model both --max-train 60000 --epochs 3
python src\compare_results.py
```

Or everything at once:

```powershell
python src\run_training.py
```

Train one deep model only:

```powershell
python src\train_deep.py --model cnn --max-train 60000 --epochs 3
python src\train_deep.py --model bilstm --max-train 60000 --epochs 3
```

Full-data deep run (needs a GPU — run on Google Colab, not on a laptop):

```powershell
python src\train_deep.py --model both --max-train 0 --epochs 3
```

## 5. Score comments

```powershell
python src\predict.py --model tfidf_lr --text "you are a chutiya"
python src\predict.py --model cnn --text "great video, thanks for sharing"
python src\predict.py --model bilstm --text "great video, thanks for sharing"
```

Score a file (one comment per line):

```powershell
python src\predict.py --model tfidf_lr --file comments.txt
```

## 6. Website (no YouTube API key needed)

```powershell
cd website
python app.py
```

Then open http://127.0.0.1:5000 in your browser. Stop with `Ctrl+C`.
To run it again later: activate the venv, `cd website`, `python app.py`.

To test the Emoji guard on its own (must print `FAILURES: 0`):

```powershell
python models\emoji_guard.py
```

## 7. BERT / MuRIL — Colab only, not trained here

No MuRIL weights exist in this project (the run was stopped). The script below is kept for a Colab GPU run only. Do not run it on a laptop CPU — it needs about 4 GB of memory and will fail.

```powershell
python src\train_bert.py --max-train 8000 --epochs 1 --batch-size 16
```

Full run (Colab GPU):

```powershell
python src\train_bert.py --max-train 0 --epochs 3 --batch-size 32
```
