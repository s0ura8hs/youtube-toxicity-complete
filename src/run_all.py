"""
run_all.py — run the whole pipeline in order, with one command.

Run:  .venv/bin/python src/run_all.py
      (from ~/workspace/youtube-toxicity)

Order:
  0. download_data.py          — download all raw files (single files)
  1. 01_preprocess_jigsaw.py   — English multi-label
  2. 02_preprocess_hinglish.py — Hindi / Hinglish (PRISM + MC + HASOC)
  3. 03_preprocess_emoji.py    — HatemojiBuild + HatemojiCheck
  4. 04_combine_unified_db.py  — one unified Parquet + SQLite database

Each step writes its own stats JSON into outputs/. If any step fails,
the script stops immediately (check=True) — it never silently
continues with a partial database.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
# Fall back to the current interpreter if the venv python is missing
# (e.g. running on a machine where the venv is named differently).
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable

STEPS = [
    "src/download_data.py",
    "src/01_preprocess_jigsaw.py",
    "src/02_preprocess_hinglish.py",
    "src/03_preprocess_emoji.py",
    "src/04_combine_unified_db.py",
]


def main():
    print(f"Using Python: {PY}")
    print(f"Project root: {ROOT}\n")
    for i, step in enumerate(STEPS, start=1):
        print(f"\n{'=' * 70}\nSTEP {i}/{len(STEPS)}: {step}\n{'=' * 70}")
        subprocess.run([PY, str(ROOT / step)], check=True, cwd=ROOT)
    print("\nAll steps done.")
    print("  Unified DB: data/unified/unified.parquet")
    print("  SQLite DB:  data/unified/unified.sqlite  (tables: comments, label_map)")
    print("  Splits:     data/unified/unified_train/val/test.parquet")
    print("  Stats:      outputs/stats_*.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
