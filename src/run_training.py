"""
run_training.py — run ALL training in order, with one command.

Run:  .venv/bin/python src/run_training.py
      (from ~/workspace/youtube-toxicity; CPU-only machine)

Order:
  0. src/build_vocab.py        — OUR vocab from train only (20k tokens)
  1. src/train_tfidf.py        — OWN TF-IDF+LR, FULL 218k train (CPU, minutes)
  2. src/train_deep.py --model both --max-train 60000 --epochs 3
                               — OWN CNN + BiLSTM, 60k stratified subset (CPU)
  3. src/train_bert.py --max-train 8000 --epochs 1
                               — PRETRAINED MuRIL baseline ONLY (comparison)

Each step writes its own results JSON into outputs/. If any step fails,
the script stops immediately — it never silently continues with a
partial results table.

Full-data runs (Colab GPU, free T4):
  .venv/bin/python src/train_deep.py --model both --max-train 0 --epochs 3
  .venv/bin/python src/train_bert.py --max-train 0 --epochs 3 --batch-size 32
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable

# (script, args) — in order. Keep the defaults honest: the deep and BERT
# steps use the CPU-sized subsets documented in their own docstrings.
STEPS = [
    ("src/build_vocab.py", []),
    ("src/train_tfidf.py", []),
    ("src/train_deep.py", ["--model", "both", "--max-train", "60000", "--epochs", "3"]),
    # BERT step uses the memory-light flags: a full fp32 fine-tune was
    # OOM-killed on this 6GB CPU machine (2026-11-29). See train_bert.py.
    ("src/train_bert.py", ["--max-train", "8000", "--epochs", "1",
                           "--batch-size", "8", "--dtype", "bfloat16",
                           "--freeze-embeddings", "--grad-checkpointing"]),
]


def main():
    print(f"Using Python: {PY}")
    print(f"Project root: {ROOT}\n")
    for i, (step, args) in enumerate(STEPS, start=1):
        print(f"\n{'=' * 70}\nSTEP {i}/{len(STEPS)}: {step} {' '.join(args)}\n{'=' * 70}")
        subprocess.run([PY, str(ROOT / step)] + args, check=True, cwd=ROOT)
    print("\nAll training done.")
    print("  Results: outputs/results_tfidf_lr.json, results_cnn.json,")
    print("           results_bilstm.json, results_muril_BASELINE.json")
    print("  Models:  models/tfidf_*.pkl, models/cnn.pt, models/bilstm.pt,")
    print("           models/muril_baseline/  (pretrained baseline only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
