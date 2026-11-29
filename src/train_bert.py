"""
train_bert.py — PRETRAINED BASELINE ONLY: fine-tune MuRIL (comparison).

Run (small, CPU-safe — the default):
  .venv/bin/python src/train_bert.py --max-train 8000 --epochs 1
Run (full, Colab GPU only):
  .venv/bin/python src/train_bert.py --max-train 0 --epochs 3 --batch-size 32

This script is DELIBERATELY separate from the own-model scripts.
Its output file is named results_muril_BASELINE.json — the word
BASELINE is in the filename so it can never be mistaken for an own model.

What it does:
  - Loads google/muril-base-cased (pretrained by Google) + a 6-label head.
  - Fine-tunes on OUR train split (text_clean, MuRIL's own tokenizer —
    that tokenizer belongs to the pretrained model, which is exactly
    why this is a baseline, not an own model).
  - Masked BCE: -1 entries are excluded from the loss, same as the own models.
  - Same evaluation as every other model (evaluate.py full_report),
    so the numbers are comparable.

Compute warning (honest): MuRIL has 237M parameters. On this CPU-only
machine, 8,000 rows x 1 epoch takes tens of minutes. The full 218k-row
run is a Colab-GPU job — do not start it here expecting it to finish.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import full_report, save_report  # noqa: E402
from models.bert_baseline import NUM_LABELS, PRETRAINED_MODEL_NAME  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)


def load_split(name):
    """Load one split: texts, Y (-1/0/1), languages, is_hatemoji_check."""
    df = pd.read_parquet(ROOT / "data" / "unified" / f"unified_{name}.parquet")
    texts = df["text_clean"].fillna("").tolist()
    Y = df[LABEL_COLS].to_numpy(dtype=np.int64)
    return texts, Y, df["language"].tolist(), df["is_hatemoji_check"].to_numpy()


def stratified_subsample(texts, Y, languages, max_train):
    """Same stratified subsample as train_deep.py (language+toxic, seed 42)."""
    if max_train <= 0 or len(texts) <= max_train:
        return texts, Y, languages
    key = [f"{lang}_{int(y)}" for lang, y in zip(languages, Y[:, 0])]
    idx = np.arange(len(texts))
    sub_idx, _ = train_test_split(idx, train_size=max_train, random_state=42,
                                  stratify=key)
    sub_idx = np.sort(sub_idx)
    print(f"  subsampled train: {len(texts):,} -> {len(sub_idx):,} (stratified, seed 42)")
    return ([texts[i] for i in sub_idx], Y[sub_idx],
            [languages[i] for i in sub_idx])


def stratified_idx(keys, n):
    """
    Stratified row indices for an eval subset, seed 42.
    keys: one stratum label per row (e.g. "english_1"). n=0 means all rows.
    Used so the MuRIL baseline can be scored on a smaller val/test subset
    on CPU — the subset size is recorded in the report, so subset-scored
    numbers are never passed off as full-test.
    """
    if n <= 0 or len(keys) <= n:
        return np.arange(len(keys))
    idx = np.arange(len(keys))
    sub, _ = train_test_split(idx, train_size=n, random_state=42, stratify=keys)
    return np.sort(sub)


def encode_batch(tokenizer, texts, max_len):
    """MuRIL tokenizer: truncation + padding to max_len, PyTorch tensors."""
    return tokenizer(texts, truncation=True, max_length=max_len,
                     padding="max_length", return_tensors="pt")


def predict_proba_batched(model, tokenizer, texts, max_len, batch_size=16):
    """Forward pass in batches. Returns probabilities (n, 6)."""
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = encode_batch(tokenizer, texts[i:i + batch_size], max_len)
            out = model(**batch)
            probs.append(torch.sigmoid(out.logits).numpy())
    return np.concatenate(probs, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune MuRIL baseline (comparison only).")
    parser.add_argument("--max-train", type=int, default=8000,
                        help="0 = full train (GPU job); default 8000 (CPU here)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                        help="bfloat16 halves model/optimizer memory (CPU-safe on this torch)")
    parser.add_argument("--freeze-embeddings", action="store_true",
                        help="Freeze the embedding table (151M of 237M params). "
                             "Saves ~1.8GB of gradients + Adam states. Standard "
                             "for a short fine-tune; embeddings are already good.")
    parser.add_argument("--grad-checkpointing", action="store_true",
                        help="Trade compute for activation memory (slower, less RAM).")
    parser.add_argument("--val-eval-size", type=int, default=0,
                        help="0 = full val; else stratified subset (CPU: use 6000)")
    parser.add_argument("--test-eval-size", type=int, default=0,
                        help="0 = full test; else stratified subset (CPU: use 6000)")
    args = parser.parse_args()

    print("=== PRETRAINED BASELINE ONLY: MuRIL fine-tune (comparison) ===")
    print(f"  checkpoint: {PRETRAINED_MODEL_NAME} (NOT an own model)")
    X_train, Y_train, lang_train, _ = load_split("train")
    X_val, Y_val, _, _ = load_split("val")
    X_test, Y_test, lang_test, check_test = load_split("test")
    X_train, Y_train, lang_train = stratified_subsample(
        X_train, Y_train, lang_train, args.max_train)
    # Eval subsets (CPU only): thresholds are tuned on the val subset and
    # the baseline is scored on the test subset. Sizes go in the report.
    # Val was loaded without a language column, so it stratifies by toxic only.
    val_idx = stratified_idx([str(int(y)) for y in Y_val[:, 0]], args.val_eval_size)
    test_idx = stratified_idx([f"{lang}_{int(y)}" for lang, y in zip(lang_test, Y_test[:, 0])],
                              args.test_eval_size)
    X_val = [X_val[i] for i in val_idx]
    Y_val = Y_val[val_idx]
    X_test = [X_test[i] for i in test_idx]
    Y_test = Y_test[test_idx]
    lang_test = [lang_test[i] for i in test_idx]
    check_test = check_test[test_idx]
    print(f"  train used {len(X_train):,} / val scored {len(X_val):,} / "
          f"test scored {len(X_test):,}")

    print("Loading MuRIL tokenizer + model ...")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_NAME, num_labels=NUM_LABELS,
        problem_type="multi_label_classification", dtype=dtype)
    print(f"  parameters: {sum(p.numel() for p in model.parameters()):,} "
          f"(dtype {args.dtype})")
    if args.freeze_embeddings:
        # Freeze the embedding table (151M params): no gradients and no
        # Adam states for it. The embeddings were already trained by
        # Google on 17 Indian languages + English — fine-tuning them on
        # 8k rows adds little and costs ~1.8GB of RAM.
        for param in model.bert.embeddings.parameters():
            param.requires_grad = False
        n_frozen = sum(p.numel() for p in model.bert.embeddings.parameters())
        print(f"  froze embeddings: {n_frozen:,} params (no grad / no Adam state)")
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        print("  gradient checkpointing ON (slower, less activation RAM)")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable parameters: {n_trainable:,}")

    # Per-label positive weights (known rows only), clipped to 20 — same
    # rule as the own models, so the comparison is fair.
    pw = []
    for j in range(len(LABEL_COLS)):
        y = Y_train[:, j]
        known = y != -1
        pos = int(y[known].sum())
        neg = int(known.sum() - pos)
        pw.append(min(max((neg / pos) if pos > 0 else 1.0, 1.0), 20.0))
    pos_weight = torch.tensor(pw, dtype=torch.float32)
    print(f"  pos_weights: {[round(float(w), 2) for w in pos_weight]}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Training loop (plain PyTorch, so the steps are visible — no Trainer
    # magic hiding what happens).
    Y_t = torch.tensor(Y_train, dtype=torch.float32)
    mask_t = torch.tensor((Y_train != -1), dtype=torch.float32)
    n = len(X_train)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n)
        total_loss, batches = 0.0, 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            batch_texts = [X_train[k] for k in idx]
            enc = encode_batch(tokenizer, batch_texts, args.max_len)
            yb = Y_t[idx]
            mb = mask_t[idx]
            optimizer.zero_grad()
            logits = model(**enc).logits
            loss = (criterion(logits, yb.clamp(min=0)) * mb).sum() / mb.sum()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
            if batches % 50 == 0:
                print(f"  epoch {epoch}: batch {batches}/{(n + args.batch_size - 1) // args.batch_size} "
                      f"loss {total_loss / batches:.4f} ({time.time() - t0:.0f}s)")
        print(f"  epoch {epoch}/{args.epochs}: loss {total_loss / max(batches, 1):.4f} "
              f"({time.time() - t0:.0f}s)")

    # Save the fine-tuned baseline (clearly named as a baseline).
    save_dir = MODELS / "muril_baseline"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved: {save_dir}")

    print("Predicting full val + full test ...")
    proba_val = predict_proba_batched(model, tokenizer, X_val, args.max_len)
    proba_test = predict_proba_batched(model, tokenizer, X_test, args.max_len)
    np.save(OUT / "proba_muril_baseline_val.npy", proba_val)
    np.save(OUT / "proba_muril_baseline_test.npy", proba_test)

    report = full_report("muril_baseline_PRETRAINED", Y_val, proba_val,
                         Y_test, proba_test, lang_test, check_test)
    report["training"] = {
        "pretrained_checkpoint": PRETRAINED_MODEL_NAME,
        "is_own_model": False,
        "max_train": args.max_train,
        "train_rows_used": int(len(X_train)),
        "val_rows_used": int(len(X_val)),
        "test_rows_used": int(len(X_test)),
        "epochs": args.epochs,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "dtype": args.dtype,
        "freeze_embeddings": args.freeze_embeddings,
        "grad_checkpointing": args.grad_checkpointing,
        "note": "Memory-limited CPU config: embeddings frozen + "
                "bfloat16 (if used) because a full fp32 fine-tune "
                "was OOM-killed on this 6GB machine. Full fine-tune "
                "is a Colab-GPU job (see README).",
    }
    save_report(report, OUT / "results_muril_BASELINE.json")
    print(f"Saved: {OUT / 'results_muril_BASELINE.json'}")
    print(f"  TEST macro-F1: {report['test']['macro_f1']:.4f}  "
          f"micro-F1: {report['test']['micro_f1']:.4f}")
    for label, m in report["test"]["per_label"].items():
        print(f"    {label:14s} F1 {m['f1']:.3f}  P {m['precision']:.3f}  "
              f"R {m['recall']:.3f}  (thr {m['threshold']:.2f})")
    print(f"  Test by language: {report['test_by_language']}")
    print(f"  HatemojiCheck toxic F1: {report['test_hatemoji_check']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
