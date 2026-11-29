"""
train_deep.py — train OWN deep models: CNN and BiLSTM+Attention.

Run:
  .venv/bin/python src/train_deep.py --model both
  .venv/bin/python src/train_deep.py --model cnn --max-train 60000 --epochs 3
  .venv/bin/python src/train_deep.py --model bilstm --max-train 60000 --epochs 3
  .venv/bin/python src/train_deep.py --model both --max-train 0  # FULL train (GPU job)

Why --max-train defaults to 60,000 (and why that is stated, not hidden):
  - This machine has NO GPU (CPU only, 4 threads). A BiLSTM epoch on
    the full 218,116 train rows would take hours here.
  - 60,000 rows, stratified by (language, toxic) with seed 42, keeps
    the language mix and the 17.4% toxic rate of the full train set,
    and trains in tens of minutes on CPU. The results are REAL results
    on that 60k training set — the report records max_train=60000.
  - TF-IDF+LR (train_tfidf.py) already covers the full 218k on CPU.
  - For the full 218k deep run, use a Colab GPU (free T4) with
    --max-train 0 --epochs 3. Same code, same seed, no other change.

Inputs:  data/unified/unified_train/val/test.parquet, models/vocab.json
         (build it first: .venv/bin/python src/build_vocab.py)
Outputs (per model <name> in {cnn, bilstm}):
  models/<name>.pt                 (state_dict + config)
  outputs/results_<name>.json      (val + test report, thresholds on val)
  outputs/history_<name>.json      (train loss + val macro-F1 per epoch)
  outputs/proba_<name>_val.npy / proba_<name>_test.npy

Labels: -1 entries are MASKED in the loss (never treated as 0).
Text: text_demojized, encoded with OUR vocab (models/tokenizer.py).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import full_report, save_report  # noqa: E402
from models.bilstm_attention import OwnBiLSTMAttention  # noqa: E402
from models.cnn import OwnCNN  # noqa: E402
from models.tokenizer import encode, load_vocab  # noqa: E402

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
    texts = df["text_demojized"].fillna("").tolist()
    Y = df[LABEL_COLS].to_numpy(dtype=np.int64)
    return texts, Y, df["language"].tolist(), df["is_hatemoji_check"].to_numpy()


def stratified_subsample(texts, Y, languages, max_train):
    """
    Stratified subsample of the train set, by (language, toxic).
    Keeps the language mix and toxic rate. Seed 42. Returns the
    subsampled (texts, Y, languages). max_train=0 means "no subsample".
    """
    if max_train <= 0 or len(texts) <= max_train:
        return texts, Y, languages
    key = [f"{lang}_{int(y)}" for lang, y in zip(languages, Y[:, 0])]
    idx = np.arange(len(texts))
    sub_idx, _ = train_test_split(idx, train_size=max_train, random_state=42,
                                  stratify=key)
    sub_idx = np.sort(sub_idx)
    print(f"  subsampled train: {len(texts):,} -> {len(sub_idx):,} "
          f"(stratified by language+toxic, seed 42)")
    return ([texts[i] for i in sub_idx], Y[sub_idx],
            [languages[i] for i in sub_idx])


def encode_all(texts, vocab, max_len):
    """Encode a list of texts into a numpy int32 array (n, max_len)."""
    return np.array([encode(t, vocab, max_len) for t in texts],
                    dtype=np.int32)


def pos_weights(Y):
    """
    Per-label positive weights for BCE: neg/pos on KNOWN rows only.
    Clipped to [1, 20]: without clipping, 'threat' (very rare) would
    get a weight of ~300 and dominate the loss. The clip is reported
    here so the choice is visible, not hidden.
    """
    weights = []
    for j in range(len(LABEL_COLS)):
        y = Y[:, j]
        known = y != -1
        pos = int(y[known].sum())
        neg = int(known.sum() - pos)
        w = (neg / pos) if pos > 0 else 1.0
        weights.append(min(max(w, 1.0), 20.0))
    return torch.tensor(weights, dtype=torch.float32)


def predict_proba_batched(model, X, batch_size=256):
    """Forward pass in batches. Returns probabilities (n, 6)."""
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i:i + batch_size], dtype=torch.long)
            out = model(batch)
            logits = out[0] if isinstance(out, tuple) else out
            probs.append(torch.sigmoid(logits).numpy())
    return np.concatenate(probs, axis=0)


def macro_f1_at_05(Y, proba):
    """Quick val macro-F1 at threshold 0.5 (for early stopping only)."""
    f1s = []
    for j in range(len(LABEL_COLS)):
        y = Y[:, j]
        known = y != -1
        if known.sum() == 0 or y[known].sum() == 0:
            continue
        pred = (proba[known, j] >= 0.5).astype(int)
        f1s.append(f1_score(y[known], pred, zero_division=0))
    return float(np.mean(f1s)) if f1s else 0.0


def train_one(name, X_train, Y_train, X_val_eval, Y_val_eval,
              vocab_size, args):
    """
    Train ONE deep model (cnn or bilstm). Returns (model, history).
    Early stopping: patience 2 epochs on val-eval macro-F1 (thr 0.5).
    Best checkpoint (by that metric) is kept and returned.
    """
    # Build the model: random start, no pretrained weights.
    if name == "cnn":
        model = OwnCNN(vocab_size, embed_dim=args.embed_dim,
                       num_filters=100, filter_sizes=(3, 4, 5))
    else:
        model = OwnBiLSTMAttention(vocab_size, embed_dim=args.embed_dim,
                                   hidden_dim=args.hidden_dim)
    print(f"  {name}: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Masked BCE with per-label positive weights.
    pw = pos_weights(Y_train)
    print(f"  pos_weights (clipped to 20): {[round(float(w), 2) for w in pw]}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Torch tensors for training (kept in RAM: 60k x 80 int32 ~ 19 MB).
    X_t = torch.tensor(X_train, dtype=torch.long)
    Y_t = torch.tensor(Y_train, dtype=torch.float32)
    mask_t = (Y_train != -1)  # True where the label is known.
    mask_t = torch.tensor(mask_t, dtype=torch.float32)
    n = len(X_train)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size

    history = {"train_loss": [], "val_macro_f1_05": []}
    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        # Shuffle once per epoch (same permutation for X and Y).
        perm = torch.randperm(n)
        X_t, Y_t, mask_t = X_t[perm], Y_t[perm], mask_t[perm]
        total_loss, batches = 0.0, 0
        for i in range(0, n, args.batch_size):
            xb = X_t[i:i + args.batch_size]
            yb = Y_t[i:i + args.batch_size]
            mb = mask_t[i:i + args.batch_size]
            optimizer.zero_grad()
            out = model(xb)
            logits = out[0] if isinstance(out, tuple) else out
            # Masked loss: unknown (-1) entries contribute 0.
            # BCE target for -1 rows is irrelevant (masked out) — we
            # pass 0.0 as the target there; the mask zeroes the loss.
            loss = (criterion(logits, yb.clamp(min=0)) * mb).sum() / mb.sum()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        train_loss = total_loss / max(batches, 1)
        # Eval on the val subset (fast, for early stopping).
        proba_val = predict_proba_batched(model, X_val_eval)
        val_f1 = macro_f1_at_05(Y_val_eval, proba_val)
        history["train_loss"].append(train_loss)
        history["val_macro_f1_05"].append(val_f1)
        print(f"  epoch {epoch}/{args.epochs}: loss {train_loss:.4f}  "
              f"val macro-F1@0.5 {val_f1:.4f}  ({time.time() - t0:.0f}s)")
        # Early stopping on val macro-F1.
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  early stopping (no val improvement for {args.patience} epochs)")
                break
    # Restore the best checkpoint.
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best val macro-F1@0.5: {best_f1:.4f}")
    return model, history


def main():
    parser = argparse.ArgumentParser(description="Train own CNN / BiLSTM models.")
    parser.add_argument("--model", choices=["cnn", "bilstm", "both"], default="both")
    parser.add_argument("--max-train", type=int, default=60_000,
                        help="0 = full train (GPU job); default 60000 (CPU here)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--val-eval-size", type=int, default=8000)
    args = parser.parse_args()

    vocab_path = MODELS / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(
            "models/vocab.json not found. Run: .venv/bin/python src/build_vocab.py first.")
    vocab = load_vocab(vocab_path)
    print(f"Vocab size: {len(vocab):,}")

    print("Loading splits ...")
    X_train_text, Y_train, lang_train, _ = load_split("train")
    X_val_text, Y_val, _, _ = load_split("val")
    X_test_text, Y_test, lang_test, check_test = load_split("test")
    print(f"  train {len(X_train_text):,} / val {len(X_val_text):,} / test {len(X_test_text):,}")

    # Subsample train (stratified) if requested; val/test are NEVER subsampled
    # for the FINAL report — only the per-epoch monitoring uses a val subset.
    X_train_text, Y_train, lang_train = stratified_subsample(
        X_train_text, Y_train, lang_train, args.max_train)

    print("Encoding texts with OUR vocab ...")
    X_train = encode_all(X_train_text, vocab, args.max_len)
    X_val = encode_all(X_val_text, vocab, args.max_len)
    X_test = encode_all(X_test_text, vocab, args.max_len)
    # Per-epoch monitoring uses the first val_eval_size val rows (val is
    # already shuffled by the stratified split, so "first N" is unbiased).
    X_val_eval = X_val[:args.val_eval_size]
    Y_val_eval = Y_val[:args.val_eval_size]

    names = ["cnn", "bilstm"] if args.model == "both" else [args.model]
    for name in names:
        t0 = time.time()
        print(f"\n=== Train OWN model: {name} (max_train={args.max_train}, "
              f"epochs={args.epochs}, max_len={args.max_len}) ===")
        model, history = train_one(name, X_train, Y_train, X_val_eval,
                                   Y_val_eval, len(vocab), args)
        # Save the model (state_dict + config, so it can be reloaded).
        torch.save({
            "model": name,
            "state_dict": model.state_dict(),
            "vocab_size": len(vocab),
            "max_len": args.max_len,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "max_train": args.max_train,
        }, MODELS / f"{name}.pt")
        print(f"Saved: {MODELS / f'{name}.pt'}")

        # Final probabilities on FULL val + FULL test (batched).
        print("Predicting full val + full test ...")
        proba_val = predict_proba_batched(model, X_val)
        proba_test = predict_proba_batched(model, X_test)
        np.save(OUT / f"proba_{name}_val.npy", proba_val)
        np.save(OUT / f"proba_{name}_test.npy", proba_test)

        report = full_report(f"{name}_own", Y_val, proba_val, Y_test,
                             proba_test, lang_test, check_test)
        report["training"] = {
            "max_train": args.max_train,
            "train_rows_used": int(len(X_train)),
            "epochs_run": len(history["train_loss"]),
            "max_len": args.max_len,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "history": history,
        }
        save_report(report, OUT / f"results_{name}.json")
        print(f"Saved: {OUT / f'results_{name}.json'}")
        print(f"  TEST macro-F1: {report['test']['macro_f1']:.4f}  "
              f"micro-F1: {report['test']['micro_f1']:.4f}")
        for label, m in report["test"]["per_label"].items():
            print(f"    {label:14s} F1 {m['f1']:.3f}  P {m['precision']:.3f}  "
                  f"R {m['recall']:.3f}  (thr {m['threshold']:.2f})")
        print(f"  Test by language: {report['test_by_language']}")
        print(f"  HatemojiCheck toxic F1: {report['test_hatemoji_check']}")
        print(f"  Time for {name}: {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
