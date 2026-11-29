"""
build_vocab.py — build OUR vocabulary from the training split only.

Run:  .venv/bin/python src/build_vocab.py [--vocab-size 20000]

Input:  data/unified/unified_train.parquet (text_demojized column)
Output: models/vocab.json  (token -> id, <pad>=0, <unk>=1)

Why "train only": building the vocab from val/test would leak test
words into training. The vocab is a learned artefact — it must come
from train alone. Words in val/test that are not in the vocab become
<unk> at evaluation time. That is correct and honest.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.tokenizer import build_vocab, save_vocab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Build vocab from train split.")
    parser.add_argument("--vocab-size", type=int, default=20_000)
    parser.add_argument("--min-freq", type=int, default=5)
    args = parser.parse_args()

    train_path = ROOT / "data" / "unified" / "unified_train.parquet"
    print(f"Reading {train_path} ...")
    train = pd.read_parquet(train_path, columns=["text_demojized"])
    print(f"  train rows: {len(train):,}")

    # Build vocab from train texts only.
    vocab, counter = build_vocab(train["text_demojized"],
                                 vocab_size=args.vocab_size,
                                 min_freq=args.min_freq)
    print(f"  distinct tokens in train: {len(counter):,}")
    print(f"  vocab size (incl. <pad>, <unk>): {len(vocab):,}")
    print(f"  most frequent: {counter.most_common(10)}")

    out = save_vocab(vocab, ROOT / "models" / "vocab.json")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
