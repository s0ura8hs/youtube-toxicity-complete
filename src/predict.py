"""
predict.py — score NEW comments with a trained OWN model.

Run:
  .venv/bin/python src/predict.py --model tfidf_lr --text "you are a chutiya"
  .venv/bin/python src/predict.py --model bilstm --file comments.txt
  echo "I will kill you" | .venv/bin/python src/predict.py --model cnn

  --model: tfidf_lr | cnn | bilstm  (default: tfidf_lr — it scored
           highest in the CPU run here; see outputs/results_*.json)
  --text:  one comment on the command line
  --file:  a text file, one comment per line
  (no --text/--file: reads lines from stdin)

Output: one JSON object per comment:
  {"text": ..., "toxic": 0.87, ..., "predicted_labels": ["toxic", "insult"]}
  Probabilities come from the model; predicted_labels use the thresholds
  tuned on VAL (stored in outputs/results_<model>.json) — the same
  thresholds the test scores were computed with.

This is the script the YouTube Data API step will call later:
fetch comments -> predict.py -> scored comments.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.bilstm_attention import OwnBiLSTMAttention  # noqa: E402
from models.cnn import OwnCNN  # noqa: E402
from models.tokenizer import encode, load_vocab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

# Results file per model (holds the VAL-tuned thresholds).
RESULTS_FILE = {
    "tfidf_lr": OUT / "results_tfidf_lr.json",
    "cnn": OUT / "results_cnn.json",
    "bilstm": OUT / "results_bilstm.json",
}


def load_thresholds(model_name):
    """VAL-tuned thresholds for a model; default 0.5 if no results file yet."""
    path = RESULTS_FILE[model_name]
    if not path.exists():
        return [0.5] * len(LABEL_COLS)
    report = json.loads(path.read_text(encoding="utf-8"))
    return [report["thresholds"][label] for label in LABEL_COLS]


class OwnModelScorer:
    """Loads one trained own model and scores lists of comments."""

    def __init__(self, model_name):
        self.model_name = model_name
        self.thresholds = load_thresholds(model_name)
        if model_name == "tfidf_lr":
            # TF-IDF uses text_demojized (emoji are :name: words).
            with open(MODELS / "tfidf_vectorizer.pkl", "rb") as f:
                self.vectorizer = pickle.load(f)
            with open(MODELS / "tfidf_lr.pkl", "rb") as f:
                self.models = pickle.load(f)
            self.deep = None
        else:
            # Deep models: rebuild the architecture, load the weights.
            ckpt = torch.load(MODELS / f"{model_name}.pt", map_location="cpu",
                              weights_only=False)
            vocab = load_vocab(MODELS / "vocab.json")
            self.vocab = vocab
            self.max_len = ckpt["max_len"]
            if model_name == "cnn":
                self.deep = OwnCNN(ckpt["vocab_size"],
                                   embed_dim=ckpt["embed_dim"])
            else:
                self.deep = OwnBiLSTMAttention(
                    ckpt["vocab_size"], embed_dim=ckpt["embed_dim"],
                    hidden_dim=ckpt["hidden_dim"])
            self.deep.load_state_dict(ckpt["state_dict"])
            self.deep.eval()

    def predict_proba(self, texts):
        """Return probabilities, shape (n, 6). Texts are raw comments."""
        if self.model_name == "tfidf_lr":
            # TF-IDF needs demojized text: spell emoji out first.
            from emoji import demojize
            demojized = [demojize(t) for t in texts]
            X = self.vectorizer.transform(demojized)
            proba = np.zeros((len(texts), len(LABEL_COLS)))
            for j, model in enumerate(self.models):
                proba[:, j] = model.predict_proba(X)[:, 1] if model else 0.0
            return proba
        # Deep models: our own tokenizer + vocab (emoji are demojized
        # inside encode via the :name: tokens — so demojize first too).
        from emoji import demojize
        X = np.array([encode(demojize(t), self.vocab, self.max_len)
                      for t in texts], dtype=np.int32)
        with torch.no_grad():
            out = self.deep(torch.tensor(X, dtype=torch.long))
            logits = out[0] if isinstance(out, tuple) else out
            return torch.sigmoid(logits).numpy()

    def score(self, texts):
        """Score comments -> list of dicts with probs + predicted labels."""
        proba = self.predict_proba(texts)
        results = []
        for text, p in zip(texts, proba):
            labels = [LABEL_COLS[j] for j in range(len(LABEL_COLS))
                      if p[j] >= self.thresholds[j]]
            results.append({
                "text": text,
                "probabilities": {LABEL_COLS[j]: round(float(p[j]), 4)
                                  for j in range(len(LABEL_COLS))},
                "predicted_labels": labels,
            })
        return results


def read_input(args):
    """Collect comments from --text, --file, or stdin (one per line)."""
    if args.text is not None:
        return [args.text]
    if args.file is not None:
        return [line.strip() for line in Path(args.file).read_text(
            encoding="utf-8").splitlines() if line.strip()]
    return [line.strip() for line in sys.stdin if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Score comments with an own model.")
    parser.add_argument("--model", choices=["tfidf_lr", "cnn", "bilstm"],
                        default="tfidf_lr")
    parser.add_argument("--text", default=None)
    parser.add_argument("--file", default=None)
    args = parser.parse_args()

    texts = read_input(args)
    if not texts:
        print("No comments given. Use --text, --file, or pipe lines on stdin.",
              file=sys.stderr)
        return 1
    scorer = OwnModelScorer(args.model)
    for result in scorer.score(texts):
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
