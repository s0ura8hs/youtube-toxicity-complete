"""
tokenizer.py — OUR OWN tokenizer + vocabulary.

This is the file that answers the teacher's question
"did you just use Hugging Face?"

  - NO Hugging Face tokenizer is used here.
  - NO pretrained embeddings are used here.
  - The vocabulary is built ONLY from OUR training data
    (unified_train.parquet, text_demojized column).
  - Every word the model knows is a word that appeared in our data.

How it works (3 steps, all explainable in a viva):
  1. Take text_demojized, e.g. "I want to :knife: all women".
     Emoji are already spelled out as :knife:, so they become normal
     "words" the model can learn — that is the emoji handling.
  2. Lowercase, then find tokens with a regex:
       - [a-z0-9]+        English / Roman-Hindi words and numbers
       - :[a-z_]+:        demojized emoji, e.g. :knife:, :pouting_face:
       - [\u0900-\u097f]+ Devanagari words (Hindi in its own script)
  3. Count how often each token appears in the training data, keep the
     most frequent VOCAB_SIZE tokens (min frequency 5), add two special
     tokens: <pad> = 0 (padding) and <unk> = 1 (unknown word).

encode(text) turns a comment into a list of integer ids, padded or
truncated to MAX_LEN. That list is what the CNN / BiLSTM reads.
"""

import json
import re
from collections import Counter
from pathlib import Path

# Special tokens — fixed ids, never change them after training starts.
PAD_ID = 0
UNK_ID = 1

# Regex for one token. Order matters: emoji-names first, then words.
#   :knife:          -> demojized emoji
#   hello, chutiya   -> latin words (English + Roman Hinglish)
#   \u0939\u093f\u0928\u094d\u0926\u0940 -> Devanagari words
TOKEN_RE = re.compile(r":[a-z_]+:|[a-z0-9]+|[\u0900-\u097f]+")

DEFAULT_VOCAB_SIZE = 20_000
DEFAULT_MIN_FREQ = 5


def tokenize(text):
    """
    Turn ONE comment into a list of tokens (strings).
    Input is expected to be text_demojized (emoji already spelled out).
    Non-string input (NaN) -> empty list.
    """
    if not isinstance(text, str):
        return []
    # Lowercase first: "Toxic" and "toxic" are the same word for us.
    # Demojized names are already lowercase, so this does not hurt them.
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts, vocab_size=DEFAULT_VOCAB_SIZE, min_freq=DEFAULT_MIN_FREQ):
    """
    Build a vocabulary from an iterable of texts.
    Returns (vocab_dict, counter) where vocab_dict maps token -> id.
      - <pad> is always id 0, <unk> is always id 1.
      - The most frequent tokens get the lowest ids after that.
      - Tokens appearing fewer than min_freq times are dropped
        (they are usually typos — keeping them only adds noise).
    """
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    # Keep only frequent-enough tokens, most frequent first.
    frequent = [(tok, c) for tok, c in counter.most_common()
                if c >= min_freq][:vocab_size]
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for tok, _ in frequent:
        vocab[tok] = len(vocab)
    return vocab, counter


def save_vocab(vocab, path):
    """Save vocab as JSON: {token: id}. JSON keeps insertion order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, ensure_ascii=False, indent=0),
                    encoding="utf-8")
    return path


def load_vocab(path):
    """Load a vocab JSON file saved by save_vocab()."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encode(text, vocab, max_len):
    """
    Turn ONE comment into a fixed-length list of ids.
      - Unknown words -> UNK_ID (1).
      - Shorter than max_len -> padded with PAD_ID (0) at the end.
      - Longer than max_len -> truncated to max_len (keeps the start,
        where YouTube comments usually put the insult).
    Returns a list of exactly max_len ints.
    """
    ids = [vocab.get(tok, UNK_ID) for tok in tokenize(text)]
    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids = ids + [PAD_ID] * (max_len - len(ids))
    return ids
