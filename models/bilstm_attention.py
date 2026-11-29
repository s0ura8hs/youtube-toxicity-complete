"""
bilstm_attention.py — OWN deep model 2: BiLSTM + Attention (MAIN model).

Architecture (draw this on the board in the viva):
    tokens (ids, length MAX_LEN)
      -> Embedding (vocab x 128, LEARNED from our data, random start)
      -> Dropout 0.3
      -> BiLSTM, hidden 128 per direction (256 total), 1 layer
         * forward LSTM reads left->right, backward reads right->left,
           so each word's representation knows both its neighbours.
      -> Attention: a learned score per word, softmax over the words,
         weighted sum = one 256-dim summary of the whole comment.
         * Attention lets the model "point at" the toxic words.
           In the report we can show which words got high attention.
      -> Dropout 0.3 -> Linear 256 -> 6 (one logit per label)
      -> sigmoid at evaluation time (BCEWithLogitsLoss in training)

Why this is the MAIN own model:
  - It understands word order and context, which TF-IDF cannot.
  - Attention gives an explanation for every prediction (which words
    mattered) — teachers like that more than a black-box score.
  - It is still fully ours: random start, trained only on our data.

Cost note (honest): a BiLSTM is ~3-5x slower to train than the CNN
on CPU. That is why train_deep.py trains the CNN first, and why the
default deep-training subset here is 60k rows on CPU — the full
218k-row run is a Colab-GPU job (see src/train_deep.py --max-train 0).
"""

import torch
import torch.nn as nn


class OwnBiLSTMAttention(nn.Module):
    """BiLSTM + dot-free additive attention. vocab_size from our vocab."""

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128,
                 num_labels=6, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        # bidirectional=True -> output is 2*hidden_dim per word.
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True,
                            bidirectional=True)
        # Attention: 256 -> 128 (tanh) -> 1 score per word.
        self.attn = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.fc = nn.Linear(2 * hidden_dim, num_labels)

    def forward(self, x):
        """
        x: LongTensor (batch, max_len) of token ids.
        Returns (logits, attention_weights):
          logits: FloatTensor (batch, 6)
          attention_weights: FloatTensor (batch, max_len), rows sum to 1.
            Use them in the report to show which words the model used.
        """
        emb = self.dropout(self.embedding(x))   # (batch, len, embed)
        # LSTM outputs: (batch, len, 2*hidden). Masking is not used;
        # padding tokens are id 0 and their embeddings stay zero, and
        # attention learns to ignore them (their scores stay low).
        out, _ = self.lstm(emb)
        # Attention scores per word, softmax over the sequence.
        scores = self.attn(out).squeeze(-1)     # (batch, len)
        weights = torch.softmax(scores, dim=1)  # (batch, len)
        # Weighted sum of LSTM outputs = comment summary.
        summary = torch.bmm(weights.unsqueeze(1), out).squeeze(1)
        summary = self.dropout(summary)
        return self.fc(summary), weights


def count_parameters(model):
    """Total trainable parameters — quote this in the report."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
