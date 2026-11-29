"""
cnn.py — OWN deep model 1: CNN for text (Kim 2014 style).

Architecture (draw this on the board in the viva):
    tokens (ids, length MAX_LEN)
      -> Embedding (vocab x 128, LEARNED from our data, random start)
      -> 3 parallel Conv1d filters, sizes 3, 4, 5 (100 filters each)
         * size 3 catches 3-word phrases, size 5 catches 5-word phrases
      -> ReLU -> max-pool over time (keep the strongest phrase per filter)
      -> concat the 3 pooled vectors (300 numbers)
      -> Dropout 0.3 -> Linear 300 -> 6 (one logit per label)
      -> sigmoid at evaluation time (BCEWithLogitsLoss in training)

Why a CNN for toxicity:
  - Toxicity is often a short phrase ("you are a chutiya", "I will 🔪").
  - A convolution is a phrase detector; max-pooling keeps the single
    most toxic phrase in the comment, wherever it appears.
  - It does NOT need word order beyond the filter window, so it trains
    much faster than an LSTM on CPU — the practical deep model here.

All weights start random. Nothing is pretrained. The embedding table
is trained together with the rest of the network on OUR labels.
"""

import torch
import torch.nn as nn


class OwnCNN(nn.Module):
    """Kim-style CNN. vocab_size and padding_idx come from our vocab."""

    def __init__(self, vocab_size, embed_dim=128, num_filters=100,
                 filter_sizes=(3, 4, 5), num_labels=6, dropout=0.3):
        super().__init__()
        # Embedding: padding token (id 0) stays zero, never trained.
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # One Conv1d per filter size. in_channels = embed_dim.
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim,
                      out_channels=num_filters,
                      kernel_size=k)
            for k in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        # After concat: num_filters * len(filter_sizes) features.
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_labels)

    def forward(self, x):
        """
        x: LongTensor (batch, max_len) of token ids.
        Returns logits: FloatTensor (batch, 6), one per label.
        """
        # (batch, max_len, embed_dim) -> (batch, embed_dim, max_len)
        emb = self.embedding(x).transpose(1, 2)
        # For each filter size: conv -> ReLU -> max over time.
        pooled = []
        for conv in self.convs:
            c = torch.relu(conv(emb))          # (batch, filters, L)
            p = torch.max(c, dim=2)[0]          # (batch, filters)
            pooled.append(p)
        h = torch.cat(pooled, dim=1)            # (batch, filters*3)
        h = self.dropout(h)
        return self.fc(h)                       # (batch, 6) logits


def count_parameters(model):
    """Total trainable parameters — quote this in the report."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
