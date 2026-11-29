"""
tfidf_lr.py — OWN baseline model 1: TF-IDF + Logistic Regression.

This is a REAL model of ours, not a downloaded one:
  - The TF-IDF vocabulary is built from OUR training comments only.
  - The Logistic Regression weights are learned from OUR labels only.
  - No pretrained weights anywhere in this file.

Why it is a good baseline (and what to say in the viva):
  - It is fast (minutes on a laptop CPU) and interpretable: you can
    list the words with the largest positive weights per label.
  - It is strong on short, keyword-heavy toxicity ("chutiya", slurs).
  - It is weak on word order, sarcasm and Hinglish spelling variants
    ("chutiya" vs "chutia" are different features to TF-IDF).
    The CNN / BiLSTM are there to beat it on exactly those points.

How it handles multi-label + missing labels (-1):
  - One binary Logistic Regression per label (OneVsRest), 6 models.
  - Each label's model trains ONLY on rows where that label is known
    (label != -1). Rows where the source never labelled that column
    are excluded for that label — never treated as 0.
  - class_weight='balanced' compensates for imbalance (e.g. threat
    has only 686 positives in the whole unified DB).

TF-IDF settings (chosen, not default):
  - Input text: text_demojized (emoji are words like :knife: here,
    so TF-IDF can learn them as features).
  - max_features=30,000, ngram_range=(1, 2) — single words + word
    pairs ("not toxic" vs "toxic" differ; bigrams catch some of that).
  - min_df=5 — ignore words appearing in fewer than 5 comments.
  - sublinear_tf=True — log-scale term frequency, so one word
    repeated 20 times does not count 20x.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def build_vectorizer(max_features=30_000):
    """
    Build the TF-IDF vectorizer. Nothing is fitted here — fitting
    (learning the vocabulary) happens in train() on OUR data.
    token_pattern: keep words of 2+ letters AND :emoji_name: tokens.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=5,
        sublinear_tf=True,
        token_pattern=r"(?u):[a-z_]+:|\b\w\w+\b",
    )


def train_tfidf_lr(X_train_texts, Y_train):
    """
    Train the TF-IDF + LR model.
      X_train_texts: list/array of text_demojized strings (train split).
      Y_train: numpy array shape (n, 6), values -1/0/1.
    Returns (vectorizer, classifier).
    OneVsRestClassifier trains 6 binary LRs. For labels with -1 rows,
    sklearn cannot mask them directly, so we train each label's LR
    separately on its known rows — see train_tfidf_lr_per_label()
    which this function calls. Kept as a wrapper for readability.
    """
    return train_tfidf_lr_per_label(X_train_texts, Y_train)


def train_tfidf_lr_per_label(X_train_texts, Y_train):
    """
    Train 6 separate binary Logistic Regressions, one per label,
    each on ONLY the rows where that label is known.
    Returns (vectorizer, list_of_6_models_or_None).
    A label with no positive examples would get None — that never
    happens on the full train split, but the code handles it so a
    small test run does not crash.
    """
    # 1. Fit TF-IDF on ALL train texts (vocabulary from train only,
    #    never from val/test — that would leak test words into training).
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_texts)
    # 2. One LR per label, on that label's known rows only.
    models = []
    for j, label in enumerate(LABEL_COLS):
        y = Y_train[:, j]
        known = y != -1
        if known.sum() == 0 or y[known].sum() == 0:
            models.append(None)
            continue
        lr = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            C=1.0,
        )
        lr.fit(X_train[known], y[known])
        models.append(lr)
    return vectorizer, models


def predict_proba(vectorizer, models, X_texts):
    """
    Predict probabilities, shape (n, 6).
    Unknown (-1) labels have no model only if training had no data;
    otherwise every column gets a probability in [0, 1].
    """
    X = vectorizer.transform(X_texts)
    proba = np.zeros((len(X_texts), len(LABEL_COLS)), dtype=float)
    for j, model in enumerate(models):
        if model is None:
            proba[:, j] = 0.0
        else:
            # predict_proba returns [P(0), P(1)]; we want P(1).
            proba[:, j] = model.predict_proba(X)[:, 1]
    return proba


def top_words(vectorizer, models, label, n=20):
    """
    Top-n words pushing a label toward 1 (for the report / viva).
    Returns a list of (word, weight) sorted by weight, highest first.
    """
    j = LABEL_COLS.index(label)
    model = models[j]
    if model is None:
        return []
    feature_names = vectorizer.get_feature_names_out()
    coef = model.coef_[0]
    top_idx = np.argsort(coef)[::-1][:n]
    return [(feature_names[i], float(coef[i])) for i in top_idx]
