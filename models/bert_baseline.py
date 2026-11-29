"""
bert_baseline.py — PRETRAINED BASELINE ONLY. Not an "own model".

This file exists so the comparison is honest and labelled:
  - Model: google/muril-base-cased (MuRIL — Multilingual Representations
    for Indian Languages). Pretrained by Google on 17 Indian languages
    + English. It is NOT ours and must NEVER be presented as ours.
  - What WE do with it: add a 6-label classification head and fine-tune
    it on OUR unified train split (src/train_bert.py). The fine-tuning
    is our work; the starting weights are Google's.
  - Why MuRIL and not plain BERT: plain BERT-base was trained mostly
    on English Wikipedia/Books. MuRIL was trained on Indian languages
    including Hindi (Devanagari + Roman), so it is the fair pretrained
    comparison for a Hindi/Hinglish dataset.

Rules for the report:
  - Always call it "MuRIL baseline (pretrained, for comparison only)".
  - Report its scores in a SEPARATE table/row from the own models.
  - If a teacher asks "is this your model?", the answer is "no —
    the own models are TF-IDF+LR, CNN and BiLSTM; MuRIL is the
    pretrained reference point."

Compute warning: fine-tuning MuRIL (237M parameters) on CPU is very
slow. The default in src/train_bert.py is 8,000 train rows, 1 epoch —
enough to prove the pipeline works and to get an indicative number.
The full run (218k rows, 2-3 epochs) is a Colab-GPU job; the script
takes --max-train 0 --epochs 3 for that.
"""

# The pretrained checkpoint name. One place, so the report and the
# training script can never disagree about which model was compared.
PRETRAINED_MODEL_NAME = "google/muril-base-cased"
NUM_LABELS = 6
