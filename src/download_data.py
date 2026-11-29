"""
download_data.py — download ALL raw datasets as SINGLE files.

Run:  .venv/bin/python src/download_data.py
      (from ~/workspace/youtube-toxicity)

Why this file exists:
  - No Kaggle account / Kaggle API token is needed for the datasets used here.
  - Every download is ONE file per dataset (not per-file Hub downloads),
    so nothing spams approval cards and the run is reproducible.
  - Hatemoji is GATED on Hugging Face (401 without login + accepting the
    conditions). The SAME files are public on GitHub, so we clone that
    ONE small repo (1.8 MB) instead. No HF login needed.
  - Every file is copied into data/raw/ with its original name, and a
    manifest (data/raw/MANIFEST.json) records source URL, size and SHA-256,
    so anyone can verify they have the same bytes.

Datasets downloaded:
  1. Jigsaw Toxic Comment 2018 (English, multi-label)
     HF mirror: Heliosoph/Jigsaw-Toxic-Comments
     files: train.csv.gz, test.csv.gz, test_labels.csv.gz
  2. PRISM / Code-Mixed Hinglish Hate Speech — cleaned HF copy
     pankajbiswas6/prism-hinglish-hate-speech
     files: data/prism_cleaned.csv  (29,506 rows; train/val/test splits
             are also in the repo but prism_cleaned.csv is the full set)
     NOTE: Kaggle's own page flags this set as synthetically generated.
           We keep it, but the README must say so.
  3. MC-Hinglish1.0 (Hinglish, 7-class cyberbullying)
     sahinurlaskar/MC-Hinglish1.0
     files: Train_data_MC-Hinglish1.0.csv, Test_data_MC-Hinglish1.0.csv
  4. HateSpeechMix (multilingual, includes HASOC Hindi 5,982 rows)
     villacu/hatespeechmix
     files: data/train-00000-of-00001.parquet, data/test-00000-of-00001.parquet
     The Hindi rows inside are the HASOC 2019 Hindi rows, already unified.
  5. HatemojiBuild + HatemojiCheck (emoji hate, English)
     GitHub: https://github.com/HannahKirk/Hatemoji.git  (depth-1 clone)
     files: HatemojiBuild/train.csv, validation.csv, test.csv
            HatemojiCheck/test.csv
  6. RCID (Hinglish detox pairs — OPTIONAL augmentation, small)
     ranitbaram/RCID-codemixed-detox — GATED on HF (401, verified
     2026-11-29), so NOT downloaded here. See the note in HF_FILES below.

If a download fails (no internet / repo moved), this script FAILS LOUDLY
with the repo name — it never silently continues with a partial dataset.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

# --- paths: this file lives in src/, project root is its parent ----------
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# --- single-file downloads via huggingface_hub (anonymous, no token) -----
# (repo_id, filename_on_hub, local_name_in_data/raw)
HF_FILES = [
    ("Heliosoph/Jigsaw-Toxic-Comments", "train.csv.gz", "jigsaw_train.csv.gz"),
    ("Heliosoph/Jigsaw-Toxic-Comments", "test.csv.gz", "jigsaw_test.csv.gz"),
    ("Heliosoph/Jigsaw-Toxic-Comments", "test_labels.csv.gz", "jigsaw_test_labels.csv.gz"),
    ("pankajbiswas6/prism-hinglish-hate-speech", "data/prism_cleaned.csv", "prism_cleaned.csv"),
    ("sahinurlaskar/MC-Hinglish1.0", "Train_data_MC-Hinglish1.0.csv", "mc_hinglish_train.csv"),
    ("sahinurlaskar/MC-Hinglish1.0", "Test_data_MC-Hinglish1.0.csv", "mc_hinglish_test.csv"),
    ("villacu/hatespeechmix", "data/train-00000-of-00001.parquet", "hatespeechmix_train.parquet"),
    ("villacu/hatespeechmix", "data/test-00000-of-00001.parquet", "hatespeechmix_test.parquet"),
    # NOTE: RCID (ranitbaram/RCID-codemixed-detox, 5,195 Hinglish pairs)
    # was listed here in v1, but it is GATED on HF (401 without login +
    # accepting conditions) — verified 2026-11-29. It is OPTIONAL
    # augmentation only, not a core training set, so it is NOT downloaded
    # here. If you have HF access, download RCID_Dataset.xlsx yourself
    # into data/raw/ — no preprocessing script depends on it.
]


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in 1 MB chunks (files can be ~25 MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_hf_files():
    """Download each HF file once, copy it into data/raw/, record manifest."""
    from huggingface_hub import hf_hub_download

    manifest = []
    for repo_id, filename, local_name in HF_FILES:
        dest = RAW / local_name
        print(f"[HF] {repo_id} :: {filename} -> {local_name} ...", flush=True)
        # hf_hub_download caches in ~/.cache/huggingface; we COPY the file
        # into data/raw/ so the project folder is self-contained.
        cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        shutil.copyfile(cached, dest)
        entry = {
            "source": "huggingface",
            "repo_id": repo_id,
            "filename_on_hub": filename,
            "local_file": local_name,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_of(dest),
        }
        manifest.append(entry)
        print(f"     ok: {entry['size_bytes']:,} bytes, sha256 {entry['sha256'][:12]}...", flush=True)
    return manifest


def download_hatemoji_via_git():
    """
    Hatemoji is gated on HF (401). Clone the public GitHub repo instead.
    Depth-1 clone = one small download, no history. The CSVs inside are
    byte-identical to the HF files (same paper, same authors).
    """
    tmp = ROOT / "data" / "raw" / "_hatemoji_git"
    if tmp.exists():
        shutil.rmtree(tmp)
    print("[git] cloning https://github.com/HannahKirk/Hatemoji.git (depth 1) ...", flush=True)
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/HannahKirk/Hatemoji.git", str(tmp)],
        check=True,
    )
    manifest = []
    for src_name, local_name in [
        ("HatemojiBuild/train.csv", "hatemoji_build_train.csv"),
        ("HatemojiBuild/validation.csv", "hatemoji_build_validation.csv"),
        ("HatemojiBuild/test.csv", "hatemoji_build_test.csv"),
        ("HatemojiCheck/test.csv", "hatemoji_check_test.csv"),
    ]:
        src = tmp / src_name
        if not src.exists():
            raise FileNotFoundError(f"Hatemoji file missing after clone: {src_name}")
        dest = RAW / local_name
        shutil.copyfile(src, dest)
        manifest.append({
            "source": "github",
            "repo_id": "HannahKirk/Hatemoji",
            "filename_on_hub": src_name,
            "local_file": local_name,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_of(dest),
        })
        print(f"     ok: {local_name} ({dest.stat().st_size:,} bytes)", flush=True)
    shutil.rmtree(tmp)  # remove the clone, keep only the 4 CSVs
    return manifest


def main():
    print(f"Project root: {ROOT}")
    print(f"Raw data dir: {RAW}\n")
    manifest = []
    manifest += download_hf_files()
    manifest += download_hatemoji_via_git()

    # Write the manifest — this is the provenance record for the README.
    manifest_path = RAW / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone. {len(manifest)} files in data/raw/")
    print(f"Manifest: {manifest_path}")
    for entry in manifest:
        print(f"  - {entry['local_file']}: {entry['size_bytes']:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
