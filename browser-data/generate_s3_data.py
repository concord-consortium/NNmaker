"""
Generate S3-ready JSON files for the review database.

Produces an index file with summary data for all reviews, plus bucketed
detail files for activations and SHAP word-level data.

Usage:
    cd browser-data && conda run -n nnmaker python generate_s3_data.py

Output:
    s3-dist/index.json
    s3-dist/activations/{bucket}.json
    s3-dist/shap/{fa-fit-name}/{bucket}.json
"""

import hashlib
import json
import os
import shutil
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
EXPLAINED_VARIANCE_TARGET = 0.9
OUTPUT_DIR = "s3-dist"

# FA fit definitions: name -> (activation file, random seed)
# Train uses seed=42 (matching generate_explorer_data.py)
# Test and dev use seed=0 (sklearn default, matching generate_explorer_data_with_words.py)
FA_FITS = {
    "train": {"activation_key": "train", "random_state": 42},
    "test":  {"activation_key": "test",  "random_state": 0},
    "dev":   {"activation_key": "dev",   "random_state": 0},
}

# SHAP CSV files: (csv_path, review_set_key, fa_fit_name)
# The fa_fit_name in the tuple indicates which FA fit the SHAP data was computed under.
# "test_fa" means FA was fit on test-split activations; "dev_fa" means dev-split.
SHAP_SOURCES = [
    ("../NNmodels/distilbert_trained_correlations/yelp_test_shap_pathway_associations_test_fa_simple.csv",
     "test", "test"),
    ("../NNmodels/distilbert_trained_correlations/yelp_test_shap_pathway_associations_dev_fa_simple.csv",
     "test", "dev"),
    ("../NNmodels/distilbert_trained_correlations/gpt_gen_reviews_pathway_associations_test_fa_simple.csv",
     "synthetic-gpt", "test"),
    ("../NNmodels/distilbert_trained_correlations/gpt_gen_reviews_pathway_associations_dev_fa_simple.csv",
     "synthetic-gpt", "dev"),
]


def review_id(text):
    """Compute the 12-char hex SHA-256 hash ID for a review."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def bucket_for_id(rid):
    """Return the 2-char hex bucket name for a review ID."""
    return rid[:2]


def load_reviews():
    """Load all review sets. Returns a list of dicts with keys:
    sources, text, target, target_label, and metadata fields.

    The `sources` field is a dict mapping source name to source index,
    e.g. {"train": 5, "test": 12} for a review appearing in both splits.
    """
    reviews_by_id = {}
    duplicate_count = 0

    def add_review(source_name, idx, text, target, target_label, meta=None):
        nonlocal duplicate_count
        rid = review_id(text)
        if rid in reviews_by_id:
            # Hash collision guard: verify the text actually matches
            if reviews_by_id[rid]["text"] != text:
                raise ValueError(
                    f"Hash collision for id {rid}! "
                    f"Existing text: {reviews_by_id[rid]['text'][:80]!r}... "
                    f"New text: {text[:80]!r}..."
                )
            # Duplicate text — just record this source
            reviews_by_id[rid]["sources"][source_name] = idx
            duplicate_count += 1
        else:
            entry = {
                "source": source_name,
                "source_index": idx,
                "sources": {source_name: idx},
                "text": text,
                "id": rid,
                "target": target,
                "target_label": target_label,
            }
            if meta is not None:
                entry.update(meta)
            reviews_by_id[rid] = entry

    # --- Yelp train/dev ---
    print("Loading Yelp train/dev reviews...")
    train_full = pd.read_csv("../NNmodels/data/yelp_review_train.csv")
    dev_df = train_full.sample(frac=0.1, random_state=42)
    train_df = train_full.drop(dev_df.index).reset_index(drop=True)
    dev_df = dev_df.reset_index(drop=True)

    meta_columns = ["name", "city", "state", "stars", "review_stars", "categories"]

    def extract_meta(df, idx):
        row = df.iloc[idx]
        meta = {}
        for col in meta_columns:
            if col in df.columns:
                val = row[col]
                if pd.isna(val):
                    meta[col] = None
                elif hasattr(val, "item"):
                    meta[col] = val.item()
                else:
                    meta[col] = val
        return meta

    for idx in range(len(train_df)):
        row = train_df.iloc[idx]
        text = str(row["text"])
        target = 1 if row["rating"] == "positive" else 0
        add_review("train", idx, text, target, row["rating"],
                   extract_meta(train_df, idx))

    for idx in range(len(dev_df)):
        row = dev_df.iloc[idx]
        text = str(row["text"])
        target = 1 if row["rating"] == "positive" else 0
        add_review("dev", idx, text, target, row["rating"],
                   extract_meta(dev_df, idx))

    # --- Yelp test ---
    print("Loading Yelp test reviews...")
    test_df = pd.read_csv("../NNmodels/data/yelp_review_test.csv")
    for idx in range(len(test_df)):
        row = test_df.iloc[idx]
        text = str(row["text"])
        target = 1 if row["rating"] == "positive" else 0
        add_review("test", idx, text, target, row["rating"],
                   extract_meta(test_df, idx))

    # --- Synthetic GPT ---
    print("Loading synthetic GPT reviews...")
    gpt_df = pd.read_csv("../NNmodels/data/synthetic_gpt_reviews.csv")
    for idx in range(len(gpt_df)):
        row = gpt_df.iloc[idx]
        text = str(row["review"])
        add_review("synthetic-gpt", idx, text, None, None)

    reviews = list(reviews_by_id.values())
    print(f"  Total reviews loaded (with duplicates): {len(reviews) + duplicate_count}")
    print(f"  Duplicates merged: {duplicate_count}")
    print(f"  Unique reviews: {len(reviews)}")

    return reviews


if __name__ == "__main__":
    reviews = load_reviews()
    print(f"Loaded {len(reviews)} unique reviews")
    for source in ["train", "dev", "test", "synthetic-gpt"]:
        count = sum(1 for r in reviews if source in r["sources"])
        print(f"  {source}: {count}")
