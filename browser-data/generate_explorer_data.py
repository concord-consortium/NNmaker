"""
Generate explorer data for the neural-pathways project.

Produces a lightweight JSON with all reviews (train + test) including
pathway scores, reconstruction quality, and per-pathway variance
contributions — but no neuron-level activation vectors.

Usage:
    cd browser-data && conda run -n nnmaker python generate_explorer_data.py

Output:
    dist/explorer_data.json
"""

import json
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
EXPLAINED_VARIANCE_TARGET = 0.9
RANDOM_SEED = 42
OUTPUT_FILE = "dist/explorer_data.json"

# --- Load data ---
print("Loading training activations...")
train_data = json.load(open("../NNmodels/distilbert_trained_results/yelp_train_NN_activations_simple.json"))
train_activations = np.array(train_data["hidden"])
train_targets = train_data["targets"]

print("Loading test activations...")
test_data = json.load(open("../NNmodels/distilbert_trained_results/yelp_test_NN_activations_simple.json"))
test_activations = np.array(test_data["hidden"])
test_targets = test_data["targets"]

print("Loading review text...")
train_reviews_full = pd.read_csv("../NNmodels/data/yelp_review_train.csv")
# Replicate the train/dev split from dataloader.py
dev_reviews = train_reviews_full.sample(frac=0.1, random_state=42)
train_reviews = train_reviews_full.drop(dev_reviews.index).reset_index(drop=True)
test_reviews = pd.read_csv("../NNmodels/data/yelp_review_test.csv")

assert len(train_reviews) == train_activations.shape[0], \
    f"Train CSV rows ({len(train_reviews)}) != train activations ({train_activations.shape[0]})"

print(f"  Train: {train_activations.shape[0]} reviews")
print(f"  Test:  {test_activations.shape[0]} reviews")

# --- Fit StandardScaler on training data ---
print("Fitting StandardScaler...")
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_activations)
test_scaled = scaler.transform(test_activations)

# --- Fit Factor Analysis ---
print(f"Fitting Factor Analysis (target explained variance: {EXPLAINED_VARIANCE_TARGET})...")
exp_var = 0.0
k = 0
while exp_var < EXPLAINED_VARIANCE_TARGET and k < train_scaled.shape[1]:
    k += 1
    fa_k = FactorAnalysis(n_components=k, random_state=RANDOM_SEED).fit(train_scaled)
    loadings = fa_k.components_.T
    total_var = train_scaled.var(axis=0).sum()
    var_per_component = np.sum(loadings ** 2, axis=0)
    prop_var = var_per_component / total_var
    exp_var = np.sum(prop_var)

    if prop_var[-1] == 0:
        k -= 1
        break

    print(f"  k={k}: explained variance = {exp_var:.4f}")

print(f"Final: {k} pathways, {exp_var:.4f} explained variance")

fa = FactorAnalysis(n_components=k, random_state=RANDOM_SEED)
fa.fit(train_scaled)

train_scores = fa.transform(train_scaled)
test_scores = fa.transform(test_scaled)

# Per-pathway explained variance
final_loadings = fa.components_.T
final_var_per_component = np.sum(final_loadings ** 2, axis=0)
final_prop_var = final_var_per_component / total_var

# --- Compute per-review metrics ---
def compute_review_metrics(original, scores):
    """Compute reconstruction R² and per-pathway variance fraction."""
    reconstructed = scores @ fa.components_ + fa.mean_
    residual_var = np.mean((original - reconstructed) ** 2)
    total_var = np.var(original)
    r2 = float(1 - residual_var / total_var)

    # Per-pathway: variance of each pathway's contribution relative to
    # total variance of the full reconstruction
    contributions = scores[:, np.newaxis] * fa.components_  # (n_pathways, n_neurons)
    contribution_variances = np.var(contributions, axis=1)   # variance across neurons per pathway
    total_contribution_var = np.sum(contribution_variances)
    if total_contribution_var > 0:
        pathway_variance_fractions = (contribution_variances / total_contribution_var).tolist()
    else:
        pathway_variance_fractions = [0.0] * k

    return r2, pathway_variance_fractions

# Metadata columns to include from the CSV
META_COLUMNS = ["name", "city", "state", "stars", "review_stars", "categories", "rating"]

def extract_meta(df, idx):
    row = df.iloc[idx]
    meta = {}
    for col in META_COLUMNS:
        if col in df.columns:
            val = row[col]
            # Convert numpy types to native Python types for JSON
            if pd.isna(val):
                meta[col] = None
            elif hasattr(val, 'item'):
                meta[col] = val.item()
            else:
                meta[col] = val
    return meta

print("Processing reviews...")
reviews = []

for idx in range(len(test_targets)):
    r2, pathway_fractions = compute_review_metrics(test_scaled[idx], test_scores[idx])
    reviews.append({
        "index": int(idx),
        "source": "test",
        "text": str(test_reviews.iloc[idx]["text"]),
        "target": int(test_targets[idx]),
        "target_label": "positive" if test_targets[idx] == 1 else "negative",
        "pathway_scores": [round(float(s), 6) for s in test_scores[idx]],
        "reconstruction_r2": round(r2, 4),
        "pathway_variance_fractions": [round(f, 4) for f in pathway_fractions],
        **extract_meta(test_reviews, idx),
    })

for idx in range(len(train_targets)):
    r2, pathway_fractions = compute_review_metrics(train_scaled[idx], train_scores[idx])
    reviews.append({
        "index": int(idx),
        "source": "train",
        "text": str(train_reviews.iloc[idx]["text"]),
        "target": int(train_targets[idx]),
        "target_label": "positive" if train_targets[idx] == 1 else "negative",
        "pathway_scores": [round(float(s), 6) for s in train_scores[idx]],
        "reconstruction_r2": round(r2, 4),
        "pathway_variance_fractions": [round(f, 4) for f in pathway_fractions],
        **extract_meta(train_reviews, idx),
    })

print(f"  Total reviews: {len(reviews)}")

# --- Find exemplars per pathway ---
print("Finding exemplars per pathway...")
exemplars = {}
for p in range(k):
    # Find reviews where this pathway has the highest variance fraction
    ranked = sorted(reviews, key=lambda r: r["pathway_variance_fractions"][p], reverse=True)
    top = ranked[:5]
    exemplars[f"pathway_{p}"] = [
        {
            "index": r["index"],
            "source": r["source"],
            "text": r["text"][:200],
            "target_label": r["target_label"],
            "variance_fraction": r["pathway_variance_fractions"][p],
            "pathway_score": r["pathway_scores"][p],
        }
        for r in top
    ]
    print(f"  Pathway {p}: top variance fraction = {top[0]['pathway_variance_fractions'][p]:.4f}")

# --- Build output ---
output = {
    "metadata": {
        "n_neurons": int(train_activations.shape[1]),
        "n_pathways": int(k),
        "explained_variance_total": float(exp_var),
        "explained_variance_per_pathway": final_prop_var.tolist(),
        "n_reviews": len(reviews),
        "data_sources": {
            "description": (
                "Pathways were computed via Factor Analysis on the training set "
                "(2,700 reviews). This file includes all training and test reviews "
                "with their pathway scores and per-pathway variance contributions. "
                "No neuron-level activations are included."
            ),
            "pathway_source": {
                "dataset": "yelp_train_NN_activations_simple.json",
                "n_reviews": int(train_activations.shape[0]),
            },
            "review_sources": [
                {
                    "source": "train",
                    "n_reviews": int(train_activations.shape[0]),
                },
                {
                    "source": "test",
                    "n_reviews": int(test_activations.shape[0]),
                },
            ],
        },
    },
    "exemplars": exemplars,
    "reviews": reviews,
}

print(f"Writing {OUTPUT_FILE}...")
with open(OUTPUT_FILE, "w") as f:
    json.dump(output, f)

file_size_mb = len(json.dumps(output)) / (1024 * 1024)
print(f"Done. File size: {file_size_mb:.1f} MB")
