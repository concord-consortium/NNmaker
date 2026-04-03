"""
Generate visualization data for the neural-pathways project.

Loads pre-computed activations, fits Factor Analysis, and exports
a JSON file with everything needed to visualize how pathways
reconstruct neuron activations.

Usage:
    cd browser-data && conda run -n nnmaker python generate_viz_data.py

Output:
    dist/viz_data.json
"""

import json
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
EXPLAINED_VARIANCE_TARGET = 0.9
NUM_REVIEWS = 10
RANDOM_SEED = 42
OUTPUT_FILE = "dist/viz_data.json"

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
# Replicate the train/dev split from dataloader.py:
#   validation_df = train_df.sample(frac=0.1, random_state=42)
#   train_df = train_df.drop(validation_df.index).reset_index(drop=True)
dev_reviews = train_reviews_full.sample(frac=0.1, random_state=42)
train_reviews = train_reviews_full.drop(dev_reviews.index).reset_index(drop=True)
test_reviews = pd.read_csv("../NNmodels/data/yelp_review_test.csv")

print(f"  Train: {train_activations.shape[0]} reviews x {train_activations.shape[1]} neurons")
print(f"  Train CSV (after split): {len(train_reviews)} rows")
print(f"  Test:  {test_activations.shape[0]} reviews x {test_activations.shape[1]} neurons")
print(f"  Test CSV: {len(test_reviews)} rows")

assert len(train_reviews) == train_activations.shape[0], \
    f"Train CSV rows ({len(train_reviews)}) != train activations ({train_activations.shape[0]})"

# --- Fit StandardScaler on training data ---
print("Fitting StandardScaler...")
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_activations)
test_scaled = scaler.transform(test_activations)

# --- Fit Factor Analysis ---
# Iteratively find the number of components needed to explain the target variance
# (same approach as fa_pathways in pathways.py)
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

# Compute pathway scores for test data
test_scores = fa.transform(test_scaled)

# Compute per-pathway explained variance for the final model
final_loadings = fa.components_.T
final_var_per_component = np.sum(final_loadings ** 2, axis=0)
final_prop_var = final_var_per_component / total_var

# Compute pathway scores for training data
train_scores = fa.transform(train_scaled)

# --- Select reviews ---
# Pick a mix: 5 positive, 5 negative from each set
rng = np.random.RandomState(RANDOM_SEED)

# Test reviews
test_pos = [i for i, t in enumerate(test_targets) if t == 1]
test_neg = [i for i, t in enumerate(test_targets) if t == 0]
selected_test = sorted(
    list(rng.choice(test_pos, 5, replace=False)) +
    list(rng.choice(test_neg, 5, replace=False))
)

# Training reviews
train_pos = [i for i, t in enumerate(train_targets) if t == 1]
train_neg = [i for i, t in enumerate(train_targets) if t == 0]
selected_train = sorted(
    list(rng.choice(train_pos, 5, replace=False)) +
    list(rng.choice(train_neg, 5, replace=False))
)

# --- Verify reconstruction quality ---
print("Test reviews:")
for idx in selected_test:
    original = test_scaled[idx]
    reconstructed = test_scores[idx] @ fa.components_ + fa.mean_
    error = np.mean((original - reconstructed) ** 2)
    print(f"  Review {idx}: reconstruction MSE = {error:.6f}")

print("Training reviews:")
for idx in selected_train:
    original = train_scaled[idx]
    reconstructed = train_scores[idx] @ fa.components_ + fa.mean_
    error = np.mean((original - reconstructed) ** 2)
    print(f"  Review {idx}: reconstruction MSE = {error:.6f}")

# --- Build output ---
def compute_r2(original, scores):
    """R²: fraction of this review's activation variance explained by the pathways."""
    reconstructed = scores @ fa.components_ + fa.mean_
    residual_var = np.mean((original - reconstructed) ** 2)
    total_var = np.var(original)
    return float(1 - residual_var / total_var)

reviews = []
for idx in selected_test:
    reviews.append({
        "index": int(idx),
        "source": "test",
        "text": str(test_reviews.iloc[idx]["text"]),
        "target": int(test_targets[idx]),
        "target_label": "positive" if test_targets[idx] == 1 else "negative",
        "activations_raw": test_activations[idx].tolist(),
        "activations_standardized": test_scaled[idx].tolist(),
        "pathway_scores": test_scores[idx].tolist(),
        "reconstruction_r2": compute_r2(test_scaled[idx], test_scores[idx]),
    })
for idx in selected_train:
    reviews.append({
        "index": int(idx),
        "source": "train",
        "text": str(train_reviews.iloc[idx]["text"]),
        "target": int(train_targets[idx]),
        "target_label": "positive" if train_targets[idx] == 1 else "negative",
        "activations_raw": train_activations[idx].tolist(),
        "activations_standardized": train_scaled[idx].tolist(),
        "pathway_scores": train_scores[idx].tolist(),
        "reconstruction_r2": compute_r2(train_scaled[idx], train_scores[idx]),
    })

output = {
    "metadata": {
        "n_neurons": int(train_activations.shape[1]),
        "n_pathways": int(k),
        "explained_variance_total": float(exp_var),
        "explained_variance_per_pathway": final_prop_var.tolist(),
        "neuron_layers": [
            {"name": "distilbert_cls", "start": 0, "size": 768},
            {"name": "classifier_hidden1", "start": 768, "size": 6},
            {"name": "classifier_hidden2", "start": 774, "size": 6},
        ],
        "data_sources": {
            "description": (
                "Pathways were computed via Factor Analysis on the training set "
                "(2,700 reviews). The StandardScaler was also fit on the training set. "
                "This file includes reviews from both the training set and a "
                "separate test set (3,000 reviews). All activations were "
                "standardized using the training-set scaler, then projected "
                "onto the training-derived pathways to produce scores. Training "
                "reviews were part of the data used to define the pathways, so "
                "their reconstruction error is expected to be lower."
            ),
            "pathway_source": {
                "dataset": "yelp_train_NN_activations_simple.json",
                "n_reviews": int(train_activations.shape[0]),
                "role": "Used to fit StandardScaler and Factor Analysis",
            },
            "review_sources": [
                {
                    "source": "train",
                    "activations": "yelp_train_NN_activations_simple.json",
                    "text": "yelp_review_train.csv (after dropping 10% dev split)",
                    "n_reviews_in_dataset": int(train_activations.shape[0]),
                    "n_reviews_selected": NUM_REVIEWS,
                    "role": "Training reviews — used to define the pathways",
                },
                {
                    "source": "test",
                    "activations": "yelp_test_NN_activations_simple.json",
                    "text": "yelp_review_test.csv",
                    "n_reviews_in_dataset": int(test_activations.shape[0]),
                    "n_reviews_selected": NUM_REVIEWS,
                    "role": "Unseen test reviews projected onto training-derived pathways",
                },
            ],
        },
    },
    "pathways": {
        "components": fa.components_.tolist(),       # (n_pathways, n_neurons)
        "mean": fa.mean_.tolist(),                   # (n_neurons,)
        "noise_variance": fa.noise_variance_.tolist(),  # (n_neurons,)
    },
    "scaler": {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    },
    "reviews": reviews,
}

print(f"Writing {OUTPUT_FILE}...")
with open(OUTPUT_FILE, "w") as f:
    json.dump(output, f)

file_size_mb = len(json.dumps(output)) / (1024 * 1024)
print(f"Done. File size: {file_size_mb:.1f} MB")
