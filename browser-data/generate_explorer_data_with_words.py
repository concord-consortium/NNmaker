"""
Generate explorer data with word-level pathway effects.

Extends the explorer_data format by adding per-word SHAP scores for each
pathway. Limited to the 1,842 test reviews that have pre-computed SHAP data.
Uses 7-pathway Factor Analysis to match the SHAP data.

Usage:
    cd browser-data && conda run -n nnmaker python generate_explorer_data_with_words.py [--decimals N]

Output:
    dist/explorer_data_with_words.json
"""

import argparse
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser()
parser.add_argument("--decimals", type=int, default=None,
                    help="Round all numeric outputs to this many decimal places")
cli_args = parser.parse_args()

# --- Configuration ---
N_PATHWAYS = 7  # matches the pre-computed SHAP data
RANDOM_SEED = 0  # sklearn default; matches the FA fit used in the SHAP data
OUTPUT_FILE = "dist/explorer_data_with_words.json"


def rnd(value, fallback_decimals=6):
    """Round a float to the configured precision."""
    decimals = cli_args.decimals if cli_args.decimals is not None else fallback_decimals
    return round(float(value), decimals)


def rnd_list(values, fallback_decimals=6):
    """Round a list of floats to the configured precision."""
    return [rnd(v, fallback_decimals) for v in values]
SHAP_CSV = "../NNmodels/distilbert_trained_correlations/yelp_test_shap_pathway_associations_test_fa_simple.csv"

# --- Load SHAP data ---
print("Loading SHAP data...")
shap_df = pd.read_csv(SHAP_CSV)
shap_sent_ids = sorted(shap_df["sent_id"].unique())
print(f"  {len(shap_sent_ids)} reviews with SHAP data, {N_PATHWAYS} pathways")

# --- Join subword tokens into words ---
# Subword tokens (e.g. "##tro") get merged with the preceding token,
# and their SHAP scores are summed.
print("Joining subword tokens into words...")


def join_subword_tokens(group):
    """Join ## subword tokens within a single (sent_id, pathway) group."""
    words = []
    curr_word = None
    curr_score = 0.0

    for _, row in group.iterrows():
        token = row["tokens"]
        if token.startswith("##"):
            # Continuation of previous word
            curr_word += token[2:]
            curr_score += row["score"]
        else:
            # New word — flush previous
            if curr_word is not None:
                words.append({"word": curr_word, "score": curr_score})
            curr_word = token
            curr_score = row["score"]

    # Flush last word
    if curr_word is not None:
        words.append({"word": curr_word, "score": curr_score})

    return words


# Build per-review word data: for each review, get word list and
# per-pathway scores, base_values, unmasked_values
print("Building per-review word data...")
review_word_data = {}

for sent_id in shap_sent_ids:
    sent_df = shap_df[shap_df["sent_id"] == sent_id]
    pathways = sorted(sent_df["pathway"].unique())

    # Get base_value and unmasked_value per pathway
    base_values = []
    unmasked_values = []
    for p in pathways:
        p_row = sent_df[sent_df["pathway"] == p].iloc[0]
        base_values.append(float(p_row["base_value"]))
        unmasked_values.append(float(p_row["unmasked_value"]))

    # Join tokens for each pathway and collect scores
    pathway_word_lists = {}
    for p in pathways:
        p_df = sent_df[sent_df["pathway"] == p]
        pathway_word_lists[p] = join_subword_tokens(p_df)

    # Use pathway 0's word list as the canonical word order
    # (all pathways should have the same words after joining)
    canonical_words = [w["word"] for w in pathway_word_lists[pathways[0]]]
    n_words = len(canonical_words)

    # Build scores matrix: n_words × n_pathways
    words = []
    for i in range(n_words):
        scores = []
        for p in pathways:
            scores.append(rnd(pathway_word_lists[p][i]["score"]))
        words.append({
            "word": canonical_words[i],
            "scores": scores,
        })

    review_word_data[sent_id] = {
        "base_values": rnd_list(base_values),
        "unmasked_values": rnd_list(unmasked_values),
        "words": words,
    }

    if sent_id % 500 == 0:
        print(f"  Processed {sent_id}...", end="\r")

print(f"  Done. {len(review_word_data)} reviews processed.")

# --- Load activations and fit FA ---
print("Loading test activations...")
test_data = json.load(
    open("../NNmodels/distilbert_trained_results/yelp_test_NN_activations_simple.json")
)
test_activations = np.array(test_data["hidden"])
test_targets = test_data["targets"]

print(f"Fitting StandardScaler + Factor Analysis ({N_PATHWAYS} components)...")
scaler = StandardScaler()
test_scaled = scaler.fit_transform(test_activations)

fa = FactorAnalysis(n_components=N_PATHWAYS, random_state=RANDOM_SEED)
fa.fit(test_scaled)
test_scores = fa.transform(test_scaled)

# Per-pathway explained variance
loadings = fa.components_.T
total_var = test_scaled.var(axis=0).sum()
var_per_component = np.sum(loadings ** 2, axis=0)
prop_var = var_per_component / total_var
exp_var = float(np.sum(prop_var))
print(f"  Explained variance: {exp_var:.4f}")


# --- Compute per-review reconstruction metrics ---
def compute_review_metrics(original, scores):
    reconstructed = scores @ fa.components_ + fa.mean_
    residual_var = np.mean((original - reconstructed) ** 2)
    total_var_review = np.var(original)
    r2 = float(1 - residual_var / total_var_review)

    contributions = scores[:, np.newaxis] * fa.components_
    contribution_variances = np.var(contributions, axis=1)
    total_contribution_var = np.sum(contribution_variances)
    if total_contribution_var > 0:
        pathway_variance_fractions = (
            contribution_variances / total_contribution_var
        ).tolist()
    else:
        pathway_variance_fractions = [0.0] * N_PATHWAYS

    return r2, pathway_variance_fractions


# --- Load review metadata ---
print("Loading review metadata...")
test_reviews = pd.read_csv("../NNmodels/data/yelp_review_test.csv")

META_COLUMNS = ["name", "city", "state", "stars", "review_stars", "categories", "rating"]


def extract_meta(df, idx):
    row = df.iloc[idx]
    meta = {}
    for col in META_COLUMNS:
        if col in df.columns:
            val = row[col]
            if pd.isna(val):
                meta[col] = None
            elif hasattr(val, "item"):
                meta[col] = val.item()
            else:
                meta[col] = val
    return meta


# --- Build output ---
print("Building output...")
reviews = []

for sent_id in shap_sent_ids:
    r2, pathway_fractions = compute_review_metrics(
        test_scaled[sent_id], test_scores[sent_id]
    )
    word_data = review_word_data[sent_id]

    reviews.append(
        {
            "index": int(sent_id),
            "source": "test",
            "text": str(test_reviews.iloc[sent_id]["text"]),
            "target": int(test_targets[sent_id]),
            "target_label": "positive" if test_targets[sent_id] == 1 else "negative",
            "pathway_scores": rnd_list(test_scores[sent_id]),
            "reconstruction_r2": rnd(r2, 4),
            "pathway_variance_fractions": rnd_list(pathway_fractions, 4),
            "base_values": word_data["base_values"],
            "unmasked_values": word_data["unmasked_values"],
            "words": word_data["words"],
            **extract_meta(test_reviews, sent_id),
        }
    )

print(f"  Total reviews: {len(reviews)}")

output = {
    "metadata": {
        "n_neurons": int(test_activations.shape[1]),
        "n_pathways": N_PATHWAYS,
        "explained_variance_total": exp_var,
        "explained_variance_per_pathway": prop_var.tolist(),
        "n_reviews": len(reviews),
        "word_effect_metric": {
            "description": (
                "Per-word SHAP scores for each pathway. The 'score' is the raw "
                "SHAP value representing that word's contribution to the pathway "
                "score. To compute 'impact' (normalized effect): "
                "impact = score / (unmasked_value - base_value) for the "
                "corresponding pathway."
            ),
            "score": "Raw SHAP value (signed) for the word's effect on the pathway",
            "base_value": "Pathway score when all tokens are masked (SHAP baseline)",
            "unmasked_value": "Pathway score with all tokens present",
        },
        "data_sources": {
            "description": (
                "Pathways were computed via Factor Analysis (7 components) on the "
                "test set. Word-level effects are from pre-computed SHAP masking "
                "analysis. Only test reviews with SHAP data are included. "
                "Note: pathway_scores (from the FA re-fit here) and unmasked_values "
                "(from the original SHAP run's FA) differ slightly because the FA "
                "models were fit independently. The difference is under 0.6% of the "
                "score range for pathways 0-4, ~1% for pathway 5, and ~3% for "
                "pathway 6. The word-level scores are consistent with "
                "unmasked_values/base_values, not pathway_scores."
            ),
            "shap_source": SHAP_CSV,
        },
    },
    "reviews": reviews,
}

print(f"Writing {OUTPUT_FILE}...")
with open(OUTPUT_FILE, "w") as f:
    json.dump(output, f)

file_size_mb = len(json.dumps(output)) / (1024 * 1024)
print(f"Done. File size: {file_size_mb:.1f} MB, {len(reviews)} reviews")
