"""
Generate S3-ready JSON files for the review database.

Produces an index file with summary data for all reviews, plus bucketed
detail files for activations and SHAP word-level data.

Usage:
    cd browser-data && conda run -n nnmaker python generate_s3_data.py

Output layout:
    s3-dist/
      index.json                    — all reviews with pathway scores per FA fit
      activations/{bucket}.json     — 780-dim activation vectors, ~256 files
      shap/{fa-fit}/{bucket}.json   — per-word SHAP scores, ~440 files

See docs/superpowers/specs/2026-04-03-s3-review-database-design.md for the full spec.
"""

import hashlib
import json
import os
import shutil
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
EXPLAINED_VARIANCE_TARGET = 0.9
OUTPUT_DIR = "s3-dist"

# The model's layers, input to output, for drawing its shape (index.json metadata.layers).
# load_activations reads each split's activations as one flat 780-wide array, so the split is
# written here by hand, in the order NNmodels/code/distilbert_trained_classifier.py concatenates
# them: the CLS embedding, then classifier.linear0, then classifier.linear2. DistilBERT reads a
# sequence of tokens rather than a fixed set of neurons, so there is no input layer.
MODEL_LAYERS = [
    {"name": "CLS embedding", "size": 768, "group": "DistilBERT", "activation_offset": 0},
    {"name": "Hidden 1", "size": 6, "group": "Classifier", "activation_offset": 768},
    {"name": "Hidden 2", "size": 6, "group": "Classifier", "activation_offset": 774},
    {"name": "Output", "size": 2, "group": "Classifier"},
]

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
            # Duplicate text — record this source index
            if source_name in reviews_by_id[rid]["sources"]:
                reviews_by_id[rid]["sources"][source_name].append(idx)
            else:
                reviews_by_id[rid]["sources"][source_name] = [idx]
            duplicate_count += 1
        else:
            entry = {
                "source": source_name,
                "source_index": idx,
                "sources": {source_name: [idx]},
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


def load_activations():
    """Load activation vectors and targets for all review sets.
    Returns (activations, targets) where each is a dict keyed by review set name.
    activations values are numpy arrays of shape (n_reviews, 780).
    targets values are numpy arrays of ints (1=positive, 0=negative), or None
    for sets without labels.
    """
    activations = {}
    targets = {}

    print("Loading activations...")
    for name, path in [
        ("train", "../NNmodels/distilbert_trained_results/yelp_train_NN_activations_simple.json"),
        ("test",  "../NNmodels/distilbert_trained_results/yelp_test_NN_activations_simple.json"),
        ("dev",   "../NNmodels/distilbert_trained_results/yelp_dev_NN_activations_simple.json"),
        ("synthetic-gpt", "../NNmodels/distilbert_trained_results/gpt_gen_NN_activations_simple.json"),
    ]:
        data = json.load(open(path))
        activations[name] = np.array(data["hidden"])
        if "targets" in data:
            targets[name] = np.array(data["targets"])
        print(f"  {name}: {activations[name].shape}")

    return activations, targets


def model_layers(width):
    """MODEL_LAYERS, after checking that its recorded layers cover the activation vector:
    in order, from 0, with no gaps or overlaps, ending at width."""
    next_offset = 0
    for layer in MODEL_LAYERS:
        if "activation_offset" not in layer:
            continue
        assert layer["activation_offset"] == next_offset, \
            f"{layer['name']} starts at {layer['activation_offset']}, not {next_offset}"
        next_offset += layer["size"]
    assert next_offset == width, \
        f"MODEL_LAYERS records {next_offset} activations, but the activations are {width} wide"
    return MODEL_LAYERS


def fit_fa(activations, fa_config):
    """Fit StandardScaler + Factor Analysis on one split's activations.
    Returns (scaler, fa_model, n_pathways, explained_variance_total,
    explained_variance_per_pathway).
    """
    source = fa_config["activation_key"]
    seed = fa_config["random_state"]
    acts = activations[source]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(acts)

    # Incrementally add pathways until 90% variance is explained
    k = 0
    exp_var = 0.0
    while exp_var < EXPLAINED_VARIANCE_TARGET and k < scaled.shape[1]:
        k += 1
        fa_k = FactorAnalysis(n_components=k, random_state=seed).fit(scaled)
        loadings = fa_k.components_.T
        total_var = scaled.var(axis=0).sum()
        var_per = np.sum(loadings ** 2, axis=0)
        prop_var = var_per / total_var
        exp_var = float(np.sum(prop_var))

        if prop_var[-1] == 0:
            k -= 1
            break

    # Final fit
    fa = FactorAnalysis(n_components=k, random_state=seed)
    fa.fit(scaled)

    final_loadings = fa.components_.T
    final_var_per = np.sum(final_loadings ** 2, axis=0)
    final_prop_var = final_var_per / total_var

    return scaler, fa, k, float(np.sum(final_prop_var)), final_prop_var.tolist()


def compute_review_metrics(fa, original_scaled, scores):
    """Compute reconstruction R² and per-pathway variance fractions for one review."""
    reconstructed = scores @ fa.components_ + fa.mean_
    residual_var = np.mean((original_scaled - reconstructed) ** 2)
    total_var = np.var(original_scaled)
    r2 = float(1 - residual_var / total_var)

    n_pathways = scores.shape[0]
    contributions = scores[:, np.newaxis] * fa.components_
    contribution_variances = np.var(contributions, axis=1)
    total_contribution_var = np.sum(contribution_variances)
    if total_contribution_var > 0:
        pathway_variance_fractions = (contribution_variances / total_contribution_var).tolist()
    else:
        pathway_variance_fractions = [0.0] * n_pathways

    return r2, pathway_variance_fractions


def compute_all_pathway_data(reviews, activations, targets, fa_fits_config):
    """For each FA fit, compute pathway scores, R², variance fractions, and
    pathway importance for all reviews.
    Mutates reviews in place, adding pathway_scores, reconstruction_r2,
    and pathway_variance_fractions dicts keyed by FA fit name.
    Returns fa_models dict with fitted model info for the index metadata.
    """
    fa_models = {}

    for fit_name, config in fa_fits_config.items():
        print(f"Fitting FA: {fit_name}...")
        scaler, fa, n_pathways, exp_var_total, exp_var_per = fit_fa(activations, config)
        print(f"  {n_pathways} pathways, explained variance = {exp_var_total:.4f}")

        # Compute pathway importance via logistic regression on train split
        train_scaled = scaler.transform(activations["train"])
        train_scores = fa.transform(train_scaled)
        score_scaler = StandardScaler()
        train_scores_std = score_scaler.fit_transform(train_scores)
        lr = LogisticRegression(max_iter=1000)
        lr.fit(train_scores_std, targets["train"])
        print(f"  LR accuracy on train: {lr.score(train_scores_std, targets['train']):.4f}")

        fa_models[fit_name] = {
            "source_split": config["activation_key"],
            "n_pathways": n_pathways,
            "explained_variance_total": round(exp_var_total, 6),
            "explained_variance_per_pathway": [round(v, 6) for v in exp_var_per],
            "pathway_importance": [round(float(c), 6) for c in lr.coef_[0]],
            "loadings": fa.components_.tolist(),
            "noise_variance": fa.noise_variance_.tolist(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        }

        # Standardize and project all review sets
        for source_name, acts in activations.items():
            scaled = scaler.transform(acts)
            scores = fa.transform(scaled)

            for review in reviews:
                if source_name not in review["sources"]:
                    continue
                # Skip if already scored under this FA fit (duplicate review)
                if "pathway_scores" in review and fit_name in review["pathway_scores"]:
                    continue
                source_idx = review["sources"][source_name][0]

                if "pathway_scores" not in review:
                    review["pathway_scores"] = {}
                    review["reconstruction_r2"] = {}
                    review["pathway_variance_fractions"] = {}

                r2, var_fracs = compute_review_metrics(fa, scaled[source_idx], scores[source_idx])
                review["pathway_scores"][fit_name] = [round(float(s), 6) for s in scores[source_idx]]
                review["reconstruction_r2"][fit_name] = round(r2, 4)
                review["pathway_variance_fractions"][fit_name] = [round(f, 4) for f in var_fracs]

    return fa_models


def join_subword_tokens(group):
    """Join ## subword tokens within a single (sent_id, pathway) group.
    Returns a list of {"word": str, "score": float} dicts.
    """
    words = []
    curr_word = None
    curr_score = 0.0

    for _, row in group.iterrows():
        token = row["tokens"]
        if token.startswith("##"):
            curr_word += token[2:]
            curr_score += row["score"]
        else:
            if curr_word is not None:
                words.append({"word": curr_word, "score": curr_score})
            curr_word = token
            curr_score = row["score"]

    if curr_word is not None:
        words.append({"word": curr_word, "score": curr_score})

    return words


def load_predictions(reviews):
    """Load ML model classification predictions for review sets that have them.
    Returns a dict mapping review_id -> {"classification": int, "classification_probability": float}.
    """
    predictions = {}

    # Only test set has predictions for now
    pred_sources = [
        ("../NNmodels/distilbert_trained_results/yelp_test_attributes_simple.csv", "test"),
    ]

    for csv_path, review_set in pred_sources:
        if not os.path.exists(csv_path):
            print(f"  Predictions file not found: {csv_path}, skipping")
            continue
        print(f"Loading predictions: {csv_path}...")
        pred_df = pd.read_csv(csv_path, usecols=["predict_positive", "predict_probability"])

        source_index_to_review = {}
        for r in reviews:
            if review_set in r["sources"]:
                for idx in r["sources"][review_set]:
                    source_index_to_review[idx] = r

        for idx in range(len(pred_df)):
            if idx not in source_index_to_review:
                continue
            rid = source_index_to_review[idx]["id"]
            row = pred_df.iloc[idx]
            predictions[rid] = {
                "classification": int(row["predict_positive"]),
                "classification_probability": round(float(row["predict_probability"]), 6),
            }

        print(f"  {len(predictions)} predictions loaded")

    return predictions


def load_shap_data(reviews):
    """Load SHAP word-level data from all SHAP CSVs.
    Returns a dict keyed by (review_id, fa_fit_name) -> {base_values, unmasked_values, words}.
    """
    shap_data = {}

    for csv_path, review_set, fa_fit_name in SHAP_SOURCES:
        print(f"Loading SHAP: {csv_path}...")
        shap_df = pd.read_csv(csv_path)
        sent_ids = sorted(shap_df["sent_id"].unique())
        pathways = sorted(shap_df["pathway"].unique())
        n_pathways = len(pathways)
        print(f"  {len(sent_ids)} reviews, {n_pathways} pathways")

        # Build a lookup from source_index -> review.
        # sources[review_set] is a list of indices (to handle within-source duplicates).
        source_index_to_review = {}
        for r in reviews:
            if review_set in r["sources"]:
                for idx in r["sources"][review_set]:
                    source_index_to_review[idx] = r

        for sent_id in sent_ids:
            review = source_index_to_review[sent_id]
            rid = review["id"]

            sent_df = shap_df[shap_df["sent_id"] == sent_id]

            base_values = []
            unmasked_values = []
            for p in pathways:
                p_row = sent_df[sent_df["pathway"] == p].iloc[0]
                base_values.append(round(float(p_row["base_value"]), 6))
                unmasked_values.append(round(float(p_row["unmasked_value"]), 6))

            # Join subword tokens per pathway
            pathway_word_lists = {}
            for p in pathways:
                p_df = sent_df[sent_df["pathway"] == p]
                pathway_word_lists[p] = join_subword_tokens(p_df)

            # Use pathway 0's word list as canonical word order
            canonical_words = [w["word"] for w in pathway_word_lists[pathways[0]]]
            n_words = len(canonical_words)

            words = []
            for i in range(n_words):
                scores = []
                for p in pathways:
                    scores.append(round(float(pathway_word_lists[p][i]["score"]), 6))
                words.append({"word": canonical_words[i], "scores": scores})

            shap_data[(rid, fa_fit_name)] = {
                "base_values": base_values,
                "unmasked_values": unmasked_values,
                "words": words,
            }

            if sent_id % 500 == 0:
                print(f"  Processed {sent_id}...", end="\r")

        print(f"  Done. {len(sent_ids)} reviews parsed.")

    print(f"Total SHAP entries: {len(shap_data)}")
    return shap_data


def write_index(reviews, fa_models, shap_data, predictions, layers, output_dir):
    """Write the index.json file."""
    from collections import Counter
    source_counts = Counter()
    for r in reviews:
        for source_name in r["sources"]:
            source_counts[source_name] += 1

    review_set_descriptions = {
        "train": "Train split of Yelp reviews",
        "dev": "Dev split (validation) of Yelp reviews",
        "test": "Test split of Yelp reviews",
        "synthetic-gpt": "Synthetic reviews generated by GPT-4o",
    }

    # Build FA fit name with pathway count (e.g. "train-fa-6")
    fa_fits_metadata = {}
    for name, info in fa_models.items():
        key = f"{name}-fa-{info['n_pathways']}"
        fa_fits_metadata[key] = info

    review_sets_metadata = {}
    for source, count in sorted(source_counts.items()):
        review_sets_metadata[source] = {
            "count": count,
            "description": review_set_descriptions.get(source, source),
        }

    # Build review entries (without source_index, which is internal)
    index_reviews = []
    for r in reviews:
        entry = {
            "id": r["id"],
            "sources": {k: v for k, v in r["sources"].items()},
            "text": r["text"],
            "target": r["target"],
            "target_label": r["target_label"],
        }
        # Add metadata fields (may not exist for synthetic-gpt)
        for col in ["name", "city", "state", "stars", "review_stars", "categories"]:
            if col in r:
                entry[col] = r[col]

        # Remap pathway data keys to include pathway count
        entry["pathway_scores"] = {}
        entry["reconstruction_r2"] = {}
        entry["pathway_variance_fractions"] = {}
        for fit_name in fa_models:
            key = f"{fit_name}-fa-{fa_models[fit_name]['n_pathways']}"
            entry["pathway_scores"][key] = r["pathway_scores"][fit_name]
            entry["reconstruction_r2"][key] = r["reconstruction_r2"][fit_name]
            entry["pathway_variance_fractions"][key] = r["pathway_variance_fractions"][fit_name]

        # List FA fits that have SHAP data for this review
        has_shap = []
        for fit_name in fa_models:
            key = f"{fit_name}-fa-{fa_models[fit_name]['n_pathways']}"
            if (r["id"], fit_name) in shap_data:
                has_shap.append(key)
        if has_shap:
            entry["has_shap"] = has_shap

        if r["id"] in predictions:
            entry.update(predictions[r["id"]])

        index_reviews.append(entry)

    # Compute per-pathway min/max scores for each FA fit
    for fa_key in fa_fits_metadata:
        n = fa_fits_metadata[fa_key]["n_pathways"]
        mins = [float("inf")] * n
        maxs = [float("-inf")] * n
        for entry in index_reviews:
            scores = entry["pathway_scores"][fa_key]
            for i in range(n):
                if scores[i] < mins[i]:
                    mins[i] = scores[i]
                if scores[i] > maxs[i]:
                    maxs[i] = scores[i]
        fa_fits_metadata[fa_key]["pathway_score_min"] = mins
        fa_fits_metadata[fa_key]["pathway_score_max"] = maxs

    index = {
        "metadata": {
            "fa_fits": fa_fits_metadata,
            "review_sets": review_sets_metadata,
            "layers": layers,
        },
        "reviews": index_reviews,
    }

    path = os.path.join(output_dir, "index.json")
    with open(path, "w") as f:
        json.dump(index, f)

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Wrote {path} ({size_mb:.1f} MB, {len(index_reviews)} reviews)")

    return fa_fits_metadata


def write_activation_buckets(reviews, activations, output_dir):
    """Write bucketed activation detail files."""
    act_dir = os.path.join(output_dir, "activations")
    os.makedirs(act_dir, exist_ok=True)

    # Group reviews by bucket
    buckets = {}
    for r in reviews:
        bucket = bucket_for_id(r["id"])
        if bucket not in buckets:
            buckets[bucket] = []
        source_acts = activations[r["source"]]
        source_idx = r["sources"][r["source"]][0]
        buckets[bucket].append({
            "id": r["id"],
            "activations": [round(float(v), 6) for v in source_acts[source_idx]],
        })

    for bucket, entries in buckets.items():
        path = os.path.join(act_dir, f"{bucket}.json")
        with open(path, "w") as f:
            json.dump({"reviews": entries}, f)

    total_size = sum(
        os.path.getsize(os.path.join(act_dir, f))
        for f in os.listdir(act_dir)
    )
    print(f"Wrote {len(buckets)} activation bucket files "
          f"({total_size / (1024 * 1024):.1f} MB total)")


def write_shap_buckets(reviews, shap_data, fa_models, output_dir):
    """Write bucketed SHAP detail files, one per FA fit."""
    # Group SHAP entries by (fa_fit_key, bucket)
    buckets = {}
    for (rid, fa_fit_name), word_data in shap_data.items():
        n_pathways = fa_models[fa_fit_name]["n_pathways"]
        fa_key = f"{fa_fit_name}-fa-{n_pathways}"
        bucket = bucket_for_id(rid)
        key = (fa_key, bucket)
        if key not in buckets:
            buckets[key] = []
        buckets[key].append({
            "id": rid,
            **word_data,
        })

    # Write files
    file_count = 0
    total_size = 0
    fa_keys = set(k[0] for k in buckets.keys())
    for fa_key in sorted(fa_keys):
        shap_dir = os.path.join(output_dir, "shap", fa_key)
        os.makedirs(shap_dir, exist_ok=True)

        fa_buckets = {k[1]: v for k, v in buckets.items() if k[0] == fa_key}
        for bucket, entries in fa_buckets.items():
            path = os.path.join(shap_dir, f"{bucket}.json")
            with open(path, "w") as f:
                json.dump({"reviews": entries}, f)
            total_size += os.path.getsize(path)
            file_count += 1

        print(f"  {fa_key}: {len(fa_buckets)} bucket files")

    print(f"Wrote {file_count} SHAP bucket files "
          f"({total_size / (1024 * 1024):.1f} MB total)")


if __name__ == "__main__":
    reviews = load_reviews()
    activations, targets = load_activations()

    # Verify activation counts match review counts
    expected = {"train": 2700, "dev": 300, "test": 3000, "synthetic-gpt": 432}
    for source, count in expected.items():
        assert activations[source].shape[0] == count, \
            f"{source} activations ({activations[source].shape[0]}) != expected ({count})"

    widths = {source: acts.shape[1] for source, acts in activations.items()}
    assert len(set(widths.values())) == 1, f"The splits' activations differ in width: {widths}"
    layers = model_layers(next(iter(widths.values())))

    fa_models = compute_all_pathway_data(reviews, activations, targets, FA_FITS)
    predictions = load_predictions(reviews)
    shap_data = load_shap_data(reviews)

    # Clean and recreate output directory
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    print("\nWriting output files...")
    fa_fits_metadata = write_index(reviews, fa_models, shap_data, predictions, layers, OUTPUT_DIR)
    write_activation_buckets(reviews, activations, OUTPUT_DIR)
    print("Writing SHAP buckets...")
    write_shap_buckets(reviews, shap_data, fa_models, OUTPUT_DIR)

    # Summary
    total_files = 1  # index
    for root, dirs, files in os.walk(OUTPUT_DIR):
        total_files += len([f for f in files if f != "index.json"])
    total_size = sum(
        os.path.getsize(os.path.join(root, f))
        for root, _, files in os.walk(OUTPUT_DIR)
        for f in files
    )
    print(f"\nDone. {total_files} files, {total_size / (1024 * 1024):.1f} MB total")
