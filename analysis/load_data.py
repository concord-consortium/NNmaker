"""
Shared data loading for pathway analysis scripts.

Wraps browser-data/generate_s3_data.py functions and caches parsed results
to a pickle file to avoid re-parsing 1 GB of SHAP CSVs on every run.

Usage:
    from load_data import load_all
    reviews, shap_data, fa_fit_name = load_all()
"""

import os
import pickle
import sys

CACHE_FILE = os.path.join(os.path.dirname(__file__), ".data_cache.pkl")
TARGET_FA_FIT = "test"  # internal name; becomes "test-fa-7" in index
TARGET_FA_FIT_KEY = None  # set after FA fitting, e.g. "test-fa-7"

# Add browser-data/ to path so we can import generate_s3_data
_browser_data_dir = os.path.join(os.path.dirname(__file__), "..", "browser-data")
_browser_data_dir = os.path.abspath(_browser_data_dir)


def _load_fresh():
    """Load all data from source files via generate_s3_data functions."""
    # generate_s3_data uses relative paths from browser-data/
    original_dir = os.getcwd()
    os.chdir(_browser_data_dir)
    sys.path.insert(0, _browser_data_dir)

    try:
        import generate_s3_data as gen

        reviews = gen.load_reviews()
        activations, targets = gen.load_activations()
        fa_models = gen.compute_all_pathway_data(
            reviews, activations, targets, gen.FA_FITS
        )
        shap_data = gen.load_shap_data(reviews)

        # Determine the full FA fit key (e.g. "test-fa-7")
        n_pathways = fa_models[TARGET_FA_FIT]["n_pathways"]
        fa_fit_key = f"{TARGET_FA_FIT}-fa-{n_pathways}"

        # Remap pathway_scores keys to match the fa_fit_key format
        for review in reviews:
            if "pathway_scores" in review:
                remapped_scores = {}
                remapped_r2 = {}
                remapped_vf = {}
                for fit_name, info in fa_models.items():
                    key = f"{fit_name}-fa-{info['n_pathways']}"
                    if fit_name in review["pathway_scores"]:
                        remapped_scores[key] = review["pathway_scores"][fit_name]
                        remapped_r2[key] = review["reconstruction_r2"][fit_name]
                        remapped_vf[key] = review["pathway_variance_fractions"][fit_name]
                review["pathway_scores"] = remapped_scores
                review["reconstruction_r2"] = remapped_r2
                review["pathway_variance_fractions"] = remapped_vf

        return reviews, shap_data, fa_fit_key
    finally:
        os.chdir(original_dir)
        sys.path.pop(0)


def load_all(force_reload=False):
    """Load reviews, SHAP data, and FA fit key.

    Returns:
        reviews: list of dicts with keys: id, text, target, target_label,
                 pathway_scores (dict of fa_fit_key -> list of floats), etc.
        shap_data: dict keyed by (review_id, fa_fit_internal_name) -> {
                     base_values: list, unmasked_values: list,
                     words: list of {word: str, scores: list}
                   }
                   Note: fa_fit_internal_name is "test" not "test-fa-7"
        fa_fit_key: str, e.g. "test-fa-7"
    """
    if not force_reload and os.path.exists(CACHE_FILE):
        print(f"Loading cached data from {CACHE_FILE}...")
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    print("Loading fresh data (this will take a minute)...")
    result = _load_fresh()

    print(f"Caching to {CACHE_FILE}...")
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(result, f)

    return result


if __name__ == "__main__":
    reviews, shap_data, fa_fit_key = load_all(force_reload="--reload" in sys.argv)
    print(f"\nFA fit: {fa_fit_key}")
    print(f"Reviews: {len(reviews)}")
    print(f"SHAP entries: {len(shap_data)}")

    # Count reviews with SHAP for our target fit
    target_shap_count = sum(
        1 for (rid, fit) in shap_data if fit == TARGET_FA_FIT
    )
    print(f"Reviews with SHAP for {fa_fit_key}: {target_shap_count}")
