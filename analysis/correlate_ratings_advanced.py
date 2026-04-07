"""
Advanced correlation analysis: non-linear group comparisons and partial correlations.

Run after blind_rating_results.json exists.

Usage:
    cd /Users/scytacki/Development/NNmaker && python analysis/correlate_ratings_advanced.py
"""

import json
import os
import numpy as np
from scipy import stats

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")
KEY_FILE = os.path.join(REPORTS_DIR, "blind_rating_key.json")
RESULTS_FILE = os.path.join(REPORTS_DIR, "blind_rating_results.json")
OUTPUT_FILE = os.path.join(REPORTS_DIR, "blind_rating_advanced.html")

DIMENSION_NAMES = {
    "D1_sentiment": "Sentiment",
    "D2_personal_voice": "Personal Voice",
    "D3_formality": "Formality",
    "D4_narrative": "Narrative",
    "D5_specificity": "Specificity",
    "D6_sentiment_consistency": "Sentiment Consistency",
    "D7_atmosphere_focus": "Atmosphere Focus",
    "D8_emotional_intensity": "Emotional Intensity",
}

HYPOTHESIS_PAIRS = [
    (0, "D1_sentiment", "P0: Sentiment"),
    (1, "D2_personal_voice", "P1: Personal Voice"),
    (2, "D3_formality", "P2: Formality"),
    (3, "D4_narrative", "P3: Narrative"),
    (4, "D6_sentiment_consistency", "P4: Sentiment Consistency"),
    (5, "D7_atmosphere_focus", "P5: Atmosphere Focus"),
    (6, "D8_emotional_intensity", "P6: Emotional Intensity"),
]


def load_data():
    with open(KEY_FILE) as f:
        key = json.load(f)
    with open(RESULTS_FILE) as f:
        results = json.load(f)

    key_by_num = {item["review_number"]: item["pathway_scores"] for item in key}
    results_by_num = {item["review_number"]: item["ratings"] for item in results}
    common = sorted(set(key_by_num.keys()) & set(results_by_num.keys()))

    n_pathways = len(key[0]["pathway_scores"])
    dimensions = sorted(results[0]["ratings"].keys())

    pathway_scores = np.array([key_by_num[n] for n in common])
    rating_matrix = np.array([[results_by_num[n][d] for d in dimensions] for n in common])

    return pathway_scores, rating_matrix, dimensions, n_pathways


def tercile_analysis(pathway_scores, rating_matrix, dimensions, n_pathways):
    """Split reviews into low/mid/high terciles by pathway score,
    compare mean ratings across groups."""
    results = {}
    n = pathway_scores.shape[0]
    tercile_size = n // 3

    for p in range(n_pathways):
        scores = pathway_scores[:, p]
        sorted_idx = np.argsort(scores)
        low_idx = sorted_idx[:tercile_size]
        mid_idx = sorted_idx[tercile_size:2 * tercile_size]
        high_idx = sorted_idx[2 * tercile_size:]

        results[p] = {}
        for j, dim in enumerate(dimensions):
            ratings = rating_matrix[:, j]
            low_mean = ratings[low_idx].mean()
            mid_mean = ratings[mid_idx].mean()
            high_mean = ratings[high_idx].mean()

            # Kruskal-Wallis test (non-parametric ANOVA)
            h_stat, kw_p = stats.kruskal(
                ratings[low_idx], ratings[mid_idx], ratings[high_idx]
            )

            # Effect at extremes: difference between high and low tercile means
            extreme_diff = high_mean - low_mean

            # Is the pattern monotonic or U-shaped?
            if (high_mean > mid_mean > low_mean) or (high_mean < mid_mean < low_mean):
                shape = "monotonic"
            elif mid_mean < min(high_mean, low_mean):
                shape = "U-shaped"
            elif mid_mean > max(high_mean, low_mean):
                shape = "inverted-U"
            else:
                shape = "mixed"

            results[p][dim] = {
                "low_mean": float(low_mean),
                "mid_mean": float(mid_mean),
                "high_mean": float(high_mean),
                "extreme_diff": float(extreme_diff),
                "kw_p": float(kw_p),
                "shape": shape,
            }

    return results


def partial_correlations(pathway_scores, rating_matrix, dimensions, n_pathways):
    """Compute partial correlation between each pathway and each dimension,
    controlling for all other pathways."""
    results = {}

    for p in range(n_pathways):
        results[p] = {}
        target = pathway_scores[:, p]

        # Other pathways as controls
        others = np.delete(pathway_scores, p, axis=1)

        # Residualize target pathway
        # Regress target on others, take residuals
        X = np.column_stack([others, np.ones(len(target))])
        beta = np.linalg.lstsq(X, target, rcond=None)[0]
        target_resid = target - X @ beta

        for j, dim in enumerate(dimensions):
            ratings = rating_matrix[:, j]
            # Residualize ratings on other pathways
            beta_r = np.linalg.lstsq(X, ratings, rcond=None)[0]
            ratings_resid = ratings - X @ beta_r

            r, pval = stats.pearsonr(target_resid, ratings_resid)
            results[p][dim] = {"r": float(r), "p": float(pval)}

    return results


def generate_html(tercile_results, partial_results, dimensions, n_pathways):
    html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Advanced Correlation Analysis</title>
<style>
body { font-family: -apple-system, system-ui, sans-serif; max-width: 1400px;
       margin: 0 auto; padding: 20px; background: #fafafa; }
h1 { border-bottom: 2px solid #333; padding-bottom: 10px; }
h2 { color: #2c5282; margin-top: 30px; }
h3 { color: #555; margin-top: 20px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; }
th, td { padding: 6px 10px; text-align: center; border: 1px solid #e2e8f0; }
th { background: #f7f7f7; font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; }
.sig { font-weight: bold; }
.meta { color: #888; font-size: 0.9em; }
.section { background: white; border-radius: 8px; padding: 20px;
           margin: 20px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
</style>
</head>
<body>
<h1>Advanced Correlation Analysis</h1>
"""

    # --- Tercile Analysis ---
    html += '<div class="section">'
    html += "<h2>1. Tercile Analysis (Non-Linear Check)</h2>"
    html += '<p class="meta">Reviews split into low/mid/high thirds by pathway score. '
    html += "Shows mean rating per group. Kruskal-Wallis p-value tests for any group differences. "
    html += "Bold = p &lt; 0.05.</p>"

    for p_idx, dim_key, label in HYPOTHESIS_PAIRS:
        t = tercile_results[p_idx][dim_key]
        dim_label = DIMENSION_NAMES[dim_key]
        sig = t["kw_p"] < 0.05
        sig_marker = " *" if sig else ""

        html += f"<h3>{label} vs {dim_label}{sig_marker}</h3>"
        html += "<table><tr><th>Group</th><th>Mean Rating</th><th>N</th></tr>"
        html += f'<tr><td>Low P{p_idx}</td><td class="num">{t["low_mean"]:.2f}</td><td>33</td></tr>'
        html += f'<tr><td>Mid P{p_idx}</td><td class="num">{t["mid_mean"]:.2f}</td><td>33-34</td></tr>'
        html += f'<tr><td>High P{p_idx}</td><td class="num">{t["high_mean"]:.2f}</td><td>33</td></tr>'
        html += f'<tr><td colspan="3" class="meta">Diff (high-low): {t["extreme_diff"]:+.2f} | '
        html += f'Shape: {t["shape"]} | KW p={t["kw_p"]:.4f}</td></tr>'
        html += "</table>"

    # Full tercile matrix
    html += "<h3>Full Tercile Difference Matrix (high - low mean)</h3>"
    html += '<p class="meta">Bold = Kruskal-Wallis p &lt; 0.05</p>'
    html += "<table><tr><th></th>"
    for p in range(n_pathways):
        html += f"<th>P{p}</th>"
    html += "</tr>"

    for dim in dimensions:
        label = DIMENSION_NAMES.get(dim, dim)
        html += f"<tr><td style='text-align:left;'>{label}</td>"
        for p in range(n_pathways):
            t = tercile_results[p][dim]
            diff = t["extreme_diff"]
            sig = t["kw_p"] < 0.05
            intensity = min(abs(diff) * 0.5, 0.5)
            color = "43,108,176" if diff > 0 else "197,48,48"
            bold = " font-weight:bold;" if sig else ""
            html += f'<td class="num" style="background:rgba({color},{intensity:.2f});{bold}"'
            html += f' title="low={t["low_mean"]:.2f} mid={t["mid_mean"]:.2f} '
            html += f'high={t["high_mean"]:.2f} p={t["kw_p"]:.4f} shape={t["shape"]}">'
            html += f'{diff:+.2f}{"*" if sig else ""}</td>'
        html += "</tr>"
    html += "</table>"
    html += "</div>"

    # --- Partial Correlations ---
    html += '<div class="section">'
    html += "<h2>2. Partial Correlations (Controlling for Other Pathways)</h2>"
    html += '<p class="meta">Pearson r after regressing out all other pathway scores. '
    html += "Bold = p &lt; 0.05.</p>"

    html += "<table><tr><th></th>"
    for p in range(n_pathways):
        html += f"<th>P{p}</th>"
    html += "</tr>"

    for dim in dimensions:
        label = DIMENSION_NAMES.get(dim, dim)
        html += f"<tr><td style='text-align:left;'>{label}</td>"
        for p in range(n_pathways):
            r = partial_results[p][dim]["r"]
            pval = partial_results[p][dim]["p"]
            intensity = min(abs(r) * 2, 1.0) * 0.5
            color = "43,108,176" if r > 0 else "197,48,48"
            bold = " font-weight:bold;" if pval < 0.05 else ""
            html += f'<td class="num" style="background:rgba({color},{intensity:.2f});{bold}"'
            html += f' title="r={r:.3f}, p={pval:.4f}">'
            html += f'{r:.2f}{"*" if pval < 0.05 else ""}</td>'
        html += "</tr>"
    html += "</table>"

    # Hypothesis check with partial correlations
    html += "<h3>Hypothesis Check (Partial Correlations)</h3>"
    html += "<table><tr><th>Hypothesis</th><th>Partial r</th><th>p</th><th>vs Simple r</th></tr>"
    for p_idx, dim_key, label in HYPOTHESIS_PAIRS:
        pr = partial_results[p_idx][dim_key]
        dim_label = DIMENSION_NAMES[dim_key]
        html += f'<tr><td style="text-align:left;">{label} vs {dim_label}</td>'
        html += f'<td class="num">{pr["r"]:.3f}</td>'
        html += f'<td class="num">{pr["p"]:.4f}</td>'
        sig = "sig" if pr["p"] < 0.05 else "n.s."
        html += f'<td>{sig}</td></tr>'
    html += "</table>"

    html += "</div>"
    html += "</body></html>"
    return html


def main():
    pathway_scores, rating_matrix, dimensions, n_pathways = load_data()

    print("=== Tercile Analysis ===")
    tercile_results = tercile_analysis(pathway_scores, rating_matrix, dimensions, n_pathways)

    for p_idx, dim_key, label in HYPOTHESIS_PAIRS:
        t = tercile_results[p_idx][dim_key]
        dim_label = DIMENSION_NAMES[dim_key]
        sig = "*" if t["kw_p"] < 0.05 else " "
        print(f"  {label:30s} vs {dim_label:22s}: "
              f"low={t['low_mean']:.2f} mid={t['mid_mean']:.2f} high={t['high_mean']:.2f} "
              f"diff={t['extreme_diff']:+.2f} shape={t['shape']:10s} p={t['kw_p']:.4f}{sig}")

    print("\n=== Partial Correlations ===")
    partial_results = partial_correlations(pathway_scores, rating_matrix, dimensions, n_pathways)

    for p_idx, dim_key, label in HYPOTHESIS_PAIRS:
        pr = partial_results[p_idx][dim_key]
        dim_label = DIMENSION_NAMES[dim_key]
        sig = "*" if pr["p"] < 0.05 else " "
        print(f"  {label:30s} vs {dim_label:22s}: r={pr['r']:+.3f} p={pr['p']:.4f}{sig}")

    html = generate_html(tercile_results, partial_results, dimensions, n_pathways)
    with open(OUTPUT_FILE, "w") as f:
        f.write(html)
    print(f"\nReport written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
