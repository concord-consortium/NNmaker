"""
Correlate blind ratings with pathway scores.

Run this after the blind rating session has produced
reports/blind_rating_results.json.

Usage:
    cd /Users/scytacki/Development/NNmaker && python analysis/correlate_ratings.py
"""

import json
import os
import numpy as np
from scipy import stats

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")
KEY_FILE = os.path.join(REPORTS_DIR, "blind_rating_key.json")
RESULTS_FILE = os.path.join(REPORTS_DIR, "blind_rating_results.json")
OUTPUT_FILE = os.path.join(REPORTS_DIR, "blind_rating_correlations.html")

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

# Expected correlations based on hypotheses (pathway_index, dimension, expected_sign)
EXPECTED = [
    (0, "D1_sentiment", "negative"),  # P0 negative direction = positive sentiment
    (1, "D2_personal_voice", "positive"),
    (2, "D3_formality", "positive"),
    (3, "D4_narrative", "positive"),
    (4, "D6_sentiment_consistency", "positive"),  # mixed sentiment = high P4
    (5, "D7_atmosphere_focus", "positive"),
    (6, "D8_emotional_intensity", "negative"),  # high P6 = restrained = low intensity
]


def load_data():
    with open(KEY_FILE) as f:
        key = json.load(f)
    with open(RESULTS_FILE) as f:
        results = json.load(f)

    # Build aligned arrays
    key_by_num = {item["review_number"]: item["pathway_scores"] for item in key}
    results_by_num = {item["review_number"]: item["ratings"] for item in results}

    common = sorted(set(key_by_num.keys()) & set(results_by_num.keys()))
    print(f"Reviews with both scores and ratings: {len(common)}")

    n_pathways = len(key[0]["pathway_scores"])
    dimensions = sorted(results[0]["ratings"].keys())

    pathway_scores = np.array([key_by_num[n] for n in common])
    rating_matrix = np.array([[results_by_num[n][d] for d in dimensions] for n in common])

    return pathway_scores, rating_matrix, dimensions, n_pathways


def compute_correlations(pathway_scores, rating_matrix, dimensions, n_pathways):
    """Compute Pearson correlation between each pathway and each dimension."""
    results = {}
    for p in range(n_pathways):
        results[p] = {}
        for j, dim in enumerate(dimensions):
            r, pval = stats.pearsonr(pathway_scores[:, p], rating_matrix[:, j])
            results[p][dim] = {"r": float(r), "p": float(pval)}
    return results


def generate_html(correlations, dimensions, n_pathways):
    html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Blind Rating Correlations</title>
<style>
body { font-family: -apple-system, system-ui, sans-serif; max-width: 1200px;
       margin: 0 auto; padding: 20px; background: #fafafa; }
h1 { border-bottom: 2px solid #333; padding-bottom: 10px; }
h2 { color: #2c5282; margin-top: 30px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; }
th, td { padding: 8px 12px; text-align: center; border: 1px solid #e2e8f0; }
th { background: #f7f7f7; font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; }
.sig { font-weight: bold; }
.meta { color: #888; font-size: 0.9em; }
.expected { border: 2px solid #333; }
</style>
</head>
<body>
<h1>Blind Rating vs Pathway Score Correlations</h1>
<p class="meta">Pearson r with p-values. Bold = p &lt; 0.05. Bordered cells = expected correlations from hypotheses.</p>
"""

    # Build set of expected cells for highlighting
    expected_cells = {(e[0], e[1]) for e in EXPECTED}

    html += "<h2>Correlation Matrix (Pearson r)</h2>"
    html += "<table><tr><th></th>"
    for p in range(n_pathways):
        html += f"<th>P{p}</th>"
    html += "</tr>"

    for dim in dimensions:
        label = DIMENSION_NAMES.get(dim, dim)
        html += f"<tr><td style='text-align:left;'>{label}</td>"
        for p in range(n_pathways):
            r = correlations[p][dim]["r"]
            pval = correlations[p][dim]["p"]
            intensity = min(abs(r) * 2, 1.0) * 0.5
            color = "43,108,176" if r > 0 else "197,48,48"
            sig_class = ' class="sig"' if pval < 0.05 else ""
            expected_class = " expected" if (p, dim) in expected_cells else ""
            html += f'<td class="num{expected_class}"{sig_class} '
            html += f'style="background:rgba({color},{intensity:.2f})" '
            html += f'title="r={r:.3f}, p={pval:.4f}">'
            html += f'{r:.2f}{"*" if pval < 0.05 else ""}</td>'
        html += "</tr>"
    html += "</table>"

    # Expected correlations summary
    html += "<h2>Hypothesis Validation</h2>"
    html += "<table><tr><th>Pathway</th><th>Dimension</th><th>Expected</th><th>r</th><th>p</th><th>Result</th></tr>"
    for p, dim, expected_sign in EXPECTED:
        r = correlations[p][dim]["r"]
        pval = correlations[p][dim]["p"]
        label = DIMENSION_NAMES.get(dim, dim)
        actual_sign = "positive" if r > 0 else "negative"
        if pval >= 0.05:
            result = "Not significant"
        elif actual_sign == expected_sign:
            result = "Confirmed"
        else:
            result = "Opposite!"

        color = "#2b6cb0" if result == "Confirmed" else "#c53030" if result == "Opposite!" else "#888"
        html += f'<tr><td>P{p}</td><td>{label}</td><td>{expected_sign}</td>'
        html += f'<td class="num">{r:.3f}</td><td class="num">{pval:.4f}</td>'
        html += f'<td style="color:{color}; font-weight:bold;">{result}</td></tr>'
    html += "</table>"

    html += "</body></html>"
    return html


def main():
    pathway_scores, rating_matrix, dimensions, n_pathways = load_data()
    correlations = compute_correlations(pathway_scores, rating_matrix, dimensions, n_pathways)

    # Print summary
    print(f"\n{'':20s}", end="")
    for p in range(n_pathways):
        print(f"  P{p:d}   ", end="")
    print()

    for dim in dimensions:
        label = DIMENSION_NAMES.get(dim, dim)
        print(f"{label:20s}", end="")
        for p in range(n_pathways):
            r = correlations[p][dim]["r"]
            pval = correlations[p][dim]["p"]
            sig = "*" if pval < 0.05 else " "
            print(f" {r:+.2f}{sig} ", end="")
        print()

    print("\nExpected correlations:")
    for p, dim, expected_sign in EXPECTED:
        r = correlations[p][dim]["r"]
        pval = correlations[p][dim]["p"]
        label = DIMENSION_NAMES.get(dim, dim)
        actual_sign = "positive" if r > 0 else "negative"
        if pval >= 0.05:
            status = "NOT SIG"
        elif actual_sign == expected_sign:
            status = "CONFIRMED"
        else:
            status = "OPPOSITE"
        print(f"  P{p} vs {label}: r={r:.3f}, p={pval:.4f} — {status}")

    html = generate_html(correlations, dimensions, n_pathways)
    with open(OUTPUT_FILE, "w") as f:
        f.write(html)
    print(f"\nReport written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
