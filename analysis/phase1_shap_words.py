"""
Phase 1: SHAP Word Analysis

For each pathway in test-fa-7, aggregate word-level SHAP values across all
reviews to find the most influential words. Produces an HTML report.

Usage:
    cd /Users/scytacki/Development/NNmaker && python analysis/phase1_shap_words.py
"""

import os
from collections import defaultdict
from load_data import load_all, TARGET_FA_FIT

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "reports", "phase1_shap_words.html")


def aggregate_shap_words(shap_data):
    """Aggregate SHAP scores per word per pathway.

    Returns:
        word_stats: dict of pathway_index -> dict of word -> {
            total_shap: float,
            count: int,
            positive_count: int,
            negative_count: int,
        }
        n_pathways: int
    """
    # Determine n_pathways from first entry
    first_entry = next(
        v for (rid, fit), v in shap_data.items() if fit == TARGET_FA_FIT
    )
    n_pathways = len(first_entry["base_values"])

    # pathway_index -> word -> stats
    word_stats = {p: defaultdict(lambda: {
        "total_shap": 0.0, "count": 0, "positive_count": 0, "negative_count": 0
    }) for p in range(n_pathways)}

    for (rid, fit), entry in shap_data.items():
        if fit != TARGET_FA_FIT:
            continue
        for word_data in entry["words"]:
            word = word_data["word"].lower()
            # Skip special tokens
            if word in ("[CLS]", "[SEP]", "[cls]", "[sep]"):
                continue
            for p in range(n_pathways):
                score = word_data["scores"][p]
                stats = word_stats[p][word]
                stats["total_shap"] += score
                stats["count"] += 1
                if score > 0:
                    stats["positive_count"] += 1
                else:
                    stats["negative_count"] += 1

    return word_stats, n_pathways


def top_words(word_stats_for_pathway, direction, n=30):
    """Get top N words for a pathway in a given direction.

    Args:
        direction: "positive" or "negative"

    Returns:
        list of (word, total_shap, count, avg_shap, consistency) tuples,
        sorted by |total_shap| descending.
    """
    results = []
    for word, stats in word_stats_for_pathway.items():
        total = stats["total_shap"]
        count = stats["count"]
        if count < 3:  # skip very rare words
            continue
        avg = total / count

        if direction == "positive" and total <= 0:
            continue
        if direction == "negative" and total >= 0:
            continue

        # Consistency: fraction of occurrences in the dominant direction
        if direction == "positive":
            consistency = stats["positive_count"] / count
        else:
            consistency = stats["negative_count"] / count

        results.append((word, total, count, avg, consistency))

    results.sort(key=lambda x: abs(x[1]), reverse=True)
    return results[:n]


def generate_html(word_stats, n_pathways, n_reviews_with_shap):
    """Generate HTML report."""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Phase 1: SHAP Word Analysis — test-fa-{n_pathways}</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1200px;
       margin: 0 auto; padding: 20px; background: #fafafa; }}
h1 {{ border-bottom: 2px solid #333; padding-bottom: 10px; }}
h2 {{ color: #2c5282; margin-top: 40px; }}
h3 {{ color: #555; }}
.pathway-section {{ background: white; border-radius: 8px; padding: 20px;
                    margin: 20px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ padding: 6px 12px; text-align: left; border-bottom: 1px solid #eee; }}
th {{ background: #f7f7f7; font-weight: 600; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.positive {{ color: #2b6cb0; }}
.negative {{ color: #c53030; }}
.meta {{ color: #888; font-size: 0.9em; }}
</style>
</head>
<body>
<h1>Phase 1: SHAP Word Analysis</h1>
<p class="meta">FA fit: test-fa-{n_pathways} | Reviews with SHAP: {n_reviews_with_shap}
| Top 30 words per pathway per direction | Words appearing in &lt;3 reviews excluded</p>
"""

    for p in range(n_pathways):
        html += f'<div class="pathway-section">'
        html += f"<h2>Pathway {p}</h2>"

        for direction, css_class, label in [
            ("positive", "positive", "Words pushing pathway POSITIVE"),
            ("negative", "negative", "Words pushing pathway NEGATIVE"),
        ]:
            words = top_words(word_stats[p], direction, n=30)
            html += f'<h3 class="{css_class}">{label}</h3>'
            html += """<table>
<tr><th>Word</th><th>Total SHAP</th><th>Reviews</th>
<th>Avg SHAP</th><th>Consistency</th></tr>
"""
            for word, total, count, avg, consistency in words:
                html += f"""<tr>
<td>{word}</td>
<td class="num">{total:.3f}</td>
<td class="num">{count}</td>
<td class="num">{avg:.4f}</td>
<td class="num">{consistency:.0%}</td>
</tr>
"""
            html += "</table>"

        html += "</div>"

    html += "</body></html>"
    return html


def main():
    reviews, shap_data, fa_fit_key = load_all()

    n_reviews_with_shap = sum(
        1 for (rid, fit) in shap_data if fit == TARGET_FA_FIT
    )
    print(f"Reviews with SHAP for {fa_fit_key}: {n_reviews_with_shap}")

    print("Aggregating SHAP words...")
    word_stats, n_pathways = aggregate_shap_words(shap_data)

    for p in range(n_pathways):
        print(f"\nPathway {p}: {len(word_stats[p])} unique words")
        pos = top_words(word_stats[p], "positive", n=5)
        neg = top_words(word_stats[p], "negative", n=5)
        if pos:
            print(f"  Top positive: {', '.join(w for w, *_ in pos)}")
        if neg:
            print(f"  Top negative: {', '.join(w for w, *_ in neg)}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    html = generate_html(word_stats, n_pathways, n_reviews_with_shap)
    with open(OUTPUT_FILE, "w") as f:
        f.write(html)
    print(f"\nReport written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
