"""
Phase 2: Contrastive Review Curation

For each pathway, find reviews that best isolate it (high on target pathway,
low on others). Show review text with SHAP-highlighted words.

Usage:
    cd /Users/scytacki/Development/NNmaker && python analysis/phase2_contrastive.py
"""

import html as html_lib
import os
import numpy as np
from load_data import load_all, TARGET_FA_FIT

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "reports", "phase2_contrastive.html")
TOP_N = 10  # reviews per group


def compute_isolation_scores(reviews, fa_fit_key):
    """Compute isolation scores for each review and pathway.

    Isolation score for pathway p = |score_p| - mean(|score_j| for j != p)
    Higher means the review activates pathway p cleanly relative to others.

    Returns:
        scores_matrix: np.ndarray of shape (n_reviews, n_pathways) with pathway scores
        isolation_matrix: np.ndarray of shape (n_reviews, n_pathways) with isolation scores
        valid_indices: list of review indices that have pathway scores for this fit
    """
    valid_indices = []
    score_rows = []

    for i, review in enumerate(reviews):
        if fa_fit_key in review.get("pathway_scores", {}):
            valid_indices.append(i)
            score_rows.append(review["pathway_scores"][fa_fit_key])

    scores_matrix = np.array(score_rows)
    n_reviews, n_pathways = scores_matrix.shape
    abs_scores = np.abs(scores_matrix)

    isolation_matrix = np.zeros_like(scores_matrix)
    for p in range(n_pathways):
        others_mask = np.ones(n_pathways, dtype=bool)
        others_mask[p] = False
        mean_others = abs_scores[:, others_mask].mean(axis=1)
        isolation_matrix[:, p] = abs_scores[:, p] - mean_others

    return scores_matrix, isolation_matrix, valid_indices


def get_top_reviews(reviews, scores_matrix, isolation_matrix, valid_indices,
                    pathway, group, n=TOP_N):
    """Get top N reviews for a pathway and group.

    group: "positive" (high positive isolated), "negative" (high negative isolated),
           or "indifferent" (near-zero on target pathway).
    """
    pathway_scores = scores_matrix[:, pathway]
    isolation_scores = isolation_matrix[:, pathway]

    if group == "positive":
        # High positive score, high isolation
        mask = pathway_scores > 0
        if not mask.any():
            return []
        candidates = np.where(mask)[0]
        ranked = candidates[np.argsort(-isolation_scores[candidates])]
    elif group == "negative":
        # High negative score (large absolute), high isolation
        mask = pathway_scores < 0
        if not mask.any():
            return []
        candidates = np.where(mask)[0]
        ranked = candidates[np.argsort(-isolation_scores[candidates])]
    else:  # indifferent
        # Near-zero absolute score on target pathway
        ranked = np.argsort(np.abs(pathway_scores))

    selected = ranked[:n]
    result = []
    for idx in selected:
        review_idx = valid_indices[idx]
        result.append({
            "review": reviews[review_idx],
            "pathway_scores": scores_matrix[idx].tolist(),
            "isolation_score": float(isolation_scores[idx]),
            "target_score": float(pathway_scores[idx]),
        })
    return result


def highlight_review_text(review, shap_data, pathway, n_pathways):
    """Generate HTML for review text with SHAP-highlighted words.

    Words are colored by their SHAP contribution to the target pathway:
    blue for positive, red for negative, intensity by magnitude.
    """
    rid = review["id"]
    shap_entry = shap_data.get((rid, TARGET_FA_FIT))

    if shap_entry is None:
        return f'<p class="no-shap">{html_lib.escape(review["text"])}</p>'

    max_abs = 0
    for word_data in shap_entry["words"]:
        abs_score = abs(word_data["scores"][pathway])
        if abs_score > max_abs:
            max_abs = abs_score

    if max_abs == 0:
        max_abs = 1  # avoid division by zero

    spans = []
    for word_data in shap_entry["words"]:
        word = word_data["word"]
        if word in ("[CLS]", "[SEP]"):
            continue
        score = word_data["scores"][pathway]
        intensity = min(abs(score) / max_abs, 1.0)

        if score > 0:
            r, g, b = 43, 108, 176  # blue
        else:
            r, g, b = 197, 48, 48  # red

        alpha = 0.1 + 0.6 * intensity
        style = f"background: rgba({r},{g},{b},{alpha:.2f}); padding: 1px 2px; border-radius: 2px;"
        escaped = html_lib.escape(word)
        spans.append(f'<span style="{style}" title="SHAP: {score:.4f}">{escaped}</span>')

    return " ".join(spans)


def format_scores_bar(pathway_scores, target_pathway):
    """Generate a compact inline bar chart of all pathway scores."""
    bars = []
    for i, score in enumerate(pathway_scores):
        is_target = i == target_pathway
        width = min(abs(score) * 20, 80)  # scale to pixels
        color = "#2b6cb0" if score > 0 else "#c53030"
        border = "2px solid #333" if is_target else "none"
        label = f"P{i}: {score:.2f}"
        bars.append(
            f'<div style="display:inline-block; margin:1px 2px; text-align:center;">'
            f'<div style="font-size:10px;">{label}</div>'
            f'<div style="width:40px; height:{width}px; background:{color}; '
            f'border:{border}; border-radius:2px;"></div></div>'
        )
    return '<div style="display:flex; align-items:flex-end; gap:2px;">' + "".join(bars) + "</div>"


def generate_html(reviews, scores_matrix, isolation_matrix, valid_indices,
                  shap_data, n_pathways, fa_fit_key):
    """Generate the full HTML report."""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Phase 2: Contrastive Reviews — {fa_fit_key}</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1400px;
       margin: 0 auto; padding: 20px; background: #fafafa; }}
h1 {{ border-bottom: 2px solid #333; padding-bottom: 10px; }}
h2 {{ color: #2c5282; margin-top: 40px; position: sticky; top: 0;
     background: white; padding: 10px 0 5px 0; z-index: 20;
     border-bottom: 2px solid #e2e8f0; }}
h3 {{ color: #555; margin-top: 30px; position: sticky; top: 45px;
     background: white; padding: 8px 0 5px 0; z-index: 10;
     border-bottom: 1px solid #eee; }}
.pathway-section {{ background: white; border-radius: 8px; padding: 20px;
                    margin: 20px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.review-card {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 15px;
                margin: 10px 0; }}
.review-text {{ line-height: 1.6; margin: 10px 0; }}
.review-meta {{ font-size: 0.85em; color: #666; }}
.no-shap {{ color: #888; font-style: italic; }}
.positive {{ color: #2b6cb0; }}
.negative {{ color: #c53030; }}
.indifferent {{ color: #718096; }}
.scores-row {{ display: flex; gap: 20px; align-items: flex-start;
               margin-top: 8px; flex-wrap: wrap; }}
.meta {{ color: #888; font-size: 0.9em; }}
.highlight-toggle {{ font-size: 0.8em; color: #4a7ab5; cursor: pointer;
                     border: 1px solid #ccc; background: #f7f7f7; padding: 2px 8px;
                     border-radius: 3px; margin-left: 8px; }}
.highlight-toggle:hover {{ background: #eaeaea; }}
.review-highlighted {{ display: none; }}
</style>
<script>
function toggleHighlight(btn) {{
    const card = btn.closest('.review-card');
    const plain = card.querySelector('.review-plain');
    const highlighted = card.querySelector('.review-highlighted');
    if (!highlighted) return;
    if (highlighted.style.display === 'none' || highlighted.style.display === '') {{
        highlighted.style.display = 'block';
        plain.style.display = 'none';
        btn.textContent = 'Hide SHAP';
    }} else {{
        highlighted.style.display = 'none';
        plain.style.display = 'block';
        btn.textContent = 'Show SHAP';
    }}
}}
</script>
</head>
<body>
<h1>Phase 2: Contrastive Review Curation</h1>
<p class="meta">FA fit: {fa_fit_key} | Top {TOP_N} reviews per group per pathway
| Words highlighted by SHAP contribution (hover for value)</p>
"""

    for p in range(n_pathways):
        html += f'<div class="pathway-section">'
        html += f"<h2>Pathway {p}</h2>"

        for group, label, css_class in [
            ("positive", "High Positive (Isolated)", "positive"),
            ("negative", "High Negative (Isolated)", "negative"),
            ("indifferent", "Near Zero (Contrast)", "indifferent"),
        ]:
            top = get_top_reviews(
                reviews, scores_matrix, isolation_matrix,
                valid_indices, p, group
            )
            html += f'<h3 class="{css_class}">{label} ({len(top)} reviews)</h3>'

            for item in top:
                review = item["review"]
                highlighted = highlight_review_text(review, shap_data, p, n_pathways)
                plain_text = html_lib.escape(review["text"])
                has_shap = shap_data.get((review["id"], TARGET_FA_FIT)) is not None
                sentiment = review.get("target_label", "unknown")
                sources = ", ".join(review.get("sources", {}).keys())
                isolation = item["isolation_score"]

                html += '<div class="review-card">'
                html += f'<div class="review-meta">Source: {sources} | Sentiment: {sentiment} | '
                html += f'Target score: {item["target_score"]:.3f} | '
                html += f'Isolation: {isolation:.3f}'
                if has_shap:
                    html += '<button class="highlight-toggle" onclick="toggleHighlight(this)">Show SHAP</button>'
                html += '</div>'
                html += f'<div class="review-text review-plain">{plain_text}</div>'
                if has_shap:
                    html += f'<div class="review-text review-highlighted">{highlighted}</div>'
                html += f'<div class="scores-row">{format_scores_bar(item["pathway_scores"], p)}</div>'
                html += "</div>"

        html += "</div>"

    html += "</body></html>"
    return html


def main():
    reviews, shap_data, fa_fit_key = load_all()

    print("Computing isolation scores...")
    scores_matrix, isolation_matrix, valid_indices = compute_isolation_scores(
        reviews, fa_fit_key
    )
    n_pathways = scores_matrix.shape[1]
    print(f"  {len(valid_indices)} reviews with pathway scores, {n_pathways} pathways")

    # Summary stats
    for p in range(n_pathways):
        iso = isolation_matrix[:, p]
        print(f"  Pathway {p}: isolation range [{iso.min():.2f}, {iso.max():.2f}], "
              f"median {np.median(iso):.2f}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    html = generate_html(
        reviews, scores_matrix, isolation_matrix, valid_indices,
        shap_data, n_pathways, fa_fit_key
    )
    with open(OUTPUT_FILE, "w") as f:
        f.write(html)
    print(f"\nReport written to {OUTPUT_FILE}")

    # Write JSON for easy programmatic access
    import json
    json_data = {}
    for p in range(n_pathways):
        json_data[f"pathway_{p}"] = {}
        for group in ["positive", "negative", "indifferent"]:
            top = get_top_reviews(
                reviews, scores_matrix, isolation_matrix,
                valid_indices, p, group
            )
            json_data[f"pathway_{p}"][group] = [
                {
                    "text": item["review"]["text"],
                    "source": list(item["review"].get("sources", {}).keys()),
                    "sentiment": item["review"].get("target_label"),
                    "target_score": item["target_score"],
                    "isolation_score": item["isolation_score"],
                    "pathway_scores": item["pathway_scores"],
                }
                for item in top
            ]

    json_file = OUTPUT_FILE.replace(".html", ".json")
    with open(json_file, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"JSON written to {json_file}")


if __name__ == "__main__":
    main()
