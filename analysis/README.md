# Pathway Analysis

Scripts for interpreting what each neural pathway (factor) encodes.

## Prerequisites

- Python with `markdown` and standard data-science libraries (numpy, pandas, scipy, scikit-learn)
- Source SHAP CSV files and review data in `browser-data/` (see that folder's README)

## Regenerating Reports

All scripts write to `analysis/reports/`. Run from the repo root:

```bash
# Phase 1: SHAP word aggregation per pathway
python analysis/phase1_shap_words.py

# Phase 2: contrastive review curation with SHAP highlights
python analysis/phase2_contrastive.py

# Blind rating (runs Claude subagents to rate 100 reviews)
python analysis/blind_rating.py

# Correlation analysis between blind ratings and pathway scores
python analysis/correlate_ratings.py
python analysis/correlate_ratings_advanced.py

# Convert markdown files (index, observations, instructions) to HTML
python analysis/convert_md_to_html.py
```

`load_data.py` is a shared module imported by the analysis scripts. It wraps
`browser-data/generate_s3_data.py` to load reviews, activations, and SHAP data.
The first run parses ~1 GB of SHAP CSVs and caches the results in
`.data_cache.pkl`. Subsequent runs reuse the cache. Delete the cache file to
force a reload.

See `index.md` for a guide to the generated reports and how they relate to each
analysis phase.

## Uploading

```bash
cd analysis && ./upload_reports.sh
```

Uploads `reports/` to S3 at `models-resources.concord.org/neural-pathways/analysis/scytacki-1/`.
If extending this work, update the prefix in `upload_reports.sh` to a new
`[username]-[N]` (e.g. `scytacki-2`) so previous uploads are preserved.
