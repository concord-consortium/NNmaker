# Pathway Meaning Discovery

## Problem

We have 7 neural pathways (from `test-fa-7` factor analysis) that explain ~90% of the variance in DistilBERT's activations on Yelp reviews. Each pathway captures some pattern the network learned, but we don't know what those patterns mean in human terms.

Previous attempts to correlate pathways with external attributes (food/service/ambience quality) showed signal, but the attributes were distributed across multiple pathways rather than isolating individual ones. This suggests pathways may encode something more specific than broad quality categories — possibly tonal or stylistic features of review language rather than (or in addition to) topical content.

## Goal

Identify human-readable meanings for as many of the 7 pathways as possible (success = labeling 2-3). This is a research investigation, not a tool build. The findings will validate the educational narrative that ML models can be interpreted, which unlocks the broader project of teaching middle schoolers about neural network interpretability.

## Approach

Three phases, each building on the previous. Between phases, we pause to read output, discuss findings, and form/refine hypotheses.

### Phase 1: SHAP Word Analysis

Aggregate existing word-level SHAP data to find the most influential words per pathway.

**Data source:** 1,842 test-set reviews with pre-computed SHAP values for `test-fa-7`.

**Process:**
1. Load all SHAP data from S3-format bucket files (`shap/test-fa-7/{bucket}.json`)
2. For each of the 7 pathways, aggregate word SHAP values across all reviews
3. Split by direction: words that consistently push the pathway score positive vs negative
4. Rank by total influence (sum of absolute SHAP values) and frequency (number of reviews the word appears in)

**Output:** An HTML report showing the top ~30 words per pathway per direction, with stats (total SHAP contribution, review count, average contribution per occurrence).

### Phase 2: Contrastive Review Curation

Find reviews that best isolate each pathway's signal, then read them with SHAP word highlights.

**Isolation scoring:** For each review and each pathway, compute:
- `|score_target| - mean(|score_others|)` or similar ratio
- Rank reviews by how cleanly they activate one pathway over others

**Output per pathway (HTML report):**
- Top 5-10 reviews with highest positive isolated score
- Top 5-10 reviews with highest negative isolated score
- Top 5-10 reviews near zero on the target (contrast group)
- Each review shown with:
  - Full text with SHAP-highlighted words (color-coded by contribution direction/magnitude)
  - All pathway scores displayed alongside
  - Isolation score

### Phase 3: Synthetic Probing

Generate short, controlled synthetic reviews to test hypotheses from Phases 1-2.

**Dimensions to probe (refined based on earlier findings):**
- Topical: food only, service only, ambience only, value/price
- Tonal: sarcastic, emphatic/superlative, measured/clinical, narrative/storytelling, hedging/mixed, emotional/personal
- Structural: very short, list-style, comparative

**Review design:** 1-2 sentences each, ~5 reviews per dimension per sentiment direction (positive/negative). Designed to vary one dimension while holding others constant.

**Process:**
1. Generate review batches using GPT (similar to existing `gen_synth_data.py`)
2. Run through DistilBERT to extract activations
3. Score against `test-fa-7` factor analysis to get pathway scores
4. Compare pathway score patterns across dimensions

**Output:** HTML report with a matrix of dimension × pathway (average scores), plus individual review scores for inspection.

## Target FA Fit

`test-fa-7` (7 pathways fit on 3,000 test-split reviews). Chosen because it has existing SHAP data for 1,842 reviews, avoiding the need to recompute.

## Output Format

All reports are standalone HTML files — no server required, just open in a browser. HTML allows color-coded SHAP highlights, sortable tables, and faster scanning than text/CSV.

**Fallback:** An explorer application exists in a separate repository that provides a UI over the S3 data. If generating static HTML reports becomes limiting, we can extend that application instead.

## What's Out of Scope

- Building a reusable student-facing tool (future work, contingent on finding meaning)
- Interpreting `train-fa-6` or `dev-fa-6` (focus on one fit)
- Automating hypothesis formation (stays human-driven)
- Modifying the browser visualization or S3 data format
- Generating SHAP data for additional reviews or FA fits

## Deliverables

- Python scripts in a new `analysis/` directory at the project root
- HTML reports for each phase
- Documented findings: which pathways we could label and what they mean

## Success Criteria

- At least 2-3 pathways have plausible human-readable labels
- Labels are supported by converging evidence from multiple phases (word patterns + review reading + synthetic confirmation)
- Enough confidence to say "this network learned interpretable features" for the educational narrative
