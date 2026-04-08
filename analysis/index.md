# Neural Pathway Analysis

FA fit: test-fa-7 (7 pathways)

## Background

A DistilBERT model was fine-tuned on restaurant review sentiment. Factor
analysis was applied to its internal activations, producing 7 orthogonal
pathways. Each pathway captures some pattern the network learned, but we
don't know what those patterns mean in human terms.

The purpose of fitting pathways is to decompose the model's internal
representation into interpretable parts. Pathways reveal what attributes of
the input the model is encoding — but not necessarily what it uses for
its final decision. DistilBERT is a general language model that builds rich
representations of text (syntax, style, tone, semantics), and only a small
classification head selects which features to use for sentiment. Factor analysis is applied to both the internal activations (768 neurons) and
the classification head (12 neurons). Because we use StandardScaler, each
neuron contributes equally to the variance, so the classification head
accounts for only ~1.5% (12/780) of the variation being fitted. The pathways
overwhelmingly capture what the general language model represents, including
features it may ignore for the current task. This is useful both for understanding what the model pays attention to
and for identifying patterns it shouldn't be encoding, like bias.

Ideally each pathway maps to a single interpretable attribute — that gives
the cleanest explanation and is most accessible to a general audience (this
project targets middle school students). But that isn't guaranteed. An
attribute may span multiple pathways, and a pathway may encode multiple
attributes. Even with multi-pathway correlations, you can still compute a
likelihood that the model was paying attention to a given attribute. The
explanation is just harder to communicate.

An earlier analysis correlated pathway scores with external quality
attributes (food, service, ambience). It found signal, but the same
attributes correlated with multiple pathways, which didn't clarify what
individual pathways were doing. This analysis takes a different approach:
instead of starting with external attributes and checking for correlations,
it starts from the pathways themselves — looking at what words and reviews
activate each one — to discover what meanings they encode. It focused on
finding single-pathway meanings as the simplest case.

## Methodology

The analysis proceeded in phases, with human review between each phase to
form and refine hypotheses. The discovery process is fundamentally "guess and
check" — SHAP words and contrastive reviews generate informed guesses about
pathway meaning, and blind rating validates whether those guesses hold up:

1. **SHAP Word Analysis** — For each pathway, aggregate word-level SHAP values
   across all 1,842 test-set reviews. This reveals which words most activate
   or suppress each pathway, giving initial clues about meaning.

2. **Contrastive Review Curation** — Find reviews where a single pathway is
   highly active while others are near zero (high "isolation score"). Reading
   these reviews with SHAP-highlighted text reveals patterns that word lists
   alone miss.

3. **Blind Rating Validation** — To test whether the hypothesized meanings
   hold up beyond extreme examples, 100 random reviews were rated on 8
   writing dimensions by a separate Claude session with no access to pathway
   scores. Correlations between the blind ratings and actual pathway scores
   test whether the patterns generalize.

## Results

- [Pathway Meaning Observations](observations.html) — Synthesized findings across all phases, including blind rating validation results and revised hypotheses for each pathway.

### Pathway Significance

- [Pathway Significance](pathway_significance.html) — Point-biserial correlations between pathway scores and sentiment across all FA fits. Argues that "importance" values should not be shown for pathways without significant correlation to the output.

## Reports

### Analysis Phases

- [Phase 1: SHAP Word Analysis](phase1_shap_words.html) — Top SHAP words per pathway — which words most activate or suppress each pathway.
- [Phase 2: Contrastive Review Curation](phase2_contrastive.html) — Reviews with extreme isolated pathway scores, with SHAP-highlighted text.

### Blind Rating Validation

- [Blind Rating Correlations](blind_rating_correlations.html) — Pearson correlations between human-rated dimensions and pathway scores.
- [Advanced Correlation Analysis](blind_rating_advanced.html) — Tercile analysis, partial correlations, and non-linear relationship checks.
- [Blind Rating Instructions](blind_rating_instructions.html) — The rating protocol used for the blind validation study.

## Data Files

- [phase2_contrastive.json](phase2_contrastive.json) — contrastive review data
- [blind_rating_results.json](blind_rating_results.json) — raw blind rating scores
- [blind_rating_reviews.json](blind_rating_reviews.json) — the 100 reviews that were rated
- [blind_rating_key.json](blind_rating_key.json) — mapping of review IDs to pathway scores
