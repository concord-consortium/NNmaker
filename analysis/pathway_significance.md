# Pathway Significance: Should We Show "Importance" for All Pathways?

## Background

The `generate_s3_data.py` script computes a "pathway importance" value for each
pathway by fitting a logistic regression on the pathway scores to predict sentiment
(positive/negative). The logistic regression coefficients become the importance values.
This is step #2 ("Linear Comparisons") from Fiacco's thesis — measuring how much
each pathway influences the model's output.

## The Problem

All pathways get an importance coefficient, but most pathways have **no significant
correlation with sentiment**. Showing an importance value for a non-significant
pathway is misleading — it implies the pathway matters for the prediction when
statistically it does not.

## Point-Biserial Correlation Results

Because the pathways are orthogonal (from Factor Analysis), a simple point-biserial
correlation between each pathway's score and the binary sentiment target tells the
same story as the multiple regression — no confounding between pathways to control for.

### Train FA fit (6 pathways, seed=42, n=2700)

| Pathway | Correlation | p-value     | Significant |
|---------|-------------|-------------|-------------|
| 0       | 0.9892      | 0.00e+00    | ***         |
| 1       | -0.0255     | 1.85e-01    |             |
| 2       | -0.0119     | 5.37e-01    |             |
| 3       | 0.0000      | 1.00e+00    |             |
| 4       | 0.0048      | 8.04e-01    |             |
| 5       | -0.0006     | 9.75e-01    |             |

Only pathway 0 is significant. No other pathway has a detectable relationship
with the sentiment prediction.

### Test FA fit (7 pathways, seed=0, n=3000)

| Pathway | Correlation | p-value     | Significant |
|---------|-------------|-------------|-------------|
| 0       | -0.9262     | 0.00e+00    | ***         |
| 1       | -0.0633     | 5.21e-04    | ***         |
| 2       | 0.0607      | 8.88e-04    | ***         |
| 3       | 0.0387      | 3.42e-02    | *           |
| 4       | 0.0325      | 7.48e-02    |             |
| 5       | 0.0012      | 9.49e-01    |             |
| 6       | -0.0228     | 2.12e-01    |             |

Pathway 0 dominates (r = -0.93). Pathways 1, 2, and 3 reach statistical
significance but with very small effect sizes (|r| = 0.04–0.06).

### Dev FA fit (6 pathways, seed=0, n=300)

| Pathway | Correlation | p-value     | Significant |
|---------|-------------|-------------|-------------|
| 0       | -0.9624     | 9.94e-171   | ***         |
| 1       | -0.1038     | 7.27e-02    |             |
| 2       | 0.0519      | 3.70e-01    |             |
| 3       | 0.0254      | 6.61e-01    |             |
| 4       | -0.0044     | 9.40e-01    |             |
| 5       | 0.0170      | 7.69e-01    |             |

Only pathway 0 is significant. With only 300 reviews, there isn't enough
statistical power to detect the small effects visible in the test fit.

## Recommendation

The browser UI should **not display pathway importance for pathways that lack a
significant correlation with the output**. Showing a non-significant importance
value suggests the pathway matters for prediction when it doesn't — this would
be confusing for 8th graders and is misleading in general.

Options:
1. Include the p-value alongside importance and only highlight pathways that
   pass a significance threshold (e.g., p < 0.05).
2. Omit the importance value entirely for non-significant pathways.
3. Grey out or de-emphasize non-significant pathways in the visualization.

## Connection to Fiacco's Thesis

This analysis implements what Fiacco calls "Linear Comparisons" (Section 3.1.3)
and "Evaluating Pathway Effects" — correlating pathway activations with the model's
output to determine which pathways actually influence the prediction. The thesis
uses this alongside "Linear Probes" (Section 3.1.4) which test whether a pathway
encodes a specific phenomenon. Both pieces are needed: a pathway can encode
something interesting (e.g., writing style) without influencing the sentiment
prediction. Only pathways that are both interpretable AND influential should be
presented as "important" for the model's decision.

## Implication for Bias Training

This also motivates the plan to intentionally train the model with biased data
and weight the 12 trained neurons more heavily in the StandardScaler. Without
that, the model learns one dominant sentiment pathway and the secondary pathways
— while they capture real structure in the activations (writing style, narrative
mode, emotional intensity) — don't measurably influence the classification.
For the educational goal of showing students how bias works inside a model,
we need pathways that are both interpretable and significantly correlated with
the output.
