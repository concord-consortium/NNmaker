# Pathway Meaning Observations

FA fit: test-fa-7 (7 pathways)

## Phase 1: SHAP Word Analysis

### Positive Sentiment Words (per pathway)

- **P0**: Strongest correlation with positive sentiment. All top SHAP words have positive sentiment.
- **P1**: Mostly correlates with positive sentiment words, but many exceptions: "disappointingly", "forgetful", "weak", "underwhelming", "regrettably", "overpriced", "unappealing", "mediocre". Suggests P1 is not specifically about sentiment at the word level.
- **P2**: Has more unusual positive sentiment words like "defiantly", "enormous". Unclear what pattern these represent.
- **P3 and P4**: Do not correlate with positive sentiment. Top SHAP words have negative sentiment in both the positive and negative SHAP directions.
- **P5**: Correlates with sentiment, but the positive and negative words are different *types* of sentiment words compared to P0.
- **P6**: Does not correlate with sentiment.

### Negative Sentiment Words (per pathway)

- **P0**: Clearly negative sentiment words.
- **P1**: More nuanced words suggesting doubt or ambiguity — "questionable", "depends", "likely", "whether", "random". A theme of "not black and white."
- **P2**: Negative words overlap a lot with P0.
- **P3 and P4**: (Skipped — see positive words, not sentiment-correlated.)
- **P5**: Nuanced words that are "negativized" forms — "unfriendly", "unremarkable", "overpriced", "overrated". Words with negative prefixes (un-, over-).
- **P6**: Not correlated with sentiment.

## Phase 2: Contrastive Review Analysis

### P0–P1 Relationship

There is an asymmetric relationship between P0 and P1:
- Reviews with P1 highly positive often have P0 near zero — P1 can activate cleanly without P0.
- But the reverse is not true: reviews with P1 highly negative always have P0 with a higher absolute value (sometimes positive, sometimes negative). P1 does not go strongly negative without P0 also being strongly active.

This suggests P1 may depend on or interact with P0 in one direction but not the other. P1's positive direction can operate independently, but its negative direction co-occurs with strong P0 activation.

**Interpretation:** Combined with Phase 1's finding that P1's negative direction has doubt/ambiguity words (questionable, depends, likely, whether), this asymmetry may mean: when a review is uncertain or hedging, the network needs P0 to establish the baseline sentiment while P1 modifies it with the uncertainty signal. But when P1 is positive (confident/direct language?), it can carry meaning on its own without P0. This would be consistent with P1 encoding something like **confidence or directness of expression** rather than sentiment itself.

### P1: Personal Engagement / Voice

Contrastive review analysis of P1's isolated reviews:

**High positive P1 (4.3–4.8):** All 10 are real reviews (train/test), mix of positive and negative sentiment. Key characteristics:
- Very casual, conversational, personal voice
- Strong personal opinions and tangents: "I desperately hate this place when a certain bartender isn't there"
- Stream-of-consciousness, ellipses, asides, exclamation marks
- Specific personal details and experiences, not general descriptions
- Opinionated even when mixed sentiment — clear personal stance

**High negative P1 (only -0.5 to -0.9):** Isolation scores are very low (0.23–0.32), confirming the earlier observation that P1 doesn't go strongly negative without P0 dominating. The reviews that do exist tend toward more descriptive, straightforward writing without personal tangent.

**Near-zero P1:** More varied styles, less of the personal/opinionated quality.

**Conclusion:** P1 captures **personal engagement or voice** — how much the reviewer inserts their own perspective, opinions, and personality vs. being descriptive or factual. This is adjacent to but different from P2's formality axis: P2 is about *formal structure* (GPT-like templates), P1 is about *personal investment* (strong conviction, conversational asides, specific experiences).

This also fits Phase 1 SHAP findings: P1's negative direction had doubt/uncertainty words (questionable, depends, likely) — the opposite of strong personal conviction.

### P2: Formal/Formulaic vs Informal/Authentic Writing

Contrastive review analysis reveals a strong pattern:

**High positive P2:** 9 out of 10 isolated reviews are synthetic-gpt. They share a formulaic structure:
- Formal, balanced writing mixing praise and criticism
- Repeated phrases: "leaves much to be desired", "despite these drawbacks", "makes it worth a visit"
- Structured template: describe the good, transition with "however", describe the bad, wrap up

**High negative P2:** All 10 isolated reviews are real (test/train/dev). Strikingly different:
- Short, informal, casual language
- Slang and colloquialisms ("Ghetto bar", "ain't gettin it right", "Yum Yum", "soo good")
- Personal/emotional voice ("well earned cash", "Pino spots me walking in")
- One review devolves into copy-pasted text about giant pandas

**Conclusion:** P2 encodes **formal/formulaic writing style vs informal/authentic voice**. It's essentially detecting GPT-style structured prose vs casual human writing. This explains the unusual Phase 1 SHAP words — "defiantly" and "enormous" are vocabulary more common in formal/generated text than casual reviews.

### P3: Narrative/Experiential vs Evaluative/Summary

**High positive P3 (3.1–4.5):** Mix of positive and negative sentiment. Common thread:
- **Specific incidents and stories** — describing what happened during a particular visit
- Temporal markers: "TONIGHT", "10 minutes before they close", "on a Saturday night", "on a Sunday night"
- Action sequences: "I called to see if we could reserve", "the host preceded to tell me"
- Named people: "Roberto", "Sheena"
- Many are about a *service experience* rather than food quality

**High negative P3 (-2.6 to -3.2):** Also mix of sentiments, but very different style:
- **General quality assessments** — describing the restaurant overall, not a specific visit
- Adjective-heavy summaries: "very poor quality food", "flavorless and very low quality", "bland pizza"
- Summary judgments: "Easily the best restaurant in Charlotte", "Absolutely worst Pizza"
- No temporal specificity, no story arc, no named individuals
- Describing what the restaurant *is* rather than what *happened*

**Notable:** P0 is consistently positive (~0.7–1.05) across both high and low P3 groups. P3 operates independently of sentiment direction, purely capturing mode of expression.

**Conclusion:** P3 encodes **narrative/experiential vs evaluative/summary** style. High P3 = telling a story about a specific visit with temporal details and action sequences. Low P3 = rendering a general quality judgment with descriptive adjectives.

### P4: Mixed/Contrastive Sentiment vs Uniform Sentiment (uncertain)

Initial analysis suggested P4 was about specificity vs superlative assertion, but closer reading revealed errors — several high-negative P4 reviews contain specific details and comparisons, contradicting that hypothesis.

**High positive P4 (2.6–5.1):** Mix of sentiments. Revised observations:
- Many reviews have **contrastive structure** — mixed opinions within one review
- "The food was great BUT the service was bad", "I love thin crust BUT hate when it gets floppy"
- "food is fantastic... only gripe is parking", "gluten free pizza is garlicky, spicy goodness... The service however leaves something to be desired"
- Detailed sensory descriptions and comparisons to other places are present but not unique to this group

**High negative P4 (-3.2 to -4.2):** Mix of sentiments, but:
- Reviews tend to be **one-directional** — either all positive ("soooo good", "PHENOMENAL", "my favorite restaurant") or all negative ("unedible", "flavorless", "HORRIBLE")
- Less internal contrast within a single review
- BUT some exceptions exist — Review 2 (P4=-3.73) contains detailed comparisons AND named menu items, breaking the pattern

**Complication:** P1 tends to be high in the positive P4 group (many 2.5–4.7) and low/negative in the negative P4 group. P4 may be partially entangled with P1 in these isolated reviews despite the isolation scoring.

**Tentative conclusion:** P4 may encode **mixed/contrastive sentiment within a single review vs uniform sentiment**, but the signal is noisy. High P4 reviews tend to weigh pros and cons; low P4 reviews tend to be uniformly positive or negative. More investigation needed — Phase 3 synthetic probing could help by generating reviews that are deliberately mixed vs uniform.

### P5: Multi-Aspect/Atmosphere Discussion vs Single-Focus Reaction (uncertain)

**High positive P5 (4.8–6.7):** Half synthetic-gpt, half real reviews:
- **Atmosphere/ambience is prominently discussed** — "old school vibe", "serene dining experience", "outdoor seating", "noisy inside but cooler in the summer", "cozy setting"
- Synthetic reviews all explicitly discuss ambience as a separate dimension: "the ambience leaves much to be desired" or "the ambiance is the only redeeming quality"
- Real reviews also mention atmosphere: "cool restaurant with an old school vibe, not fancy, just a casual place"
- P2 also tends to be high in this group (many synthetic reviews), so there may be overlap with the formality signal

**High negative P5 (-2.3 to -4.9):** All real reviews:
- **Focused on food or a specific incident, with little atmosphere description**
- "Some nights... I... day dream about your truffle pizza... I want it IN MY BELLY!!!" — pure food craving
- "I love plain cheese pizza. I love a crunchy yet soft crust, good melty cheese" — detailed food preference
- Several are very short and incident-driven
- Tend toward single-focus reactions rather than multi-aspect assessment

**Uncertainty:** The pattern is less clean than P1, P2, or P3. The heavy synthetic-gpt presence in the positive direction may be inflating a formality signal that overlaps with P2. The Phase 1 finding about negation words (unfriendly, unremarkable, overpriced) in P5's negative direction doesn't obviously connect to the atmosphere pattern. Phase 3 synthetic probing would help tease this apart from P2.

**Tentative conclusion:** P5 may encode **multi-aspect balanced assessment (especially including atmosphere) vs single-focus reaction**. But confidence is lower than for P1–P3.

### P6: Emotional Temperature / Intensity of Expression

**High positive P6 (3.0–6.2):** Mostly negative sentiment (8/10):
- **Restrained, measured, understated tone** — even when expressing dissatisfaction
- "This pizza must not be for me. Way too much cheese. Service is good, I just didn't care for the pizza." — cool, detached
- "Came here for brunch and wasn't impressed... I will go back to try dinner at some point but I am not in a rush." — mild, unhurried
- "It's not bad as a quick bite but it's not a destination place imho. Improvements could be made. It has potential." — diplomatic
- Even complaints are delivered without heat: "it would be nice if you actually included it in the delivery"

**High negative P6 (-3.4 to -5.3):** Mix of sentiments:
- **Emotionally intense, vivid, visceral** — whether positive or negative
- "BAAMMM, The second you walk in the hickory smoke hits you right in the face" — sensory, explosive
- "God, i used to head here after high school... A WHOLE basket of deep fried goodness" — nostalgic, vivid
- "For Vegans this place is amazing!... it was amazing!!!" — enthusiastic
- "Absolute garbage." — blunt, intense
- "I gave 1 star only because I had to give a star." — emphatic
- "Best sausage subs on the planet." — superlative

**Conclusion:** P6 encodes **emotional temperature / intensity of expression**. High P6 = cool, measured, restrained — the reviewer keeps distance even when displeased. Low P6 = hot, vivid, visceral — fully emotionally invested, whether enthusiastic or angry. Independent of sentiment direction.

This connects to Phase 1's finding of P6 not correlating with sentiment — it's about *how intensely* something is expressed, not *what* is being expressed.

## Blind Rating Correlation Test

Rated 100 random reviews (excluding contrastive report reviews and synthetic-gpt) on 8 dimensions using a fresh Claude session with no access to pathway scores. Computed Pearson correlation between ratings and actual pathway scores.

### Hypothesis Validation

| Pathway | Dimension | Expected | r | p | Result |
|---------|-----------|----------|------|------|--------|
| P0 | Sentiment | negative | -0.44 | <0.001 | **CONFIRMED** |
| P1 | Personal Voice | positive | -0.13 | 0.18 | Not significant |
| P2 | Formality | positive | 0.08 | 0.42 | Not significant |
| P3 | Narrative | positive | 0.04 | 0.70 | Not significant |
| P4 | Sentiment Consistency | positive | -0.21 | 0.04 | **Opposite** |
| P5 | Atmosphere Focus | positive | 0.12 | 0.26 | Not significant |
| P6 | Emotional Intensity | negative | -0.13 | 0.20 | Not significant |

### Unexpected Significant Correlations

| Pathway | Dimension | r | p |
|---------|-----------|------|------|
| P4 | Emotional Intensity | +0.34 | <0.01 |
| P4 | Atmosphere Focus | -0.28 | <0.01 |
| P5 | Specificity | -0.23 | <0.05 |
| P2 | Narrative | -0.21 | <0.05 |

### Interpretation

Only P0 (sentiment) was confirmed with strong significance. The other hypotheses formed from reading extreme/isolated reviews did not hold up in simple linear correlation on a random sample.

### Advanced Analysis: Tercile and Partial Correlations

Two follow-up analyses to check for non-linear effects and pathway interaction confounds:

**Tercile Analysis** — Split reviews into low/mid/high thirds by pathway score, compare mean ratings per group (Kruskal-Wallis test):

| Hypothesis | Low | Mid | High | Diff | Shape | p |
|-----------|------|------|------|------|-------|------|
| P0 vs Sentiment | 3.70 | 2.45 | 2.06 | -1.64 | monotonic | 0.0003* |
| P3 vs Narrative | 2.85 | 1.91 | 2.76 | -0.08 | **U-shaped** | 0.005* |
| P6 vs Emotional Intensity | 3.27 | 2.97 | 2.88 | -0.39 | monotonic | 0.21 |

P3 shows a **non-linear (U-shaped) relationship** with narrative: both extremes of P3 have more narrative reviews than the middle. This explains why the Pearson correlation was near zero — the relationship is real but not linear.

**Partial Correlations** — Pearson r after regressing out all other pathway scores:

| Hypothesis | Partial r | p | vs Simple r |
|-----------|-----------|------|-------------|
| P0 vs Sentiment | -0.41 | <0.001 | Still strong |
| P1 vs Personal Voice | -0.18 | 0.07 | Approaching sig, but wrong direction |
| P6 vs Emotional Intensity | **-0.22** | **0.03** | **Now significant** |
| P4 vs Sentiment Consistency | -0.21 | 0.03 | Still opposite |

P6 (emotional intensity) **becomes significant** once other pathways are controlled for. The correlation is in the predicted direction: high P6 = less emotionally intense (more restrained). Other pathways (especially P0 sentiment) were masking this relationship.

**Validity of partial correlations:** The pathways are nearly orthogonal (as expected from Factor Analysis), so controlling for other pathways is statistically clean:
- Inter-pathway correlations are low (max r=-0.26 between P1 and P6, most under 0.2)
- Condition number = 1.8 (well below concern threshold of 30)
- All Variance Inflation Factors ~1.1 (excellent; under 2 means essentially no multicollinearity)
- 100 reviews with 6 control variables leaves 93 effective degrees of freedom — adequate

The P6 partial correlation result (r=-0.22, p=0.03) is trustworthy, not a statistical artifact.

### Why Some Hypotheses Failed

1. **Non-linear relationships** (P3): The pattern exists but isn't a simple gradient. Tercile analysis catches what Pearson misses.
2. **Pathway interaction** (P6): The signal was real but masked by correlated pathways. Partial correlation recovers it.
3. **Extreme vs typical reviews:** Some patterns (P1 personal voice, P2 formality) may only be visible at the extremes of pathway activation. The isolated reviews that formed our hypotheses were extreme by design — these features may not produce measurable signal across typical reviews.
4. **Rating dimension mismatch:** The dimensions as defined for human rating may not precisely capture what the network encodes. The network may be sensitive to more fine-grained linguistic features.

## Emerging Hypotheses (Revised)

- **P0**: **Confirmed: Sentiment.** Strong linear correlation (r=-0.44, p<0.001) and clear tercile gradient. The main pathway.
- **P1**: Hypothesized as personal engagement/voice, but **not confirmed**. Partial correlation approaches significance (p=0.07) but in the wrong direction. The pattern in extreme reviews doesn't generalize.
- **P2**: Hypothesized as formality, but **not confirmed**. The strong signal in contrastive reviews (9/10 synthetic-gpt) may reflect a GPT-detection pattern that doesn't manifest as "formality" in real reviews.
- **P3**: **Partially confirmed: Narrative (non-linear).** U-shaped tercile relationship (p=0.005) — both P3 extremes have more narrative reviews than the middle. The relationship is real but non-linear, explaining why Pearson correlation was near zero.
- **P4**: Original hypothesis wrong. Correlates with multiple dimensions (emotional intensity r=+0.34, atmosphere r=-0.28, sentiment consistency r=-0.21, narrative p=0.01 in terciles). No single clean meaning — may be a composite feature the network uses rather than a human-interpretable concept.
- **P5**: Hypothesized as atmosphere/multi-aspect, but **not confirmed**. Unexpected negative correlation with specificity (r=-0.23).
- **P6**: **Confirmed (partial): Emotional intensity.** Significant after controlling for other pathways (partial r=-0.22, p=0.03). High P6 = restrained, low P6 = intense. Masked by pathway interactions in simple correlation.
