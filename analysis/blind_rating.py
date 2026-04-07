"""
Blind Rating: Sample reviews for dimension rating by a fresh Claude session.

Produces:
  - reports/blind_rating_reviews.json: Reviews to rate (NO pathway scores)
  - reports/blind_rating_key.json: Pathway scores for correlation analysis
  - reports/blind_rating_instructions.md: Instructions for the rating session

Usage:
    cd /Users/scytacki/Development/NNmaker && python analysis/blind_rating.py
"""

import json
import os
import random
from load_data import load_all, TARGET_FA_FIT

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "reports")
REVIEWS_FILE = os.path.join(OUTPUT_DIR, "blind_rating_reviews.json")
KEY_FILE = os.path.join(OUTPUT_DIR, "blind_rating_key.json")
INSTRUCTIONS_FILE = os.path.join(os.path.dirname(__file__), "blind_rating_instructions.md")
SAMPLE_SIZE = 100
SEED = 42


def get_contrastive_review_ids():
    """Get IDs of reviews already shown in Phase 2 contrastive report."""
    contrastive_file = os.path.join(OUTPUT_DIR, "phase2_contrastive.json")
    if not os.path.exists(contrastive_file):
        return set()
    with open(contrastive_file) as f:
        data = json.load(f)
    ids = set()
    for pathway in data.values():
        for group in pathway.values():
            for review in group:
                # Extract ID from the review text via hash, or just track texts
                ids.add(review["text"])
    return ids


def sample_reviews(reviews, fa_fit_key, exclude_texts, n=SAMPLE_SIZE):
    """Sample n reviews with pathway scores, excluding those already seen."""
    candidates = []
    for r in reviews:
        if fa_fit_key not in r.get("pathway_scores", {}):
            continue
        if r["text"] in exclude_texts:
            continue
        # Skip synthetic-gpt to avoid biasing formality dimension
        if list(r.get("sources", {}).keys()) == ["synthetic-gpt"]:
            continue
        candidates.append(r)

    random.seed(SEED)
    sampled = random.sample(candidates, min(n, len(candidates)))
    return sampled


def write_reviews_file(sampled, path):
    """Write reviews WITHOUT pathway scores for blind rating."""
    reviews_out = []
    for i, r in enumerate(sampled):
        reviews_out.append({
            "review_number": i + 1,
            "text": r["text"],
        })

    with open(path, "w") as f:
        json.dump(reviews_out, f, indent=2)
    print(f"Wrote {len(reviews_out)} reviews to {path}")


def write_key_file(sampled, fa_fit_key, path):
    """Write pathway scores keyed by review number for later correlation."""
    key_out = []
    for i, r in enumerate(sampled):
        scores = r["pathway_scores"][fa_fit_key]
        key_out.append({
            "review_number": i + 1,
            "pathway_scores": scores,
        })

    with open(path, "w") as f:
        json.dump(key_out, f, indent=2)
    print(f"Wrote key with {len(key_out)} entries to {path}")


def write_instructions(path, n_reviews):
    """Write rating instructions for a fresh Claude session."""
    instructions = f"""# Blind Review Rating Instructions

You are rating {n_reviews} restaurant reviews on several dimensions of writing style.
The reviews are in `analysis/reports/blind_rating_reviews.json`.

## Important

- Rate each review independently based ONLY on the text.
- Do NOT look at any pathway scores, SHAP data, or other analysis files.
- Do NOT read `analysis/observations.md` or any other analysis results.

## Dimensions to Rate

Rate each review on the following dimensions using a scale from **1 to 5**.

### D1: Sentiment
How positive or negative is the overall sentiment of the review?
- 1 = Very negative
- 2 = Somewhat negative
- 3 = Neutral or equally mixed
- 4 = Somewhat positive
- 5 = Very positive

### D2: Personal Voice
How much does the reviewer insert their own personality, opinions, and personal experience?
- 1 = Impersonal, factual, detached — could be written by anyone
- 2 = Slightly personal
- 3 = Moderate personal voice
- 4 = Strong personal voice with opinions and asides
- 5 = Very strong — conversational, opinionated, full of personal tangents and specific experiences

### D3: Formality
How formal and structured is the writing?
- 1 = Very informal — slang, abbreviations, stream-of-consciousness, text-speak
- 2 = Casual
- 3 = Moderate
- 4 = Formal, well-structured
- 5 = Very formal — polished prose, balanced structure, could be from a professional review

### D4: Narrative
Does the reviewer tell a story about a specific visit, or make general evaluative statements?
- 1 = Pure general evaluation — describes what the restaurant IS, no specific visit
- 2 = Mostly evaluative with a brief mention of a visit
- 3 = Mix of narrative and evaluation
- 4 = Mostly narrative — recounts what happened during a visit
- 5 = Pure narrative — tells a detailed story with temporal sequence, specific events, named people

### D5: Specificity
How specific and detailed is the review about particular items, dishes, or comparisons?
- 1 = Very vague — no specific items or details mentioned
- 2 = Slightly specific
- 3 = Moderate — mentions a few items or details
- 4 = Specific — names multiple dishes, describes flavors/textures, or compares to other places
- 5 = Very specific — detailed descriptions of multiple items, sensory details, explicit comparisons

### D6: Sentiment Consistency
Is the sentiment uniform throughout, or does the review mix positive and negative?
- 1 = Completely uniform — all positive or all negative, no contrast
- 2 = Mostly uniform with a minor exception
- 3 = Noticeably mixed — some positive and some negative
- 4 = Deliberately balanced — weighs pros and cons
- 5 = Strongly contrastive — explicitly praises some aspects while criticizing others

### D7: Atmosphere Focus
How much does the review discuss atmosphere, ambience, decor, or setting?
- 1 = No mention of atmosphere at all
- 2 = Brief or passing mention
- 3 = Moderate discussion
- 4 = Significant focus on atmosphere
- 5 = Atmosphere is a major topic of the review

### D8: Emotional Intensity
How emotionally intense or restrained is the writing?
- 1 = Very restrained — cool, measured, diplomatic even when displeased
- 2 = Somewhat restrained
- 3 = Moderate emotional expression
- 4 = Emotionally engaged — strong feelings expressed
- 5 = Very intense — visceral, emphatic, exclamation marks, ALL CAPS, superlatives galore

## Output Format

Save your ratings to `analysis/reports/blind_rating_results.json` in this format:

```json
[
  {{
    "review_number": 1,
    "ratings": {{
      "D1_sentiment": 4,
      "D2_personal_voice": 3,
      "D3_formality": 2,
      "D4_narrative": 3,
      "D5_specificity": 4,
      "D6_sentiment_consistency": 2,
      "D7_atmosphere_focus": 1,
      "D8_emotional_intensity": 3
    }}
  }},
  ...
]
```

## Process

1. Read the reviews file: `analysis/reports/blind_rating_reviews.json`
2. For each review, assign ratings on all 8 dimensions
3. Save results to `analysis/reports/blind_rating_results.json`
4. Do all {n_reviews} reviews — do not skip any

Work through them methodically. It's fine to do them in batches.
"""

    with open(path, "w") as f:
        f.write(instructions)
    print(f"Wrote instructions to {path}")


def main():
    reviews, shap_data, fa_fit_key = load_all()

    exclude_texts = get_contrastive_review_ids()
    print(f"Excluding {len(exclude_texts)} reviews from contrastive report")

    sampled = sample_reviews(reviews, fa_fit_key, exclude_texts, SAMPLE_SIZE)
    print(f"Sampled {len(sampled)} reviews")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    write_reviews_file(sampled, REVIEWS_FILE)
    write_key_file(sampled, fa_fit_key, KEY_FILE)
    write_instructions(INSTRUCTIONS_FILE, len(sampled))


if __name__ == "__main__":
    main()
