# Blind Review Rating Instructions

You are rating 100 restaurant reviews on several dimensions of writing style.
The reviews are in `analysis/reports/blind_rating_reviews.json`.

## Important

- Rate each review independently based ONLY on the text.
- Do NOT look at any pathway scores, SHAP data, or other analysis files.
- Do NOT read `analysis/observations.md` or any other analysis results.

## Strategy: Parallel Subagents

There are 100 reviews. To speed this up, use the Agent tool to dispatch **10 subagents in parallel**, each rating a batch of 10 reviews.

### Step 1: Read the reviews file

Read `analysis/reports/blind_rating_reviews.json` to get all 100 reviews.

### Step 2: Dispatch 10 subagents in parallel

Send all 10 Agent tool calls in a **single message** so they run concurrently. Each subagent gets:
- The full text of its 10 reviews (paste the text directly — don't make the subagent read the file)
- The dimension definitions (copy the "Dimensions to Rate" section below into each prompt)
- Instructions to return a JSON array of 10 rating objects

Batch assignments:
- Agent 1: reviews 1-10
- Agent 2: reviews 11-20
- Agent 3: reviews 21-30
- Agent 4: reviews 31-40
- Agent 5: reviews 41-50
- Agent 6: reviews 51-60
- Agent 7: reviews 61-70
- Agent 8: reviews 71-80
- Agent 9: reviews 81-90
- Agent 10: reviews 91-100

Each subagent prompt should look like:

```
Rate the following 10 restaurant reviews on 8 dimensions using a 1-5 scale.
Return ONLY a JSON array, no other text.

[paste dimension definitions here]

[paste the 10 reviews here, each with its review_number]

Return format:
[
  {
    "review_number": N,
    "ratings": {
      "D1_sentiment": ...,
      "D2_personal_voice": ...,
      "D3_formality": ...,
      "D4_narrative": ...,
      "D5_specificity": ...,
      "D6_sentiment_consistency": ...,
      "D7_atmosphere_focus": ...,
      "D8_emotional_intensity": ...
    }
  },
  ...
]
```

### Step 3: Combine results

After all subagents return, combine their JSON arrays into a single array of 100 entries and write it to `analysis/reports/blind_rating_results.json`.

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
