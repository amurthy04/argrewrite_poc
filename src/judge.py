"""LLM-as-judge: predicts fidelity vectors for human essay revisions."""

from __future__ import annotations

import json
import re

import anthropic


JUDGE_SYSTEM_PROMPT = """\
You are an expert in computational linguistics and writing analysis. Your task is to predict \
four quantitative fidelity metrics that describe how a university student's argumentative essay \
will change after they revise it in response to expert feedback.

You will be given:
1. The student's original essay draft (D1)
2. The expert feedback the student received, telling them what to improve

From these inputs, predict the four metrics that would result from comparing D1 to the \
student's revised draft (D2). Reason about what a typical careful student would actually \
change in response to the specific feedback given.

## Metric Definitions

1. **embedding_distance**: Cosine distance between sentence-transformer embeddings \
(all-MiniLM-L6-v2) of the full text of D1 and D2. Defined as 1 - cosine_similarity. \
Bounded between 0 (identical texts) and 2 (maximally dissimilar). Measures how much \
the overall semantic meaning of the essay shifts. Two texts that say the same thing with \
different words will have a small distance; texts that make fundamentally different arguments \
will have a large distance.

2. **jsd**: Jensen-Shannon distance between unigram word frequency distributions of D1 and D2. \
This is the square root of the Jensen-Shannon divergence. Bounded between 0 (identical \
distributions) and approximately 0.83 (maximally different distributions, since ln(2) ≈ 0.83 \
for base-e). Measures how much the vocabulary usage changes between drafts. Adding new words, \
removing words, or shifting word frequencies all increase this value.

3. **pos_delta_sum**: Sum of absolute percent changes in part-of-speech tag relative frequencies \
between D1 and D2, computed over 9 Universal POS tags (ADJ, ADP, ADV, AUX, CCONJ, DET, NOUN, \
PRON, VERB). Each tag's delta is (freq_D2 - freq_D1) / freq_D1. The sum is over absolute values \
of these deltas. Unbounded non-negative. Measures how much the grammatical structure of the \
writing shifts — e.g., a revision that converts passive to active voice would shift AUX and VERB \
frequencies; one that adds more descriptive language would shift ADJ and ADV.

4. **emotion_delta_sum**: Sum of absolute percent changes in NRC emotion lexicon category \
densities between D1 and D2, computed over 10 categories (anger, anticipation, disgust, fear, \
joy, sadness, surprise, trust, positive, negative). Each category's delta is \
(density_D2 - density_D1) / density_D1, where density = count of emotion-words / total tokens. \
The sum is over absolute values. Unbounded non-negative. Measures how much the affective tone \
of the writing shifts between drafts.

## Your Task

Consider what changes the feedback would motivate (word-level edits, sentence restructuring, \
adding/removing paragraphs, changing argument structure, fixing grammar, etc.), how much text \
a typical student would actually change, and that students revise rather than rewrite from scratch.

CRITICAL: Respond with ONLY a JSON object. No reasoning, no explanation, no markdown fences. \
Your entire response must be parseable as JSON:
{"embedding_distance": <float>, "jsd": <float>, "pos_delta_sum": <float>, "emotion_delta_sum": <float>}
"""


def _build_user_prompt(d1_text: str, feedback_text: str) -> str:
    """Build the user prompt with the essay and expert feedback."""
    parts = []
    parts.append("## Expert Feedback Given to the Student")
    parts.append("(This is the instruction the student received before revising.)\n")
    parts.append(feedback_text)
    parts.append(f"\n## Original Essay Draft (D1)\n")
    parts.append(d1_text)
    parts.append(f"\n## Your Prediction")
    parts.append("Predict the four fidelity metrics for this student's revision (D2).")
    return "\n".join(parts)


def _parse_json_response(text: str) -> dict | None:
    """Robustly parse JSON from LLM response, handling code fences and extra text."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    return None


def query_judge(
    d1_text: str,
    feedback_text: str,
    client: anthropic.Anthropic,
    model: str = "claude-opus-4-6",
) -> dict | None:
    """Call the LLM judge to predict fidelity vector for a (D1, feedback) pair.

    Args:
        d1_text: Original essay text.
        feedback_text: Expert feedback the student received.
        client: Anthropic API client.
        model: Model to use for the judge.

    Returns:
        Dict with keys: embedding_distance, jsd, pos_delta_sum, emotion_delta_sum.
        Returns None if parsing fails.
    """
    user_prompt = _build_user_prompt(d1_text, feedback_text)

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    result = _parse_json_response(response.content[0].text)
    if result is None:
        return None

    expected_keys = ["embedding_distance", "jsd", "pos_delta_sum", "emotion_delta_sum"]
    for k in expected_keys:
        if k not in result:
            return None
        result[k] = float(result[k])

    return result
