"""Fidelity vector computation: semantic, lexical, POS, and affective shift metrics."""

from __future__ import annotations

import os
import re
import string
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.distance import jensenshannon

# ---------------------------------------------------------------------------
# Lazy-loaded singletons (initialized on first use, not at import time)
# ---------------------------------------------------------------------------
_nlp = None
_st_model = None
_nrc_lexicon: Optional[dict[str, set[str]]] = None

POS_TAGS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "NOUN", "PRON", "VERB"]
NRC_CATEGORIES = [
    "anger", "anticipation", "disgust", "fear", "joy",
    "sadness", "surprise", "trust", "positive", "negative",
]


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _get_st_model():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _st_model


def _get_nrc_lexicon() -> dict[str, set[str]]:
    """Load NRC Emotion Lexicon. Returns dict mapping word -> set of emotion categories."""
    global _nrc_lexicon
    if _nrc_lexicon is not None:
        return _nrc_lexicon

    lexicon: dict[str, set[str]] = {}
    # Look for the lexicon file in several locations
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "data", "nrc_lexicon.txt"),
        os.path.join(os.path.dirname(__file__), "..", "data", "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"),
    ]
    lex_path = None
    for c in candidates:
        if os.path.exists(c):
            lex_path = c
            break

    if lex_path is None:
        raise FileNotFoundError(
            "NRC lexicon not found. Place it at data/nrc_lexicon.txt. "
            "See README.md for download instructions."
        )

    with open(lex_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            word, category, flag = parts[0].lower(), parts[1].lower(), parts[2]
            if flag == "1":
                lexicon.setdefault(word, set()).add(category)

    _nrc_lexicon = lexicon
    return _nrc_lexicon


# ---------------------------------------------------------------------------
# Tokenizer helper
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.split()


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

def semantic_shift(d1: str, d2: str) -> float:
    """Cosine distance between sentence-transformer embeddings of d1 and d2."""
    model = _get_st_model()
    embs = model.encode([d1, d2], show_progress_bar=False)
    cos_sim = np.dot(embs[0], embs[1]) / (np.linalg.norm(embs[0]) * np.linalg.norm(embs[1]) + 1e-10)
    return float(1.0 - cos_sim)


def lexical_divergence(d1: str, d2: str) -> float:
    """Jensen-Shannon divergence between unigram frequency distributions."""
    tokens1 = _tokenize(d1)
    tokens2 = _tokenize(d2)

    if not tokens1 and not tokens2:
        return 0.0

    c1 = Counter(tokens1)
    c2 = Counter(tokens2)

    vocab = sorted(set(c1.keys()) | set(c2.keys()))
    n1 = sum(c1.values()) or 1
    n2 = sum(c2.values()) or 1

    p = np.array([c1.get(w, 0) / n1 for w in vocab])
    q = np.array([c2.get(w, 0) / n2 for w in vocab])

    return float(jensenshannon(p, q))  # scipy returns JSD distance (sqrt of divergence)


def pos_shift(d1: str, d2: str) -> dict:
    """POS tag distribution shift between d1 and d2.

    Returns dict with:
        - per-tag percent change (tag -> float)
        - pos_delta_sum: sum of absolute values
    """
    nlp = _get_nlp()
    doc1 = nlp(d1)
    doc2 = nlp(d2)

    def pos_freqs(doc) -> dict[str, float]:
        counts = Counter(tok.pos_ for tok in doc)
        total = sum(counts.values()) or 1
        return {tag: counts.get(tag, 0) / total for tag in POS_TAGS}

    f1 = pos_freqs(doc1)
    f2 = pos_freqs(doc2)

    deltas = {}
    for tag in POS_TAGS:
        if f1[tag] == 0:
            deltas[tag] = 0.0
        else:
            deltas[tag] = (f2[tag] - f1[tag]) / f1[tag]

    delta_sum = sum(abs(v) for v in deltas.values())
    return {"pos_deltas": deltas, "pos_delta_sum": delta_sum}


def emotion_shift(d1: str, d2: str) -> dict:
    """NRC emotion lexicon shift between d1 and d2.

    Returns dict with:
        - per-category percent change (category -> float)
        - emotion_delta_sum: sum of absolute values
    """
    nrc = _get_nrc_lexicon()
    tokens1 = _tokenize(d1)
    tokens2 = _tokenize(d2)

    def emotion_densities(tokens: list[str]) -> dict[str, float]:
        total = len(tokens) or 1
        counts = {cat: 0 for cat in NRC_CATEGORIES}
        for tok in tokens:
            if tok in nrc:
                for cat in nrc[tok]:
                    if cat in counts:
                        counts[cat] += 1
        return {cat: counts[cat] / total for cat in NRC_CATEGORIES}

    d1_dens = emotion_densities(tokens1)
    d2_dens = emotion_densities(tokens2)

    deltas = {}
    for cat in NRC_CATEGORIES:
        if d1_dens[cat] == 0:
            deltas[cat] = 0.0
        else:
            deltas[cat] = (d2_dens[cat] - d1_dens[cat]) / d1_dens[cat]

    delta_sum = sum(abs(v) for v in deltas.values())
    return {"emotion_deltas": deltas, "emotion_delta_sum": delta_sum}


# ---------------------------------------------------------------------------
# Combined vector
# ---------------------------------------------------------------------------

def compute_vector(d1: str, d2: str) -> dict:
    """Compute the full 4-component fidelity vector for a (D1, D2) pair.

    Returns flat dict with keys:
        embedding_distance, jsd, pos_delta_sum, emotion_delta_sum,
        pos_deltas (nested dict), emotion_deltas (nested dict)
    """
    sem = semantic_shift(d1, d2)
    lex = lexical_divergence(d1, d2)
    pos = pos_shift(d1, d2)
    emo = emotion_shift(d1, d2)

    return {
        "embedding_distance": sem,
        "jsd": lex,
        "pos_delta_sum": pos["pos_delta_sum"],
        "emotion_delta_sum": emo["emotion_delta_sum"],
        "pos_deltas": pos["pos_deltas"],
        "emotion_deltas": emo["emotion_deltas"],
    }
