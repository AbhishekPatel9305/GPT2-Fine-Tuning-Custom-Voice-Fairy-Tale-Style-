from __future__ import annotations

import re
from collections import Counter

from .corpus import tokenize


def distinct_n(text: str, n: int) -> float:
    tokens = [t.lower() for t in tokenize(text) if re.match(r"[A-Za-z0-9]", t)]
    if len(tokens) < n or n <= 0:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return round(len(set(ngrams)) / len(ngrams), 4)


def repetition_rate(text: str, n: int = 3) -> float:
    tokens = [t.lower() for t in tokenize(text) if re.match(r"[A-Za-z0-9]", t)]
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return round(repeated / len(ngrams), 4)


def corpus_novelty(generated_text: str, corpus_text: str, n: int = 4) -> float:
    """Fraction of generated n-grams that do NOT appear verbatim in the training corpus."""
    gen_tokens = [t.lower() for t in tokenize(generated_text) if re.match(r"[A-Za-z0-9]", t)]
    corp_tokens = [t.lower() for t in tokenize(corpus_text) if re.match(r"[A-Za-z0-9]", t)]
    if len(gen_tokens) < n:
        return 1.0
    corp_set = {tuple(corp_tokens[i : i + n]) for i in range(len(corp_tokens) - n + 1)}
    gen_ngrams = [tuple(gen_tokens[i : i + n]) for i in range(len(gen_tokens) - n + 1)]
    novel = sum(1 for ng in gen_ngrams if ng not in corp_set)
    return round(novel / len(gen_ngrams), 4)


def evaluate_story(generated_text: str, corpus_text: str) -> dict[str, float | int]:
    words = [t for t in tokenize(generated_text) if re.match(r"[A-Za-z0-9]", t)]
    sentences = [s for s in re.split(r"[.!?]+", generated_text) if s.strip()]
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "distinct_1": distinct_n(generated_text, 1),
        "distinct_2": distinct_n(generated_text, 2),
        "distinct_3": distinct_n(generated_text, 3),
        "trigram_repetition": repetition_rate(generated_text, 3),
        "novelty_4gram": corpus_novelty(generated_text, corpus_text, 4),
    }
