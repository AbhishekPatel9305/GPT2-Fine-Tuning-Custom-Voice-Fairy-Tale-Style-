from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path

WORD_RE = re.compile(r"[A-Za-z0-9'’-]+|[.,!?;:]")


def clean_corpus(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n{2,}", text)]
    return "\n\n".join(p for p in paragraphs if p)


def load_corpus(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")
    return clean_corpus(path.read_text(encoding="utf-8", errors="ignore"))


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


def detokenize(tokens: list[str]) -> str:
    if not tokens:
        return ""
    out: list[str] = []
    for tok in tokens:
        if tok in {".", ",", "!", "?", ";", ":"} and out:
            out[-1] = out[-1] + tok
        else:
            out.append(tok)
    text = " ".join(out)
    return re.sub(r"\s+", " ", text).strip()


def corpus_stats(text: str) -> dict[str, int | float | list[tuple[str, int]]]:
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    words = [t.lower() for t in tokenize(text) if re.match(r"[A-Za-z0-9]", t)]
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    vocab = set(words)
    top_words = Counter(w for w in words if len(w) > 3).most_common(12)
    return {
        "characters": len(text),
        "words": len(words),
        "unique_words": len(vocab),
        "paragraphs": len(paragraphs),
        "sentences": len(sentences),
        "lexical_richness": round(len(vocab) / max(len(words), 1), 3),
        "avg_sentence_words": round(len(words) / max(len(sentences), 1), 1),
        "top_words": top_words,
    }


class MarkovStoryModel:
    """Lightweight CPU-friendly n-gram baseline for instant zero-GPU story preview."""

    def __init__(self, order: int = 2) -> None:
        if order < 1 or order > 4:
            raise ValueError("order must be between 1 and 4.")
        self.order = order
        self.transitions: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.starts: list[tuple[str, ...]] = []

    def fit(self, text: str) -> "MarkovStoryModel":
        self.transitions.clear()
        self.starts.clear()
        for para in text.split("\n\n"):
            tokens = tokenize(para)
            if len(tokens) <= self.order:
                continue
            self.starts.append(tuple(tokens[: self.order]))
            for i in range(len(tokens) - self.order):
                state = tuple(tokens[i : i + self.order])
                self.transitions[state].append(tokens[i + self.order])
        return self

    def generate(
        self,
        prompt: str = "",
        max_tokens: int = 90,
        seed: int | None = None,
        temperature: float = 0.85,
        repetition_penalty: float = 1.15,
    ) -> str:
        if not self.starts:
            raise RuntimeError("Model has not been fitted on any corpus text.")
        rng = random.Random(seed)
        prompt_tokens = tokenize(prompt)

        if len(prompt_tokens) >= self.order:
            state = tuple(prompt_tokens[-self.order :])
            output = list(prompt_tokens)
            if state not in self.transitions:
                state = rng.choice(self.starts)
                output.extend(state)
        else:
            state = rng.choice(self.starts)
            output = list(prompt_tokens) + list(state)

        recent_counts: Counter[str] = Counter(t.lower() for t in output)
        for _ in range(max_tokens):
            candidates = self.transitions.get(state)
            if not candidates:
                state = rng.choice(self.starts)
                continue

            counts = Counter(candidates)
            choices = list(counts.keys())
            weights: list[float] = []
            temp = max(0.2, temperature)
            for tok in choices:
                base = float(counts[tok]) ** (1.0 / temp)
                penalty = repetition_penalty ** min(recent_counts.get(tok.lower(), 0), 4)
                weights.append(base / max(penalty, 1.0))

            next_tok = rng.choices(choices, weights=weights, k=1)[0]
            output.append(next_tok)
            recent_counts[next_tok.lower()] += 1
            state = tuple(output[-self.order :])

        story = detokenize(output)
        if story and story[-1] not in ".!?":
            story += "."
        return story
