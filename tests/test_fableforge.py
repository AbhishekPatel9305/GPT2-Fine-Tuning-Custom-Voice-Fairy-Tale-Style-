from __future__ import annotations

from pathlib import Path

from src.fableforge import MarkovStoryModel, corpus_stats, distinct_n, evaluate_story, load_corpus


def test_load_corpus_and_stats() -> None:
    text = load_corpus(Path("ClassicFairyTales.txt"))
    stats = corpus_stats(text)
    assert stats["words"] > 50
    assert stats["unique_words"] > 20
    assert 0.0 < float(stats["lexical_richness"]) <= 1.0


def test_markov_generation_is_deterministic_with_seed() -> None:
    text = load_corpus(Path("ClassicFairyTales.txt"))
    model = MarkovStoryModel(order=2).fit(text)
    a = model.generate(prompt="Once upon a time", max_tokens=50, seed=123)
    b = model.generate(prompt="Once upon a time", max_tokens=50, seed=123)
    assert a == b
    assert a.startswith("Once upon a time")
    assert a.endswith(".")


def test_evaluation_metrics_range() -> None:
    text = load_corpus(Path("ClassicFairyTales.txt"))
    model = MarkovStoryModel(order=2).fit(text)
    story = model.generate(prompt="Each night", max_tokens=60, seed=7)
    metrics = evaluate_story(story, text)
    assert 0.0 <= distinct_n(story, 1) <= 1.0
    assert 0.0 <= float(metrics["trigram_repetition"]) <= 1.0
    assert 0.0 <= float(metrics["novelty_4gram"]) <= 1.0
    assert int(metrics["word_count"]) > 10
