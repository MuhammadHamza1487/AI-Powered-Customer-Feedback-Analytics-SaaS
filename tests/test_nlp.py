import numpy as np
import pytest

from feedback_analytics.nlp import (GENERAL_TOPIC, NLPEngine, candidate_phrases, cluster_topics,
                                    select_keywords)


def test_candidates_do_not_cross_stop_words_or_punctuation():
    phrases = candidate_phrases("The battery life is great, delivery was slow")
    assert "battery life" in phrases
    assert "great delivery" not in phrases and "the" not in phrases
    assert candidate_phrases("!!! 123") == []


def test_keywords_do_not_repeat_words():
    vecs = np.eye(3, dtype=np.float32)
    picked = select_keywords(np.array([1, .9, .5]), ["battery life", "battery", "screen"], vecs)
    assert picked == ["battery life", "screen"]


def test_topics_small_or_identical_input():
    assert cluster_topics(["a"] * 3, np.ones((3, 4))) == [GENERAL_TOPIC] * 3
    assert cluster_topics(["a"] * 20, np.ones((20, 4))) == [GENERAL_TOPIC] * 20


@pytest.mark.models
def test_real_models():
    engine = NLPEngine()
    progress = []
    results = engine.analyze(
        ["I love this phone, the camera quality is amazing!",
         "Terrible delivery, the parcel arrived broken and late.",
         "The box contains one cable.",
         "👍" + " word" * 2000], progress.append)
    assert [r["sentiment"] for r in results[:3]] == ["positive", "negative", "neutral"]
    assert any("camera" in k for k in results[0]["keywords"])
    assert any("delivery" in k or "parcel" in k for k in results[1]["keywords"])
    assert progress == sorted(progress) and progress[-1] == 1.0
    assert engine.count_tokens(["Hello"]) < engine.count_tokens(["Hello there, friend"])
    assert engine.count_tokens(["word " * 2000]) == 256  # truncated
    assert engine.analyze(["👍"])[0]["keywords"] == []  # no words at all
