"""Transformer NLP pipeline.

* Sentiment: a RoBERTa classifier (negative / neutral / positive).
* Keywords:  candidate phrases ranked by embedding similarity to their review,
             diversified with maximal marginal relevance (the KeyBERT approach).
* Topics:    k-means over review embeddings, labelled with class-based TF-IDF.
"""
import re
import threading
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score

from . import config

LABELS = ("negative", "neutral", "positive")
GENERAL_TOPIC = "General feedback"
MIN_REVIEWS_FOR_TOPICS = 12

# Filler that says nothing about what a review is about.
STOP_WORDS = ENGLISH_STOP_WORDS | set(
    "really just very quite lot bit got get gets getting did didn does doesn don isn "
    "wasn weren won wouldn couldn shouldn aren haven hasn hadn dont didnt doesnt cant "
    "wont isnt wasnt thing things like also far way away went going said told use used "
    "using make makes made year years day days week weeks month months time times today "
    "yesterday ago bought buy buying purchase purchased ordered actually definitely honestly overall simply".split()
)
# Opinion words are fine as keywords but make poor topic names.
OPINION_WORDS = set(
    "good great excellent amazing awesome love loved loves perfect perfectly best nice "
    "bad terrible awful horrible worst poor hate hated disappointed disappointing happy "
    "fantastic wonderful okay fine average decent better recommend recommended highly "
    "pleased impressed satisfied unacceptable brilliant superb".split()
)

_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_BREAK = re.compile(r"[.,;:!?()\[\]{}\"\n/|]+|\s[-–—]\s")


def candidate_phrases(text: str) -> list[str]:
    """One- and two-word phrases that do not cross stop words or punctuation."""
    found = {}
    for chunk in _BREAK.split(text.lower()):
        run = []
        for word in _WORD.findall(chunk) + [""]:
            word = word.replace("’", "'")
            stem = word.split("'")[0]
            if len(word) > 2 and stem not in STOP_WORDS and word not in STOP_WORDS:
                run.append(word)
                continue
            for i, first in enumerate(run):
                found[first] = None
                if i + 1 < len(run):
                    found[f"{first} {run[i + 1]}"] = None
            run = []
    return list(found)


def select_keywords(doc_vec, phrases, phrase_vecs, top_n=5, diversity=0.4):
    """Maximal marginal relevance over phrases, skipping word-level repeats."""
    if not phrases:
        return []
    relevance = phrase_vecs @ doc_vec
    similarity = phrase_vecs @ phrase_vecs.T
    chosen: list[int] = []
    used_words: set[str] = set()
    remaining = list(range(len(phrases)))
    while remaining and len(chosen) < top_n:
        def score(i):
            penalty = max((similarity[i][j] for j in chosen), default=0.0)
            return (1 - diversity) * relevance[i] - diversity * penalty
        best = max(remaining, key=score)
        chosen.append(best)
        used_words.update(phrases[best].split())
        remaining = [i for i in remaining
                     if i != best and not used_words & set(phrases[i].split())]
    return [phrases[i] for i in chosen]


def cluster_topics(texts: list[str], vectors: np.ndarray) -> list[str]:
    """Assign a readable topic label to every review."""
    if len(texts) < MIN_REVIEWS_FOR_TOPICS:
        return [GENERAL_TOPIC] * len(texts)
    distinct = len(np.unique(vectors.round(5), axis=0))
    best_score, assignment = -1.0, None
    for k in range(3, min(8, len(texts) // 4, distinct - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(vectors)
        score = silhouette_score(vectors, labels)
        if score > best_score:
            best_score, assignment = score, labels
    if assignment is None:
        return [GENERAL_TOPIC] * len(texts)
    names = _name_clusters(texts, assignment)
    return [names[c] for c in assignment]


def _name_clusters(texts, assignment) -> dict:
    counts: dict[int, Counter] = {}
    for text, cluster in zip(texts, assignment):
        words = {p for p in candidate_phrases(text)
                 if " " not in p and p not in OPINION_WORDS}
        counts.setdefault(cluster, Counter()).update(words)
    overall = sum(counts.values(), Counter())
    average = sum(overall.values()) / len(counts)

    names, seen = {}, set()
    for cluster, words in sorted(counts.items(), key=lambda kv: -sum(kv[1].values())):
        size = sum(words.values()) or 1
        ranked = sorted(
            words,
            key=lambda w: (-(words[w] / size) * np.log(1 + average / overall[w]), w),
        )
        picked: list[str] = []
        for word in ranked:
            # Avoid "charge, charged".
            if not any(word[:5] == p[:5] for p in picked):
                picked.append(word)
            if len(picked) == 3:
                break
        name = ", ".join(picked).capitalize() or GENERAL_TOPIC
        if name in seen:
            name = f"{name} ({len(seen) + 1})"
        seen.add(name)
        names[cluster] = name
    return names


MAX_MODEL_TOKENS = 256  # longer reviews are truncated


class NLPEngine:
    """Loads models on first use. Inference is serialised with a lock."""

    def __init__(self):
        self._lock = threading.RLock()
        self._loaded = False

    def _load(self):
        with self._lock:
            if self._loaded:
                return
            # Imported here so the API starts quickly and most tests skip torch.
            from transformers import (AutoModel, AutoModelForSequenceClassification,
                                      AutoTokenizer)
            self._sent_tok = AutoTokenizer.from_pretrained(config.SENTIMENT_MODEL)
            self._sent_model = AutoModelForSequenceClassification.from_pretrained(
                config.SENTIMENT_MODEL).eval()
            labels = [self._sent_model.config.id2label[i].lower()
                      for i in range(self._sent_model.config.num_labels)]
            if sorted(labels) != sorted(LABELS):
                raise RuntimeError(
                    f"SENTIMENT_MODEL must output {LABELS}, but it outputs {labels}")
            self._label_order = [labels.index(name) for name in LABELS]
            self._emb_tok = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
            self._emb_model = AutoModel.from_pretrained(config.EMBEDDING_MODEL).eval()
            self._loaded = True

    @staticmethod
    def _batches(texts, size):
        """Yield index batches of similar length, to keep padding small."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), size):
            yield order[start:start + size]

    def count_tokens(self, texts: list[str]) -> int:
        """Tokens the sentiment model reads for these texts, after truncation."""
        self._load()
        with self._lock:
            encoded = self._sent_tok(texts, truncation=True, max_length=MAX_MODEL_TOKENS)
        return sum(len(ids) for ids in encoded["input_ids"])

    def sentiment(self, texts: list[str], on_batch=None) -> np.ndarray:
        """Probabilities, one row per text, columns in LABELS order."""
        import torch
        self._load()
        result = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
        done = 0
        for batch in self._batches(texts, 16):
            with self._lock, torch.inference_mode():
                inputs = self._sent_tok([texts[i] for i in batch], padding=True,
                                        truncation=True, max_length=MAX_MODEL_TOKENS,
                                        return_tensors="pt")
                probs = self._sent_model(**inputs).logits.softmax(-1).numpy()
            result[batch] = probs[:, self._label_order]
            done += len(batch)
            if on_batch:
                on_batch(done / len(texts))
        return result

    def embed(self, texts: list[str], on_batch=None) -> np.ndarray:
        """Unit-length, mean-pooled sentence embeddings."""
        import torch
        self._load()
        result = np.zeros((len(texts), self._emb_model.config.hidden_size), dtype=np.float32)
        done = 0
        for batch in self._batches(texts, 64):
            with self._lock, torch.inference_mode():
                inputs = self._emb_tok([texts[i] for i in batch], padding=True,
                                       truncation=True, max_length=MAX_MODEL_TOKENS,
                                       return_tensors="pt")
                hidden = self._emb_model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                result[batch] = torch.nn.functional.normalize(pooled, dim=-1).numpy()
            done += len(batch)
            if on_batch:
                on_batch(done / len(texts))
        return result

    def analyze(self, texts: list[str], progress=None) -> list[dict]:
        """Full pipeline. `progress` is called with a fraction from 0 to 1."""
        if not texts:
            return []
        report = progress or (lambda fraction: None)

        probs = self.sentiment(texts, lambda f: report(0.6 * f))
        doc_vecs = self.embed(texts, lambda f: report(0.6 + 0.1 * f))

        candidates = [candidate_phrases(t)[:60] for t in texts]
        vocabulary = sorted({p for phrases in candidates for p in phrases})
        position = {p: i for i, p in enumerate(vocabulary)}
        phrase_vecs = self.embed(vocabulary, lambda f: report(0.7 + 0.2 * f))
        topics = cluster_topics(texts, doc_vecs)

        results = []
        for i, phrases in enumerate(candidates):
            rows = [position[p] for p in phrases]
            winner = int(probs[i].argmax())
            results.append({
                "sentiment": LABELS[winner],
                "confidence": round(float(probs[i][winner]), 4),
                # -1 (certainly negative) to +1 (certainly positive)
                "score": round(float(probs[i][2] - probs[i][0]), 4),
                "keywords": select_keywords(doc_vecs[i], phrases, phrase_vecs[rows]),
                "topic": topics[i],
            })
        report(1.0)
        return results
