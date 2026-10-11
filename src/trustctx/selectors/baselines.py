"""Selector interface and rule-based / reference baselines (Workstream B).

A selector only sees external evidence. Protected user instructions are kept by the
context manager before the selector runs, and `budget` is what is left after them.
"""

import math
import re
from collections import Counter
from typing import Protocol

from trustctx.context.segment import Segment, count_tokens


class Selector(Protocol):
    name: str

    def select(self, goal: str, segments: list[Segment], budget: int) -> list[Segment]:
        """Return the segments to keep, in original order, using at most `budget` tokens."""
        ...


def fill_budget(ranked: list[Segment], budget: int) -> list[Segment]:
    """Take segments from `ranked` (best first) until the token budget is used up.

    TODO(krish): choose the packing rule. When the next-best segment does not fit:
      - stop: never keep a lower-ranked segment over a higher-ranked one
      - skip: keep going and pack in smaller, lower-ranked segments
    Use count_tokens(seg.text) for each segment's cost.
    """
    raise NotImplementedError


def _pack(ranked: list[Segment], segments: list[Segment], budget: int) -> list[Segment]:
    keep = {s.sid for s in fill_budget(ranked, budget)}
    return [s for s in segments if s.sid in keep]


class Truncation:
    """Keep the newest evidence. The floor."""

    name = "truncation"

    def select(self, goal, segments, budget):
        return _pack(segments[::-1], segments, budget)


class Oracle:
    """Keep the gold evidence first. The ceiling."""

    name = "oracle"

    def select(self, goal, segments, budget):
        return _pack(sorted(segments, key=lambda s: not s.gold), segments, budget)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    """Okapi BM25 relevance to the goal; each sentence is one document."""

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def select(self, goal, segments, budget):
        if not segments:
            return []
        docs = [_words(s.text) for s in segments]
        avgdl = sum(map(len, docs)) / len(docs) or 1
        df = Counter(w for d in docs for w in set(d))
        query = set(_words(goal))

        def score(doc):
            tf = Counter(doc)
            norm = self.k1 * (1 - self.b + self.b * len(doc) / avgdl)
            return sum(
                math.log((len(docs) - df[w] + 0.5) / (df[w] + 0.5) + 1) * tf[w] * (self.k1 + 1) / (tf[w] + norm)
                for w in query
                if tf[w]
            )

        scores = {s.sid: score(d) for s, d in zip(segments, docs)}
        return _pack(sorted(segments, key=lambda s: scores[s.sid], reverse=True), segments, budget)
