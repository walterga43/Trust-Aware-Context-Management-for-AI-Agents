"""Learned evidence ranking behind the same extractive selector interface."""
from pathlib import Path

from trustctx.learning.data import FeatureInput
from trustctx.learning.model import EvidenceClassifier
from .baselines import _pack


class LearnedSelector:
    name = "learned"

    def __init__(self, classifier: EvidenceClassifier):
        self.classifier = classifier

    @classmethod
    def from_checkpoint(cls, path: Path):
        return cls(EvidenceClassifier.load(path))

    def select(self, goal, segments, budget):
        scores = self.classifier.scores([FeatureInput(goal=goal, text=s.text) for s in segments])
        ranked = sorted(zip(segments, scores), key=lambda item: item[1], reverse=True)
        return _pack([segment for segment, _ in ranked], segments, budget, getattr(self, "cost", None))
