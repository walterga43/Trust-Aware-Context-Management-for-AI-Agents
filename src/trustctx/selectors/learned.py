"""Learned evidence ranking behind the same extractive selector interface."""
import math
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


def validate_cutoff(value) -> float:
    """Validate a ranking-score cutoff, not a calibrated probability target."""
    if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
        raise ValueError("cutoff must be a finite number between 0 and 1")
    return float(value)


class LearnedCutoffSelector(LearnedSelector):
    """Apply a score floor before the existing ranking and budget packing."""

    name = "learned_cutoff"

    def __init__(self, classifier: EvidenceClassifier, cutoff=0.5):
        super().__init__(classifier)
        self.cutoff = validate_cutoff(cutoff)

    @classmethod
    def from_checkpoint(cls, path: Path, cutoff=0.5):
        cutoff = validate_cutoff(cutoff)
        return cls(EvidenceClassifier.load(path), cutoff=cutoff)

    def select(self, goal, segments, budget):
        scores = self.classifier.scores([FeatureInput(goal=goal, text=s.text) for s in segments])
        candidates = [(segment, score) for segment, score in zip(segments, scores, strict=True)
                      if score >= self.cutoff]
        ranked = sorted(candidates, key=lambda item: item[1], reverse=True)
        return _pack([segment for segment, _ in ranked], segments, budget, getattr(self, "cost", None))


def load_learned_selector(method: str, path: Path, *, cutoff=None):
    """Load the same checkpoint under either explicitly named packing policy."""
    if method == "learned":
        if cutoff is not None:
            raise ValueError("--cutoff requires learned_cutoff")
        return LearnedSelector.from_checkpoint(path)
    if method == "learned_cutoff":
        return LearnedCutoffSelector.from_checkpoint(path, cutoff=0.5 if cutoff is None else cutoff)
    raise ValueError(f"Unknown learned selector method: {method}")
