"""Goal-conditioned TF-IDF logistic classifier with a plain JSON checkpoint.

Only goal and sentence text enter the feature encoder. Training annotations,
identifiers, provenance, positions, and split membership are never features.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import warnings

from .data import FeatureInput

FORMAT = "trustctx-evidence-logistic-v1"
VECTORIZER = dict(ngram_range=(1, 2), min_df=2, max_features=20000,
                  sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
SCALARS = ("query_coverage", "token_jaccard", "tfidf_cosine", "log_sentence_length")


def _dependencies():
    try:
        import numpy as np
        from scipy import sparse
        from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
    except ImportError as exc:
        raise ValueError("Install classifier dependencies with: pip install -e '.[learning]'") from exc
    return np, sparse, TfidfVectorizer, ENGLISH_STOP_WORDS


class EvidenceClassifier:
    """Balanced L2 logistic regression used as a ranking score, not a calibrated probability."""

    def __init__(self):
        self.vectorizer = None
        self.weights = None
        self.intercept = None
        self.training = {}
        self.checkpoint_sha256 = None

    def _matrix(self, examples: list[FeatureInput]):
        np, sparse, _, stopwords = _dependencies()
        if any(not isinstance(x, FeatureInput) or not x.goal.strip() or not x.text.strip()
               for x in examples):
            raise ValueError("Classifier inputs must contain only nonempty goal and sentence text")
        sentences = self.vectorizer.transform([x.text for x in examples])
        goals = self.vectorizer.transform([x.goal for x in examples])
        shared = sentences.multiply(goals)
        scalars = []
        for i, example in enumerate(examples):
            query = set(re.findall(r"\w+", example.goal.lower())) - stopwords
            words = set(re.findall(r"\w+", example.text.lower())) - stopwords
            overlap = len(query & words)
            scalars.append([overlap / max(1, len(query)),
                            overlap / max(1, len(query | words)),
                            float(shared.getrow(i).sum()),
                            math.log1p(len(re.findall(r"\w+", example.text))) / 10])
        return sparse.hstack([sentences, shared, sparse.csr_matrix(np.asarray(scalars))], format="csr")

    @classmethod
    def fit(cls, examples: list[FeatureInput], labels: list[bool], *, C=1.0, seed=4824):
        np, _, TfidfVectorizer, _ = _dependencies()
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        if len(examples) != len(labels) or not examples or set(labels) != {False, True}:
            raise ValueError("Training needs aligned examples and both label classes")
        if any(type(y) is not bool for y in labels) or not math.isfinite(C) or C <= 0:
            raise ValueError("Labels must be booleans and C must be positive and finite")
        model = cls()
        model.vectorizer = TfidfVectorizer(**VECTORIZER)
        # Fit vocabulary and IDF on training sentence text only, before validation.
        model.vectorizer.fit([x.text for x in examples])
        matrix = model._matrix(examples)
        learner = LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                                     random_state=seed, max_iter=2000, tol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                learner.fit(matrix, np.asarray(labels, dtype=int))
            except ConvergenceWarning as exc:
                raise ValueError("Classifier training did not converge") from exc
        model.weights = learner.coef_[0].copy()
        model.intercept = float(learner.intercept_[0])
        model.training = dict(C=float(C), seed=seed, solver="liblinear", class_weight="balanced",
                              max_iter=2000, tol=1e-6, iterations=int(learner.n_iter_[0]),
                              examples=len(examples), positives=sum(labels))
        return model

    def scores(self, examples: list[FeatureInput]) -> list[float]:
        if self.weights is None or self.vectorizer is None:
            raise ValueError("Classifier has not been trained or loaded")
        if not examples:
            return []
        np, _, _, _ = _dependencies()
        logits = np.asarray(self._matrix(examples) @ self.weights).reshape(-1) + self.intercept
        # Numerically stable sigmoid; monotone scores preserve the logistic ranking.
        return [float(1 / (1 + math.exp(-min(700, max(-700, float(z)))))) for z in logits]

    def save(self, path: Path):
        if self.weights is None:
            raise ValueError("Cannot save an untrained classifier")
        terms = self.vectorizer.get_feature_names_out().tolist()
        payload = dict(format=FORMAT, input_fields=["goal", "text"], scalar_features=list(SCALARS),
                       vectorizer={**VECTORIZER, "ngram_range": [1, 2]}, terms=terms,
                       idf=self.vectorizer.idf_.tolist(), weights=self.weights.tolist(),
                       intercept=self.intercept, training=self.training)
        encoded = (json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
        with Path(path).open("xb") as stream:
            stream.write(encoded)
        self.checkpoint_sha256 = hashlib.sha256(encoded).hexdigest()

    @classmethod
    def load(cls, path: Path):
        np, _, TfidfVectorizer, _ = _dependencies()
        encoded = Path(path).read_bytes()
        payload = json.loads(encoded)
        if (not isinstance(payload, dict) or payload.get("format") != FORMAT or payload.get("input_fields") != ["goal", "text"]
                or payload.get("scalar_features") != list(SCALARS)
                or payload.get("vectorizer") != {**VECTORIZER, "ngram_range": [1, 2]}):
            raise ValueError("Unsupported classifier checkpoint format or feature definition")
        terms, idf, weights = (payload.get(k) for k in ("terms", "idf", "weights"))
        if (not isinstance(terms, list) or not terms or len(terms) > VECTORIZER["max_features"]
                or any(not isinstance(t, str) or not t for t in terms)
                or len(set(terms)) != len(terms) or not isinstance(idf, list)
                or len(idf) != len(terms) or not isinstance(weights, list)
                or len(weights) != 2 * len(terms) + len(SCALARS)):
            raise ValueError("Invalid classifier checkpoint dimensions")
        numbers = [*idf, *weights, payload.get("intercept")]
        if (any(type(x) not in (int, float) or not math.isfinite(x) for x in numbers)
                or any(x < 1 for x in idf)):
            raise ValueError("Invalid classifier checkpoint values")
        model = cls()
        model.vectorizer = TfidfVectorizer(**VECTORIZER, vocabulary={t: i for i, t in enumerate(terms)})
        model.vectorizer.idf_ = np.asarray(idf)
        model.weights = np.asarray(weights)
        model.intercept = float(payload["intercept"])
        model.training = payload.get("training", {})
        model.checkpoint_sha256 = hashlib.sha256(encoded).hexdigest()
        return model
