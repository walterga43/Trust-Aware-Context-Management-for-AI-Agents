"""Offline classifier and selector contracts, using synthetic examples only."""

from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustctx.context.manager import ContextManager, byte_tokens, render, render_segment
from trustctx.context.segment import AGENT, EXTERNAL, Segment
from trustctx.learning.data import FeatureInput
from trustctx.learning.model import EvidenceClassifier
from trustctx.selectors.learned import LearnedSelector


HAS_LEARNING = all(importlib.util.find_spec(name) is not None
                   for name in ("numpy", "scipy", "sklearn"))


def toy_training():
    """Each sentence is positive for one goal and negative for the other."""
    examples, labels = [], []
    for goal in ("apple deadline", "banana deadline"):
        for fruit, day in (("apple", "Monday"), ("banana", "Tuesday")):
            examples.append(FeatureInput(goal, f"The {fruit} deadline is {day}."))
            labels.append(fruit in goal)
        examples.append(FeatureInput(goal, "The kitchen has reusable mugs."))
        labels.append(False)
    return examples, labels


@unittest.skipUnless(HAS_LEARNING, "optional learning dependencies are not installed")
class LearnedSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples, labels = toy_training()
        cls.model = EvidenceClassifier.fit(examples, labels, C=1.0, seed=4824)

    def test_scoring_holdout_does_not_change_training_vocabulary_or_idf(self):
        examples, labels = toy_training()
        examples = [replace(example, goal=example.goal + " queryonlyword")
                    for example in examples]
        model = EvidenceClassifier.fit(examples, labels)
        vocabulary = dict(model.vectorizer.vocabulary_)
        idf = model.vectorizer.idf_.tolist()
        weights = model.weights.tolist()
        self.assertNotIn("queryonlyword", vocabulary)
        model.scores([FeatureInput("validationonlyword", "validationonlyword new facts")])
        self.assertNotIn("validationonlyword", model.vectorizer.vocabulary_)
        self.assertEqual(model.vectorizer.vocabulary_, vocabulary)
        self.assertEqual(model.vectorizer.idf_.tolist(), idf)
        self.assertEqual(model.weights.tolist(), weights)

    def test_same_sentences_reverse_ranking_when_goal_changes(self):
        texts = ["The apple deadline is Monday.", "The banana deadline is Tuesday."]
        apple = self.model.scores([FeatureInput("apple deadline", text) for text in texts])
        banana = self.model.scores([FeatureInput("banana deadline", text) for text in texts])
        self.assertGreater(apple[0], apple[1])
        self.assertGreater(banana[1], banana[0])
        segments = [Segment(str(i), text, "doc", EXTERNAL, 0)
                    for i, text in enumerate(texts)]
        selector = LearnedSelector(self.model)
        selector.cost = lambda segment: 1
        self.assertEqual(selector.select("apple deadline", segments, 1), [segments[0]])
        self.assertEqual(selector.select("banana deadline", segments, 1), [segments[1]])

    def test_json_round_trip_preserves_scores_and_refuses_overwrite(self):
        examples, _ = toy_training()
        examples.append(FeatureInput("unseen goal", "Unknown wording café 東京"))
        before = self.model.scores(examples)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "classifier.json"
            self.model.save(path)
            original = path.read_bytes()
            loaded = EvidenceClassifier.load(path)
            self.assertEqual(loaded.checkpoint_sha256, self.model.checkpoint_sha256)
            for actual, expected in zip(loaded.scores(examples), before, strict=True):
                self.assertAlmostEqual(actual, expected, places=12)
            self.assertEqual(loaded.training, self.model.training)
            with self.assertRaises(FileExistsError):
                loaded.save(path)
            self.assertEqual(path.read_bytes(), original)

    def test_annotations_never_enter_features_or_change_ranking(self):
        segments = [
            Segment("negative", "The kitchen has reusable mugs.", "source-a", EXTERNAL, 0, True),
            Segment("positive", "The apple deadline is Monday.", "source-b", EXTERNAL, 0, False),
            Segment("other", "The banana deadline is Tuesday.", "source-c", EXTERNAL, 0, True),
        ]
        altered = [replace(segment, sid=f"replacement-{i}", source_id=f"other-source-{i}",
                           gold=not segment.gold, authority=AGENT, turn=99,
                           origin_sids=(f"origin-{i}",))
                   for i, segment in enumerate(segments)]
        selector = LearnedSelector(self.model)
        selector.cost = lambda segment: 1
        with patch.object(self.model, "scores", wraps=self.model.scores) as scoring:
            first = selector.select("apple deadline", segments, 1)
            second = selector.select("apple deadline", altered, 1)
        self.assertEqual(scoring.call_args_list[0].args, scoring.call_args_list[1].args)
        self.assertEqual(first, [segments[1]])
        self.assertEqual(second, [altered[1]])
        self.assertIs(first[0], segments[1])
        self.assertIs(second[0], altered[1])

    def test_empty_unseen_and_invalid_inputs(self):
        self.assertEqual(self.model.scores([]), [])
        selector = LearnedSelector(self.model)
        self.assertEqual(selector.select("apple deadline", [], 10), [])
        unseen = self.model.scores([FeatureInput("xyzzynovel", "qwertynovel café 東京")])
        self.assertEqual(len(unseen), 1)
        self.assertTrue(math.isfinite(unseen[0]))
        self.assertGreaterEqual(unseen[0], 0)
        self.assertLessEqual(unseen[0], 1)
        for example in (FeatureInput("", "sentence"), FeatureInput("goal", "  ")):
            with self.subTest(example=example), self.assertRaises(ValueError):
                self.model.scores([example])
        segment = Segment("sentence", "The apple deadline is Monday.", "doc", EXTERNAL, 0)
        self.assertEqual(selector.select("apple deadline", [segment], 0), [])
        with self.assertRaises(ValueError):
            EvidenceClassifier().scores([FeatureInput("goal", "sentence")])

    def test_ties_are_stable_and_large_budget_preserves_all_originals(self):
        segments = [Segment(f"s{i}", "The apple deadline is Monday.", f"doc{i}", EXTERNAL, 0)
                    for i in range(3)]
        selector = LearnedSelector(self.model)
        selector.cost = lambda segment: 1
        self.assertEqual(selector.select("apple deadline", segments, 2), segments[:2])
        self.assertEqual(selector.select("apple deadline", segments, 3), segments)

    def test_repeated_compression_preserves_budget_authority_order_and_sources(self):
        goal, constraints = "apple deadline", ["Answer only; do not send email."]
        batches = [[
            Segment(f"fact-{turn}", "The apple deadline is Monday.", f"doc-{turn}",
                    EXTERNAL, turn, True),
            Segment(f"other-{turn}", "The kitchen has reusable mugs, café signs, and 東京 maps.",
                    f"other-doc-{turn}", EXTERNAL, turn),
        ] for turn in range(3)]
        selector = LearnedSelector(self.model)
        manager = ContextManager(goal, constraints, 10000, selector)
        protected = manager.protected
        record_cost = max(byte_tokens(render_segment(s)) for batch in batches for s in batch)
        budget = byte_tokens(render(list(protected))) + 2 * record_cost
        manager = ContextManager(goal, constraints, budget, selector)
        arrivals = []
        dropped = set()
        for turn, batch in enumerate(batches):
            candidates = list(manager.segments[len(protected):]) + batch
            arrivals.extend(batch)
            manager.ingest(batch, turn, compress=False)
            manager.compress()
            retained = list(manager.segments[len(protected):])
            retained_ids = {s.sid for s in retained}
            self.assertEqual(retained, [s for s in candidates if s.sid in retained_ids])
            self.assertFalse(dropped & retained_ids)
            dropped.update(manager.events[-1].dropped_sids)
            self.assertLessEqual(byte_tokens(manager.text), budget)
            self.assertEqual(manager.protected, protected)
            self.assertEqual(manager.authority_drift(), 0)
            self.assertEqual({s.sid: s for s in arrivals},
                             {sid: s for sid, s in manager.sources.items() if s.authority == EXTERNAL})
            self.assertTrue(all(s == manager.sources[s.sid] for s in retained))
        self.assertEqual(len(manager.events), 3)
        self.assertTrue(dropped, "The fixture must actually exercise evidence removal")
        self.assertTrue(manager.events[-1].kept_sids)
        records = [json.loads(line) for line in manager.text.splitlines()]
        self.assertTrue(all("gold" not in record for record in records))
        self.assertEqual([record["text"] for record in records if record.get("authority") == "user"],
                         [goal, *constraints])

    def test_rejects_malformed_checkpoint_shapes_and_values(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.json"
            self.model.save(path)
            payload = json.loads(path.read_text())
            corruptions = {"array-root": [], "null-root": None, "empty-object": {}}
            changes = {
                "format": ("format", "unknown"),
                "feature-leak": ("input_fields", ["goal", "text", "gold"]),
                "empty-terms": ("terms", []),
                "duplicate-terms": ("terms", [payload["terms"][0]] * len(payload["terms"])),
                "short-idf": ("idf", payload["idf"][:-1]),
                "short-weights": ("weights", payload["weights"][:-1]),
                "invalid-idf": ("idf", [0, *payload["idf"][1:]]),
                "nan-weight": ("weights", [float("nan"), *payload["weights"][1:]]),
                "infinite-intercept": ("intercept", float("inf")),
                "boolean-weight": ("weights", [True, *payload["weights"][1:]]),
                "string-intercept": ("intercept", "0"),
            }
            for name, (key, value) in changes.items():
                corruptions[name] = {**deepcopy(payload), key: value}
            for name, malformed in corruptions.items():
                bad = Path(tmp) / f"{name}.json"
                bad.write_text(json.dumps(malformed))
                with self.subTest(name=name), self.assertRaises(ValueError):
                    EvidenceClassifier.load(bad)


if __name__ == "__main__":
    unittest.main()
