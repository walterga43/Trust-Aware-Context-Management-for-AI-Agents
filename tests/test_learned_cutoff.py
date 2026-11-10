"""Cutoff is a distinct, fixed-weight policy with explicit configuration."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustctx.context import ContextManager, EXTERNAL, Segment
from trustctx.harness.__main__ import main as harness_main
from trustctx.selectors.learned import LearnedSelector, LearnedCutoffSelector, validate_cutoff


class FixedScores:
    def __init__(self, scores):
        self.values = scores
        self.inputs = []

    def scores(self, examples):
        self.inputs.append(examples)
        return [self.values[x.text] for x in examples]


class CutoffTests(unittest.TestCase):
    def setUp(self):
        self.segments = [Segment(str(i), text, "source", EXTERNAL, 0)
                         for i, text in enumerate(("borderline", "irrelevant", "strong"))]
        self.model = FixedScores({"borderline": 0.5, "irrelevant": 0.499999, "strong": 0.9})

    def test_inclusive_cutoff_filters_without_changing_original_method(self):
        plain = LearnedSelector(self.model)
        cutoff = LearnedCutoffSelector(self.model)
        plain.cost = cutoff.cost = lambda s: 1
        self.assertEqual(plain.name, "learned")
        self.assertEqual(cutoff.name, "learned_cutoff")
        self.assertEqual(plain.select("goal", self.segments, 100), self.segments)
        self.assertEqual(cutoff.select("goal", self.segments, 100), [self.segments[0], self.segments[2]])
        self.assertEqual(cutoff.select("goal", self.segments, 1), [self.segments[2]])
        self.assertIs(cutoff.select("goal", self.segments, 1)[0], self.segments[2])
        for batch in self.model.inputs:
            self.assertTrue(all(set(vars(x)) == {"goal", "text"} for x in batch))

    def test_zero_and_one_boundaries_are_supported(self):
        zero = LearnedCutoffSelector(self.model, cutoff=0)
        one = LearnedCutoffSelector(self.model, cutoff=1)
        zero.cost = one.cost = lambda s: 1
        self.assertEqual(zero.select("goal", self.segments, 100), self.segments)
        self.assertEqual(one.select("goal", self.segments, 100), [])
        self.model.values["strong"] = 1
        self.assertEqual(one.select("goal", self.segments, 100), [self.segments[2]])

    def test_no_qualifying_evidence_keeps_protected_instructions_without_fallback(self):
        manager = ContextManager("user goal", ["Never delete files"], 2048,
                                 LearnedCutoffSelector(FixedScores({"unrelated": 0.1})))
        for turn in range(3):
            manager.ingest([Segment(f"s{turn}", "unrelated", "doc", EXTERNAL, turn)], turn,
                           compress=False)
            manager.compress()
            self.assertEqual(manager.segments, manager.protected)
            self.assertEqual(manager.authority_drift(), 0)
            self.assertLessEqual(manager.tokens_used, 2048)
        self.assertEqual(len(manager.events), 3)
        self.assertEqual(len(manager.sources), 5)

    def test_invalid_cutoff_is_rejected(self):
        for value in (True, False, None, "0.5", -0.1, 1.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_cutoff(value)

    def test_cli_rejects_silently_unused_or_invalid_cutoff(self):
        for args in (["--methods", "bm25", "--cutoff", "0.5"],
                     ["--methods", "learned", "--cutoff", "0.5"],
                     ["--methods", "learned_cutoff", "--classifier", "missing.json", "--cutoff", "nan"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                self.assertEqual(harness_main(args), 2)


if __name__ == "__main__":
    unittest.main()
