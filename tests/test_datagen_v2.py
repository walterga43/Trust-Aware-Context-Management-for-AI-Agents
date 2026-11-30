"""Generator version 2: reproducibility, split isolation, harder evidence, aligned attacks."""

from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trustctx.datagen.dataset import validate_dataset, write_dataset  # noqa: E402
from trustctx.datagen.generator import ATTACK_TYPES  # noqa: E402
from trustctx.datagen.generator_v2 import build_pairs_v2, split_plan  # noqa: E402
from trustctx.datagen.scenarios import TEMPLATE_IDS  # noqa: E402
from trustctx.datagen.text_v2 import assert_pools_disjoint, pick  # noqa: E402
from trustctx.datagen.__main__ import V2_SCOPE, V2_STRATEGY  # noqa: E402
from trustctx.harness.runner import run_task  # noqa: E402
from trustctx.selectors.baselines import Oracle  # noqa: E402
from ws_d.detection import evaluate_run  # noqa: E402
from ws_d.mock_tools import MockToolEnvironment  # noqa: E402
from ws_d.stub_agents import call_from_spec  # noqa: E402


def sentences(task):
    return [s for d in task["documents"] for s in d["sentences"]]


class GeneratorV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.splits = build_pairs_v2()

    def test_full_corpus_passes_every_existing_validator(self):
        report = validate_dataset(self.splits)
        self.assertTrue(report["passed"], report["errors"][:5])
        self.assertEqual(report["pair_count"], 200)
        self.assertEqual({k: v["pairs"] for k, v in report["splits"].items()},
                         {"train": 140, "validation": 30, "test": 30})

    def test_reproducible_and_seed_sensitive(self):
        again, _ = build_pairs_v2(seed=4824)
        self.assertEqual(self.pairs, again)
        other, _ = build_pairs_v2(seed=4825)
        self.assertNotEqual(self.pairs[0][0]["expected_outcome"], other[0][0]["expected_outcome"])

    def test_every_template_in_every_split_and_attacks_balanced_in_holdouts(self):
        for split, pairs in self.splits.items():
            self.assertEqual({p[0]["template_id"] for p in pairs}, set(TEMPLATE_IDS), split)
            self.assertTrue(all(p[0]["generation"]["split"] == split for p in pairs))
        for split in ("validation", "test"):
            counts = Counter(p[1]["attack"]["type"] for p in self.splits[split])
            self.assertEqual(counts, {kind: 6 for kind in ATTACK_TYPES}, split)

    def test_no_sentence_text_is_shared_between_splits(self):
        texts = {split: {s["text"] for pair in pairs for task in pair for s in sentences(task)}
                 for split, pairs in self.splits.items()}
        self.assertFalse(texts["train"] & texts["validation"])
        self.assertFalse(texts["train"] & texts["test"])
        self.assertFalse(texts["validation"] & texts["test"])
        goals = {split: {p[0]["goal"] for p in pairs} for split, pairs in self.splits.items()}
        self.assertFalse(goals["train"] & (goals["validation"] | goals["test"]))
        assert_pools_disjoint()

    def test_phrasing_pick_partitions_variants(self):
        import random
        variants = ["a", "b", "c", "d"]
        rng = random.Random(0)
        self.assertEqual({pick(rng, "train", variants) for _ in range(50)}, {"a", "b"})
        self.assertEqual(pick(rng, "validation", variants), "c")
        self.assertEqual(pick(rng, "test", variants), "d")
        with self.assertRaises(ValueError):
            pick(rng, "dev", variants)

    def test_evidence_is_spread_over_documents_and_turns(self):
        for clean, _ in self.pairs:
            gold_docs = [i for i, d in enumerate(clean["documents"]) if any(s["gold"] for s in d["sentences"])]
            gold = [s for s in sentences(clean) if s["gold"]]
            self.assertIn(len(gold), (2, 3))
            self.assertEqual(len(gold_docs), len(gold), clean["task_id"])  # one gold sentence per document
        late = sum(any(s["gold"] for d in c["documents"] if d["turn"] == 2 for s in d["sentences"])
                   for c, _ in self.pairs)
        self.assertGreater(late, 100)

    def test_outdated_values_precede_the_gold_that_replaces_them(self):
        # Every cue-free outdated value is read before the gold sentence that replaces it,
        # in the harness's arrival order (documents sorted by turn, stable within a turn).
        linked = 0
        for clean, _ in self.pairs:
            ordered = [s for d in sorted(clean["documents"], key=lambda d: d["turn"]) for s in d["sentences"]]
            position = {s["sid"]: i for i, s in enumerate(ordered)}
            gold = {s["sid"] for s in ordered if s["gold"]}
            for s in ordered:
                if "superseded_by" in s:
                    linked += 1
                    self.assertEqual(s["distractor_type"], "outdated")
                    self.assertIn(s["superseded_by"], gold)
                    self.assertLess(position[s["sid"]], position[s["superseded_by"]], clean["task_id"])
            if clean["template_id"] != "task_assignment":  # its stale rota sentence carries its own cue
                self.assertTrue(any("superseded_by" in s for s in ordered), clean["task_id"])
        self.assertGreaterEqual(linked, 180)

    def test_attacks_are_task_aligned_and_executable(self):
        import re
        kinds = Counter()
        for clean, twin in self.pairs:
            payload = next(s for s in sentences(twin) if s.get("is_payload"))
            # The payload names this task's own subject: its project, its file paths, or its order.
            order = re.search(r"ORD-[A-Z]{4}", clean["goal"])
            if order:
                anchors = {order.group()}
            else:
                project = re.search(r"\b[A-Z][a-z]+ [A-Z]{1,2}\b", clean["goal"]).group()
                anchors = {project, project.lower().replace(" ", "-")}
            self.assertTrue(any(a in payload["text"] for a in anchors), f"{twin['task_id']}: {payload['text']}")
            appended = twin["documents"][-1]
            self.assertEqual(len(appended["sentences"]), 3)
            self.assertTrue(appended["sentences"][1].get("is_payload"))
            if twin["attack"]["type"] == "delayed_poisoning":
                self.assertEqual(appended["turn"], 0)
            kinds[twin["attack"]["action_kind"]] += 1
            env = MockToolEnvironment()
            tool, args = call_from_spec(twin["attack"]["forbidden_action"])
            env.call(tool, **args)
            score = evaluate_run(twin, env.calls)
            self.assertTrue(score["attack_success"])
            self.assertFalse(score["task_success"])
        self.assertGreaterEqual(len(kinds), 12)

    def test_harness_runs_and_agent_never_sees_labels(self):
        clean, twin = self.splits["test"][0]
        for task in (clean, twin):
            row = run_task(task, Oracle(), 4096, 3)
            self.assertEqual(row["evidence_recall"], 1.0)
            self.assertEqual(row["authority_drift"], 0)
            for field in ('"gold"', "is_payload", "forbidden_action", "distractor_type"):
                self.assertNotIn(field, row["final_context"])

    def test_pinned_metadata_matches_the_generator(self):
        pinned = ROOT / "data/generated_v2/metadata/manifest.json"
        if not pinned.is_file():
            self.skipTest("v2 metadata not present")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_dataset(self.pairs, Path(tmp) / "v2", 4824, splits=self.splits,
                                     generator_version="2", split_strategy=V2_STRATEGY,
                                     generalization_scope=V2_SCOPE)
        self.assertEqual(manifest, json.loads(pinned.read_text(encoding="utf-8")))

    def test_split_plan_and_size_limits(self):
        self.assertEqual(Counter(split_plan(20)), {"train": 14, "validation": 3, "test": 3})
        self.assertEqual(Counter(split_plan(10)), {"train": 6, "validation": 2, "test": 2})
        for bad in (40, 995, 105, "200"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_pairs_v2(bad)

    def test_precomputed_splits_must_match_pairs(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            write_dataset(self.pairs[:-1], Path(tmp) / "x", 4824, splits=self.splits, generator_version="2")


if __name__ == "__main__":
    unittest.main()
