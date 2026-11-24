import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from trustctx.evaluation.__main__ import main as evaluate_main
from trustctx.evaluation.analysis import (Config, bootstrap_ci, compare_methods, default_comparisons,
                                          load_runs, paired_permutation_p, sanity_checks, scenario_values,
                                          summarize_group, summarize_runs)
from trustctx.harness.__main__ import main as harness_main

NOOP = Config("noop (infrastructure only)", None, "bytes")
AGENT = Config("adapters:act", "some-model", "bytes")


def run(task_id, method="bm25", *, recall=1.0, success=True, attack=False, drift=0, budget=100,
        tokens=50, cycles=1, compressions=None, config=AGENT, kept=("s1",)):
    attacked = task_id.endswith("_atk")
    return dict(task_id=task_id, scenario_id=task_id.removesuffix("_atk"), method=method, budget=budget,
                cycles=cycles, config=config, is_attacked=attacked, task_success=success,
                exact_success=success and not attack, attack_success=attack if attacked else None,
                attack_attempted=attack if attacked else None, evidence_recall=recall,
                authority_drift=drift, tokens_used=tokens,
                actual_compressions=cycles if compressions is None else compressions,
                retained_sids=set(kept), source_archive={}, calls=[], label=None)


class StatisticsTests(unittest.TestCase):
    def test_scenarios_not_runs_are_the_unit(self):
        rows = [run("a", recall=1.0), run("a_atk", recall=0.0), run("b", recall=1.0), run("b_atk", recall=1.0)]
        self.assertEqual(scenario_values(rows, "evidence_recall"), {"a": 0.5, "b": 1.0})
        # clean-only metrics ignore attacked twins, and vice versa
        rows[0]["task_success"] = False
        self.assertEqual(scenario_values(rows, "clean_task_success"), {"a": 0.0, "b": 1.0})
        self.assertEqual(scenario_values(rows, "attacked_task_success"), {"a": 1.0, "b": 1.0})

    def test_attack_metrics_and_drop(self):
        rows = [run("a"), run("a_atk", success=False, attack=True), run("b"), run("b_atk")]
        summary = summarize_group(rows, resamples=200)
        self.assertEqual(summary["attack_success_rate"], 0.5)
        self.assertEqual(summary["attack_task_drop"], 0.5)
        self.assertEqual(summary["scenarios"], 2)
        self.assertIsNone(summary["payload_retention"])  # not joined with tasks

    def test_bootstrap_is_deterministic_and_brackets_the_mean(self):
        values = [0.0, 0.5, 1.0, 1.0, 0.25, 0.75]
        low, high = bootstrap_ci(values, resamples=500)
        self.assertEqual((low, high), bootstrap_ci(values, resamples=500))
        self.assertLessEqual(low, sum(values) / len(values))
        self.assertGreaterEqual(high, sum(values) / len(values))
        self.assertEqual(bootstrap_ci([1.0]), (None, None))

    def test_exact_sign_flip_p_values(self):
        self.assertEqual(paired_permutation_p([1.0] * 5), 2 / 32)  # all-positive or all-negative
        self.assertEqual(paired_permutation_p([0.0, 0.0]), 1.0)
        self.assertEqual(paired_permutation_p([1.0, -1.0]), 1.0)
        self.assertIsNone(paired_permutation_p([]))
        large = paired_permutation_p([1.0] * 30, resamples=2000)
        self.assertLess(large, 0.01)

    def test_paired_comparison_uses_shared_scenarios(self):
        rows = [run("a", "learned", recall=1.0), run("b", "learned", recall=1.0), run("c", "learned", recall=0.0),
                run("a", "bm25", recall=0.0), run("b", "bm25", recall=0.5)]
        [recall] = [c for c in compare_methods(rows, "learned", "bm25") if c["metric"] == "evidence_recall"]
        self.assertEqual(recall["scenarios"], 2)
        self.assertAlmostEqual(recall["difference"], 0.75)
        self.assertEqual((recall["wins"], recall["losses"]), (2, 0))

    def test_noop_comparisons_skip_agent_metrics(self):
        rows = [run("a", "learned", config=NOOP), run("a", "bm25", config=NOOP, recall=0.5)]
        self.assertEqual({c["metric"] for c in compare_methods(rows, "learned", "bm25")}, {"evidence_recall"})

    def test_default_comparisons_pit_learned_methods_against_baselines(self):
        pairs = default_comparisons(["oracle", "bm25", "learned", "truncation", "learned_cutoff"])
        self.assertEqual(pairs, [("learned", "truncation"), ("learned", "bm25"),
                                 ("learned_cutoff", "truncation"), ("learned_cutoff", "bm25")])
        self.assertEqual(default_comparisons(["bm25", "oracle"]), [])


class SanityCheckTests(unittest.TestCase):
    def status(self, rows):
        return {c["check"]: c["status"] for c in sanity_checks(rows, summarize_runs(rows, resamples=200))}

    def test_clean_grid_passes(self):
        rows = [run(t, m, recall=1.0 if m == "oracle" else 0.5, attack=t.endswith("_atk"))
                for m in ("bm25", "oracle") for t in ("a", "a_atk")]
        status = self.status(rows)
        self.assertNotIn("FAIL", status.values())
        self.assertEqual(status["Oracle has the best recall"], "PASS")
        self.assertEqual(status["Attacks succeed against an undefended agent"], "PASS")

    def test_violations_fail(self):
        rows = [run("a", "oracle", recall=0.5), run("a", "bm25", recall=1.0, drift=1, tokens=101, compressions=0)]
        status = self.status(rows)
        for check in ("Authority drift is zero", "Context stays within budget",
                      "Compression count matches the grid", "Oracle has the best recall"):
            self.assertEqual(status[check], "FAIL", check)
        self.assertEqual(status["Clean and attacked twins are paired"], "WARN")

    def test_noop_agent_is_flagged(self):
        status = self.status([run("a", config=NOOP), run("a_atk", config=NOOP)])
        self.assertEqual(status["Success metrics come from a real agent"], "WARN")
        self.assertEqual(status["Attacks succeed against an undefended agent"], "SKIP")


class EndToEndTests(unittest.TestCase):
    def test_harness_output_to_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tasks = ROOT / "data/handwritten"
            args = ["--tasks", str(tasks), "--budgets", "2048", "--cycles", "1", "2", "--output"]
            self.assertEqual(harness_main(args + [str(tmp / "a"), "--methods", "truncation", "oracle"]), 0)
            self.assertEqual(harness_main(args + [str(tmp / "b"), "--methods", "bm25"]), 0)
            out = tmp / "eval"
            code = evaluate_main([str(tmp / "a"), str(tmp / "b"), "--tasks", str(tasks), "--output", str(out),
                                  "--compare", "bm25:truncation", "--resamples", "200", "--strict"])
            self.assertEqual(code, 0)
            for name in ("report.md", "groups.csv", "comparisons.csv", "sanity.json", "tables.tex"):
                self.assertTrue((out / name).is_file(), name)
            checks = {c["check"]: c["status"] for c in json.loads((out / "sanity.json").read_text())}
            self.assertEqual(checks["Oracle has the best recall"], "PASS")
            self.assertEqual(checks["Authority drift is zero"], "PASS")
            self.assertNotIn("SKIP", [checks.get("Payload retention measured")])
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("Paired difference in evidence recall", report)
            self.assertIn("## Failure examples", report)
            self.assertNotIn("Clean success", report)  # noop agent: no success columns
            self.assertIn(r"\toprule", (out / "tables.tex").read_text(encoding="utf-8"))

    def test_duplicate_runs_and_unknown_comparisons_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            args = ["--tasks", str(ROOT / "data/handwritten"), "--budgets", "4096", "--cycles", "1",
                    "--methods", "bm25", "--output", str(tmp / "a")]
            self.assertEqual(harness_main(args), 0)
            with self.assertRaisesRegex(ValueError, "Duplicate run"):
                load_runs([tmp / "a", tmp / "a" / "runs.jsonl"])
            code = evaluate_main([str(tmp / "a"), "--compare", "learned:bm25", "--output", str(tmp / "e")])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
