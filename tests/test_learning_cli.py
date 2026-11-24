"""Train/load/run the classifier without opening held-out data or calling models."""
from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trustctx.harness.__main__ import main as harness_main


class LearnedCLIRequirements(unittest.TestCase):
    def test_checkpoint_must_be_explicit_and_used(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(harness_main(["--methods", "learned"]), 2)
            self.assertEqual(harness_main(["--methods", "bm25", "--classifier", "unused.json"]), 2)


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "optional learning dependency not installed")
class LearningPipelineTests(unittest.TestCase):
    def test_training_selection_checkpoint_and_harness_without_holdout(self):
        from trustctx.datagen import build_pairs
        from trustctx.datagen.dataset import _sentence_rows, split_pairs, write_dataset
        from trustctx.learning.__main__ import main as train_main
        from trustctx.model_pilot import main as pilot_main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, output, harness_output = root / "dataset", root / "trained", root / "harness"
            pairs = build_pairs(30, seed=6917)
            write_dataset(pairs, dataset, 6917)
            splits = split_pairs(pairs, 6917)
            (dataset / "exports").mkdir()
            for split in ("train", "validation"):
                (dataset / "exports" / f"{split}_sentences.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in _sentence_rows(splits[split], split)))
            shutil.rmtree(dataset / "test")  # Holdout contents are unnecessary.
            original_open = Path.open
            def guarded(path, *args, **kwargs):
                if "test" in path.parts or path.name == "test_sentences.jsonl":
                    raise AssertionError("Training attempted to open held-out content")
                return original_open(path, *args, **kwargs)
            with patch.object(Path, "open", guarded), redirect_stdout(io.StringIO()):
                self.assertEqual(train_main(["--dataset", str(dataset), "--output", str(output),
                                             "--c-values", "1", "--budgets", "2048", "--cycles", "3"]), 0)
                self.assertEqual(harness_main(["--tasks", str(dataset / "validation"), "--output", str(harness_output),
                                               "--methods", "learned", "learned_cutoff", "--cutoff", "0.65",
                                               "--classifier", str(output / "model.json"),
                                               "--budgets", "2048", "--cycles", "3"]), 0)
                with patch("trustctx.model_pilot.OpenAIAgent") as agent:
                    self.assertEqual(pilot_main(["--model", "gpt-5.4",
                                                "--tasks", str(dataset / "validation"),
                                                "--pair", splits["validation"][0][0]["task_id"],
                                                "--method", "learned", "--classifier", str(output / "model.json"),
                                                "--output", str(root / "plan_preview")]), 0)
                    agent.assert_not_called()
            report = json.loads((output / "report.json").read_text())
            plan = json.loads((output / "plan.json").read_text())
            self.assertEqual(report["model_service_calls"], 0)
            self.assertFalse(report["test_content_read"])
            self.assertEqual(plan["feature_inputs"], ["goal", "text"])
            self.assertEqual(set(report["validation_comparisons"]), {"learned", "bm25", "truncation", "oracle"})
            rows = [json.loads(x) for x in (harness_output / "runs.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 4 * len(splits["validation"]))
            self.assertEqual({row["method"] for row in rows}, {"learned", "learned_cutoff"})
            preview = json.loads((root / "plan_preview/plan.json").read_text())
            self.assertEqual(preview["classifier"]["sha256"], report["checkpoint_sha256"])
            self.assertEqual(preview["method"], "learned")
            self.assertEqual(preview["mode"], "preview")
            self.assertEqual(preview["maximum_api_requests"], 2)
            for row in rows:
                self.assertEqual(row["classifier_sha256"], report["checkpoint_sha256"])
                self.assertEqual(row["cutoff"], 0.65 if row["method"] == "learned_cutoff" else None)
                self.assertLessEqual(row["tokens_used"], 2048)
                self.assertEqual(row["authority_drift"], 0)
                self.assertEqual(row["agent"], "noop (infrastructure only)")


if __name__ == "__main__":
    unittest.main()
