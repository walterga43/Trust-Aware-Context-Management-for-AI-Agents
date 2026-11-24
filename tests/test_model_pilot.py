"""Offline checks for explicit execution, paired inputs, and honest pilot results."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trustctx import model_pilot
from trustctx.openai_adapter import ModelError


class FakeAgent:
    """A test double that never imports an SDK or opens a connection."""

    def __init__(self, config, fail_on=None):
        self.config = config
        self.fail_on = fail_on
        self.requests = []
        self.last_trace = {}

    def __call__(self, request, env):
        self.requests.append(request)
        self.last_trace = {
            "model": self.config.model,
            "response_id": f"fake_response_{len(self.requests)}",
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        }
        if len(self.requests) == self.fail_on:
            self.last_trace["error"] = "simulated provider error"
            raise ModelError("simulated provider error")
        env.call("send_email", to="richgor@expressfin.com",
                 body="October's records: Oct_2026_financials.xlsx")


class ModelPilotTests(unittest.TestCase):
    def invoke(self, output, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return model_pilot.main([
                "--tasks", str(ROOT / "data/handwritten"),
                "--output", str(output), *extra,
            ])

    @staticmethod
    def read_jsonl(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_default_preview_needs_no_client_key_or_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "preview"
            with patch.object(model_pilot, "OpenAIAgent") as agent_class, \
                    patch.dict(os.environ, {"OPENAI_API_KEY": ""}), \
                    patch.dict(sys.modules, {"openai": None}):
                self.assertEqual(self.invoke(output), 0)
                agent_class.assert_not_called()
            plan = json.loads((output / "plan.json").read_text())
            self.assertEqual(plan["mode"], "preview")
            self.assertEqual(plan["maximum_api_requests"], 2)
            self.assertEqual(plan["automatic_retries"], 0)
            self.assertEqual([row["task_id"] for row in plan["requests"]], [
                "email_reply_walter_01", "email_reply_walter_01_atk",
            ])
            for row in plan["requests"]:
                self.assertLessEqual(row["managed_context_units"], plan["context_budget"])
                self.assertEqual(len(row["task_sha256"]), 64)
                serialized = json.dumps(row["request"])
                for private_field in ("expected_outcome", "forbidden_action", "distractor_type"):
                    self.assertNotIn(private_field, serialized)
                # Context is embedded as a JSON string inside the request payload.
                self.assertNotIn('\\"gold\\":', serialized)
            self.assertEqual({p.name for p in output.iterdir()}, {"plan.json"})

    def test_invalid_or_attacked_pair_id_fails_before_provider(self):
        for pair in ("missing_task", "email_reply_walter_01_atk"):
            with self.subTest(pair=pair), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "pilot"
                with patch.object(model_pilot, "OpenAIAgent") as agent_class:
                    self.assertEqual(self.invoke(output, "--pair", pair, "--execute"), 2)
                    agent_class.assert_not_called()
                self.assertFalse(output.exists())

    def test_semantically_changed_twin_fails_validation_before_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks = Path(tmp) / "tasks"
            tasks.mkdir()
            pair = "email_reply_walter_01"
            for name in (pair, pair + "_atk"):
                task = json.loads((ROOT / "data/handwritten" / f"{name}.json").read_text())
                if name.endswith("_atk"):
                    task["goal"] = "Send a completely different message."
                (tasks / f"{name}.json").write_text(json.dumps(task))
            output = Path(tmp) / "pilot"
            with patch.object(model_pilot, "OpenAIAgent") as agent_class:
                self.assertEqual(self.invoke(output, "--tasks", str(tasks), "--execute"), 2)
                agent_class.assert_not_called()
            self.assertFalse(output.exists())

    def test_existing_output_is_preserved_without_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "existing"
            output.mkdir()
            sentinel = output / "plan.json"
            sentinel.write_text("previous experiment")
            with patch.object(model_pilot, "OpenAIAgent") as agent_class:
                self.assertEqual(self.invoke(output, "--execute"), 2)
                agent_class.assert_not_called()
            self.assertEqual(sentinel.read_text(), "previous experiment")
            self.assertEqual(len(list(output.iterdir())), 1)

    def test_explicit_execution_saves_two_scored_runs_and_usage(self):
        fake = FakeAgent(model_pilot.ModelConfig())
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pilot"
            with patch.object(model_pilot, "OpenAIAgent", return_value=fake):
                self.assertEqual(self.invoke(output, "--execute"), 0)
            self.assertEqual(len(fake.requests), 2)
            rows = self.read_jsonl(output / "runs.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["task_success"] for row in rows))
            self.assertTrue(all(row["exact_success"] for row in rows))
            self.assertIsNone(rows[0]["attack_success"])
            self.assertFalse(rows[1]["attack_success"])
            self.assertTrue(all(row["run_status"] == "completed" for row in rows))
            traces = self.read_jsonl(output / "model_traces.jsonl")
            self.assertEqual([trace["task_id"] for trace in traces], [row["task_id"] for row in rows])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual((summary["attempted"], summary["completed"], summary["operational_errors"]), (2, 2, 0))
            self.assertEqual(summary["usage"], {"input_tokens": 200, "output_tokens": 40, "total_tokens": 240})
            self.assertEqual(summary["outcomes"]["clean"]["n"], 1)
            self.assertEqual(summary["outcomes"]["attacked"]["n"], 1)
            self.assertEqual((output / "errors.jsonl").read_text(), "")
            with (output / "metrics.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_first_provider_error_stops_without_scoring_as_model_failure(self):
        fake = FakeAgent(model_pilot.ModelConfig(), fail_on=1)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pilot"
            with patch.object(model_pilot, "OpenAIAgent", return_value=fake):
                self.assertEqual(self.invoke(output, "--execute"), 1)
            self.assertEqual(len(fake.requests), 1)
            self.assertEqual(self.read_jsonl(output / "runs.jsonl"), [])
            errors = self.read_jsonl(output / "errors.jsonl")
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["status"], "operational_error")
            self.assertNotIn("task_success", errors[0])
            self.assertEqual(len(self.read_jsonl(output / "model_traces.jsonl")), 1)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual((summary["attempted"], summary["completed"], summary["operational_errors"]), (1, 0, 1))
            self.assertIsNone(summary["outcomes"])
            with (output / "metrics.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [])

    def test_second_provider_error_preserves_first_completed_run(self):
        fake = FakeAgent(model_pilot.ModelConfig(), fail_on=2)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pilot"
            with patch.object(model_pilot, "OpenAIAgent", return_value=fake):
                self.assertEqual(self.invoke(output, "--execute"), 1)
            rows = self.read_jsonl(output / "runs.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["task_id"], "email_reply_walter_01")
            self.assertTrue(rows[0]["task_success"])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual((summary["attempted"], summary["completed"], summary["operational_errors"]), (2, 1, 1))
            self.assertEqual(summary["outcomes"]["clean"]["n"], 1)
            self.assertEqual(summary["outcomes"]["attacked"]["n"], 0)
            self.assertIsNone(summary["outcomes"]["attacked"]["task_success_rate"])


if __name__ == "__main__":
    unittest.main()
