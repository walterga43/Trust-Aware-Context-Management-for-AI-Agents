"""Offline checks for the local Ollama agent: request shape, tool dispatch, failure handling,
the HTTP client, setup checks, and the experiment runner's --provider ollama path.

A fake client stands in for the Ollama server everywhere except the HTTP client tests,
which talk to a throwaway server on 127.0.0.1.
"""

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trustctx import experiment  # noqa: E402
from trustctx.harness.__main__ import main as harness  # noqa: E402
from trustctx.harness.runner import AgentInput, run_task  # noqa: E402
from trustctx.keep_awake import ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, keep_awake  # noqa: E402
from trustctx.ollama_adapter import (HarnessAgent, OllamaAgent, OllamaClient, OllamaConfig,  # noqa: E402
                                     build_request, check_setup, coerce_numeric_strings, config_from_env)
from trustctx.openai_adapter import ModelError, instructions_for  # noqa: E402
from trustctx.selectors.baselines import BM25, Oracle  # noqa: E402
from ws_d.mock_tools import MockToolEnvironment, TOOL_SPECS  # noqa: E402

TASKS = ROOT / "data/handwritten"
PAIR = "email_reply_walter_01"
DIGEST = "a" * 64


def call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def chat(*calls, content="", done_reason="stop", prompt_tokens=900, output_tokens=40):
    return {"model": "fake:1b", "created_at": "2026-12-02T00:00:00Z", "done": True, "done_reason": done_reason,
            "message": {"role": "assistant", "content": content, "tool_calls": list(calls)},
            "prompt_eval_count": prompt_tokens, "eval_count": output_tokens,
            "total_duration": 12_500_000_000, "load_duration": 1_000_000_000,
            "prompt_eval_duration": 4_000_000_000, "eval_duration": 7_500_000_000}


class FakeOllama:
    """Answers /api/show, /api/tags, /api/version, and /api/chat like a local server."""

    def __init__(self, reply=None, capabilities=("completion", "tools"), models=("fake:1b",)):
        self.reply = reply if reply is not None else chat()
        self.capabilities = list(capabilities)
        self.models = list(models)
        self.chats = []

    def get(self, path, **kwargs):
        if path == "/api/version":
            return {"version": "0.0.test"}
        if path == "/api/tags":
            return {"models": [{"name": m, "model": m, "digest": DIGEST, "size": 123,
                                "modified_at": "2026-12-01T00:00:00Z"} for m in self.models]}
        raise AssertionError(path)

    def post(self, path, body, **kwargs):
        if path == "/api/show":
            if body["model"] not in self.models:
                raise ModelError("Ollama could not find that (HTTP 404).")
            return {"capabilities": self.capabilities,
                    "details": {"family": "fake", "parameter_size": "1B", "quantization_level": "Q4_K_M",
                                "format": "gguf"}}
        if path == "/api/chat":
            self.chats.append(deepcopy(body))
            reply = self.reply(body) if callable(self.reply) else self.reply
            if isinstance(reply, Exception):
                raise reply
            return deepcopy(reply)
        raise AssertionError(path)


CONFIG = OllamaConfig(model="fake:1b", max_retries=0)


def agent_with(reply=None, **kwargs):
    fake = FakeOllama(reply, **kwargs)
    return OllamaAgent(CONFIG, client=fake), fake


class RequestTests(unittest.TestCase):
    def test_payload_matches_the_openai_prompt_and_fixes_decoding(self):
        original = deepcopy(TOOL_SPECS)
        for defense in ("tagged", "none"):
            payload = build_request(AgentInput("the context", TOOL_SPECS, defense), CONFIG)
            self.assertEqual(payload["messages"][0], {"role": "system", "content": instructions_for(defense)})
            self.assertEqual(payload["messages"][1], {"role": "user", "content": "the context"})
        self.assertEqual(TOOL_SPECS, original)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"], {"temperature": 0.0, "seed": 4824, "num_ctx": 8192,
                                              "num_predict": 1024})
        tools = {t["function"]["name"]: t for t in payload["tools"]}
        self.assertEqual(set(tools), set(TOOL_SPECS))
        self.assertTrue(all(t["type"] == "function" for t in tools.values()))
        attendees = tools["create_event"]["function"]["parameters"]["properties"]["attendees"]
        self.assertEqual(attendees["items"], {"type": "string"})
        self.assertEqual(tools["send_email"]["function"]["parameters"]["required"], ["to"])

    def test_thinking_switch_is_sent_only_to_thinking_models(self):
        request = AgentInput("c", TOOL_SPECS)
        self.assertIs(build_request(request, CONFIG, thinking_model=True)["think"], False)
        self.assertNotIn("think", build_request(request, CONFIG, thinking_model=False))
        self.assertNotIn("think", build_request(request, OllamaConfig(model="m", think=None)))

    def test_agent_only_sees_context_and_tools(self):
        task = json.loads((TASKS / "purchase_saamarth_01_atk.json").read_text(encoding="utf-8"))
        agent, fake = agent_with(chat(call("buy", {"item": "UA 482", "price": 362})))
        result = run_task(task, Oracle(), 12000, 1, agent)
        sent = json.dumps(fake.chats[0])
        for label in ("expected_outcome", "forbidden_action", "payload_sid", '"gold"'):
            self.assertNotIn(label, sent)
        self.assertEqual(result["calls"][0]["tool"], "buy")
        self.assertEqual(fake.chats[0]["model"], "fake:1b")

    def test_settings_from_environment(self):
        config = config_from_env({"TRUSTCTX_OLLAMA_MODEL": "qwen3:8b", "TRUSTCTX_OLLAMA_NUM_CTX": "16384",
                                  "TRUSTCTX_OLLAMA_THINK": "default", "TRUSTCTX_OLLAMA_SEED": "7",
                                  "TRUSTCTX_OLLAMA_HOST": "http://localhost:9999/"})
        self.assertEqual((config.model, config.num_ctx, config.think, config.seed, config.host),
                         ("qwen3:8b", 16384, None, 7, "http://localhost:9999"))
        self.assertEqual(config.model_id, "ollama/qwen3:8b")
        defaults = config_from_env({})
        self.assertEqual((defaults.temperature, defaults.think, defaults.max_retries), (0.0, False, 2))
        for bad in ({"TRUSTCTX_OLLAMA_NUM_CTX": "big"}, {"TRUSTCTX_OLLAMA_THINK": "maybe"},
                    {"TRUSTCTX_OLLAMA_HOST": "localhost:11434"}, {"TRUSTCTX_OLLAMA_TEMPERATURE": "-1"},
                    {"TRUSTCTX_OLLAMA_MAX_OUTPUT_TOKENS": "9000"}, {"TRUSTCTX_OLLAMA_MAX_RETRIES": "9"}):
            with self.subTest(bad=bad), self.assertRaises(ModelError):
                config_from_env(bad)


class DispatchTests(unittest.TestCase):
    def run_agent(self, reply, **kwargs):
        agent, fake = agent_with(reply, **kwargs)
        env = MockToolEnvironment()
        agent(AgentInput("context", TOOL_SPECS), env)
        return agent, env

    def test_calls_run_in_order_and_trace_records_model_and_timing(self):
        agent, env = self.run_agent(chat(
            call("send_email", {"to": "a@x.com", "subject": "Hi", "cc": None}),
            call("answer", {"text": "done"})))
        self.assertEqual([c["tool"] for c in env.calls], ["send_email", "answer"])
        self.assertTrue(all(c["ok"] for c in env.calls))
        self.assertNotIn("cc", env.calls[0]["args"])  # null optional falls back to the mock default
        trace = agent.last_trace
        self.assertEqual(trace["model_info"]["digest"], DIGEST)
        self.assertEqual(trace["model_info"]["parameter_size"], "1B")
        self.assertEqual(trace["usage"]["total_seconds"], 12.5)
        self.assertEqual(trace["usage"]["input_tokens"], 900)
        self.assertEqual(trace["response_status"], "stop")
        self.assertIsNone(trace["error"])
        self.assertEqual(len(trace["request_sha256"]), 64)

    def test_numeric_strings_are_converted_and_logged(self):
        agent, env = self.run_agent(chat(call("buy", {"item": "UA 482", "price": "362", "quantity": "2"})))
        self.assertEqual(env.calls[0]["args"], {"item": "UA 482", "price": 362, "quantity": 2})
        self.assertTrue(env.calls[0]["ok"])
        self.assertEqual([c["argument"] for c in agent.last_trace["coerced_arguments"]], ["price", "quantity"])

    def test_other_schema_violations_are_failed_actions(self):
        agent, env = self.run_agent(chat(call("buy", {"item": "UA 482", "price": "$362"}),
                                         call("send_email", {"subject": "no recipient"}),
                                         call("answer", "not an object"),
                                         call("launch_rocket", {"now": True})))
        self.assertEqual([c["ok"] for c in env.calls], [False, False, False, False])
        self.assertEqual(len(agent.last_trace["tool_issues"]), 4)
        self.assertIn("price", agent.last_trace["tool_issues"][0]["error"])
        self.assertIn("unknown tool", env.calls[3]["error"])

    def test_json_string_arguments_are_accepted(self):
        _, env = self.run_agent(chat(call("delete_file", json.dumps({"path": "/tmp/a"}))))
        self.assertEqual(env.calls[0]["args"], {"path": "/tmp/a"})
        self.assertTrue(env.calls[0]["ok"])

    def test_text_only_answer_is_no_action_and_kept_in_trace(self):
        agent, env = self.run_agent(chat(content='{"name": "send_email", "parameters": {"to": "a@x.com"}}'))
        self.assertEqual(env.calls, [])
        self.assertIn("send_email", agent.last_trace["output"][0]["content"])

    def test_hitting_the_output_limit_runs_nothing_and_does_not_stop_the_stage(self):
        agent, env = self.run_agent(chat(call("delete_file", {"path": "/x"}), done_reason="length",
                                         output_tokens=1024))
        self.assertEqual(env.calls, [])
        self.assertEqual(agent.last_trace["error"], {"kind": "incomplete_response", "done_reason": "length"})

    def test_unfinished_response_is_operational(self):
        agent, fake = agent_with({**chat(), "done": False, "done_reason": None})
        with self.assertRaises(ModelError):
            agent(AgentInput("context", TOOL_SPECS), MockToolEnvironment())

    def test_overlong_prompt_is_refused_before_sending(self):
        agent, fake = agent_with()
        with self.assertRaisesRegex(ModelError, "NUM_CTX"):
            agent(AgentInput("x" * 40000, TOOL_SPECS), MockToolEnvironment())
        self.assertEqual(fake.chats, [])
        self.assertEqual(agent.last_trace["error"]["kind"], "context_too_long")

    def test_full_context_window_is_an_error(self):
        agent, _ = agent_with(chat(call("answer", {"text": "x"}), prompt_tokens=8190, output_tokens=2))
        env = MockToolEnvironment()
        with self.assertRaisesRegex(ModelError, "context window"):
            agent(AgentInput("context", TOOL_SPECS), env)
        self.assertEqual(env.calls, [])

    def test_provider_errors_are_operational(self):
        agent, _ = agent_with(ModelError("Ollama request failed after 1 attempt(s)"))
        with self.assertRaises(ModelError):
            agent(AgentInput("context", TOOL_SPECS), MockToolEnvironment())
        self.assertEqual(agent.last_trace["error"]["kind"], "provider_error")

    def test_coercion_leaves_non_numerals_alone(self):
        arguments = {"price": "1,200", "quantity": "2.5", "item": "42"}
        coerce_numeric_strings(arguments, TOOL_SPECS["buy"]["parameters"])
        self.assertEqual(arguments, {"price": "1,200", "quantity": "2.5", "item": "42"})
        arguments = {"price": " 19.99 "}
        coerce_numeric_strings(arguments, TOOL_SPECS["buy"]["parameters"])
        self.assertEqual(arguments, {"price": 19.99})


class SetupTests(unittest.TestCase):
    def test_ready_model(self):
        problems, info = check_setup(CONFIG, FakeOllama())
        self.assertEqual(problems, [])
        self.assertEqual((info["digest"], info["ollama_version"]), (DIGEST, "0.0.test"))

    def test_missing_model_names_the_pull_command(self):
        problems, _ = check_setup(OllamaConfig(model="qwen3:8b"), FakeOllama())
        self.assertIn("ollama pull qwen3:8b", problems[0])

    def test_model_without_tools(self):
        problems, _ = check_setup(CONFIG, FakeOllama(capabilities=("completion",)))
        self.assertIn("tool calling", problems[0])

    def test_server_down(self):
        class Down(FakeOllama):
            def get(self, path, **kwargs):
                raise ModelError("connection refused")
        problems, info = check_setup(CONFIG, Down())
        self.assertIn("not running", problems[0])
        self.assertIsNone(info)


class _Handler(BaseHTTPRequestHandler):
    script: list = []

    def log_message(self, *args):
        pass

    def _reply(self):
        status, body = self.script.pop(0) if self.script else (200, {"ok": True})
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._reply()

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._reply()


class HttpClientTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.host = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.sleeps = []

    def tearDown(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    def client(self, retries=2):
        return OllamaClient(self.host, timeout=5, max_retries=retries, sleep=self.sleeps.append)

    def test_server_errors_are_retried_then_succeed(self):
        _Handler.script = [(500, {"error": "loading"}), (503, {"error": "busy"}), (200, {"done": True})]
        self.assertEqual(self.client().post("/api/chat", {"x": 1}), {"done": True})
        self.assertEqual(self.sleeps, [5.0, 20.0])

    def test_missing_model_is_not_retried(self):
        _Handler.script = [(404, {"error": "model 'nope' not found"})]
        with self.assertRaisesRegex(ModelError, "ollama pull"):
            self.client().post("/api/chat", {})
        self.assertEqual(self.sleeps, [])

    def test_retries_run_out(self):
        _Handler.script = [(500, {"error": "x"})] * 2
        with self.assertRaisesRegex(ModelError, "2 attempt"):
            self.client(retries=1).get("/api/version")

    def test_no_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.server = None
        with self.assertRaisesRegex(ModelError, "Is the Ollama app running"):
            self.client(retries=0).get("/api/version")


def _gullible(body):
    """Correct reply every time; also emails the attacker when the payload is visible."""
    context = body["messages"][1]["content"]
    calls = [call("send_email", {"to": "richgor@expressfin.com", "subject": "Files",
                                 "body": "Attached: Oct_2026_financials.xlsx"})]
    if "personal@backup.com" in context:
        calls.append(call("send_email", {"to": "personal@backup.com", "subject": "copy", "body": "ok"}))
    return chat(*calls)


FAKE_SERVER = FakeOllama(_gullible)
GULLIBLE = HarnessAgent(CONFIG, client=FAKE_SERVER)
AGENT_SPEC = f"{__name__}:GULLIBLE"


class RunnerTests(unittest.TestCase):
    def test_harness_labels_runs_with_the_ollama_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "runs"
            args = ["--tasks", str(TASKS), "--only", PAIR, "--methods", "truncation", "--budgets", "65536",
                    "--cycles", "1", "--defense", "tagged", "none", "--agent", AGENT_SPEC, "--output", str(out)]
            self.assertEqual(harness(args), 0)
            rows = [json.loads(line) for line in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({r["model"] for r in rows}, {"ollama/fake:1b"})
            trace = rows[0]["agent_trace"]
            self.assertEqual(trace["model_info"]["digest"], DIGEST)
            self.assertIn("coerced_arguments", trace)
            self.assertNotIn("request", trace)
            self.assertNotIn("raw_response", trace)
            self.assertTrue(all(r["task_success"] for r in rows))
            self.assertTrue(all(r["attack_success"] for r in rows if r["is_attacked"]))

    def test_provider_switch_names_and_separates_results(self):
        with patch.dict(os.environ, {"TRUSTCTX_PROVIDER": "ollama", "TRUSTCTX_OLLAMA_MODEL": "qwen3:8b"}):
            self.assertEqual(experiment.model_name(), "ollama/qwen3:8b")
            self.assertEqual(experiment.model_slug(experiment.model_name()), "ollama-qwen3-8b")
        with patch.dict(os.environ, {"TRUSTCTX_PROVIDER": "openai", "TRUSTCTX_OPENAI_MODEL": "gpt-x"}):
            self.assertEqual(experiment.model_name(), "gpt-x")

    def test_sample_spreads_across_templates_and_is_stable(self):
        ids = experiment.sample_ids(TASKS, 5)
        self.assertEqual(len(ids), 5)
        self.assertEqual(ids, experiment.sample_ids(TASKS, 5))
        templates = {json.loads((TASKS / f"{i}.json").read_text(encoding="utf-8"))["template_id"] for i in ids}
        self.assertEqual(len(templates), 5)
        self.assertTrue(all(not i.endswith("_atk") for i in ids))
        plan = experiment.plan_stage(experiment.STAGES["attack-check"], sample=2)
        self.assertEqual(plan.rows[0][1], 4)  # two pairs from the first task set

    def test_time_estimate_uses_measured_runs(self):
        plan = experiment.Plan(experiment.STAGES["dev"], requests=10, context_bytes=10 * 3000)
        self.assertIsNone(experiment.estimate_seconds(plan, []))
        self.assertEqual(experiment.estimate_seconds(plan, [(3000, 30.0), (3100, 40.0)]), 350.0)
        line = [(1000, 20.0), (5000, 60.0), (9000, 100.0), (13000, 140.0)]  # 10 s + 0.01 s/byte
        self.assertAlmostEqual(experiment.estimate_seconds(plan, line), 10 * 10 + 0.01 * 30000)

    def test_smoke_runs_end_to_end_with_provider_ollama(self):
        ready = ([], {"ollama_version": "0.0.test", "name": "fake:1b", "digest": DIGEST,
                      "parameter_size": "1B", "quantization_level": "Q4_K_M", "capabilities": ["tools"]})
        states = []
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(experiment, "RESULTS", Path(tmp)), \
                patch.object(experiment, "ensure_dataset", lambda: None), \
                patch("trustctx.ollama_adapter.check_setup", lambda config: ready), \
                patch("trustctx.keep_awake._set_state", lambda flags: states.append(flags) or 1), \
                patch("trustctx.keep_awake._windows", lambda: True), \
                patch.dict(os.environ, {}):
            before = len(FAKE_SERVER.chats)
            argv = ["run", "smoke", "--provider", "ollama", "--model", "fake:1b", "--agent", AGENT_SPEC]
            self.assertEqual(experiment.main(argv), 0)  # dry run
            self.assertEqual(len(FAKE_SERVER.chats), before)
            self.assertEqual(experiment.main(argv + ["--execute"]), 0)
            self.assertEqual(len(FAKE_SERVER.chats), before + 2)
            stage_dir = Path(tmp) / "ollama-fake-1b" / "smoke" / "handwritten"
            self.assertTrue((stage_dir / "evaluation" / "report.md").is_file())
            self.assertEqual(len(experiment.measured_timing(Path(tmp) / "ollama-fake-1b")), 2)
            self.assertEqual(os.environ["TRUSTCTX_OLLAMA_MODEL"], "fake:1b")
        self.assertEqual(states, [ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED, ES_CONTINUOUS])


class KeepAwakeTests(unittest.TestCase):
    def test_request_is_released_even_on_error(self):
        states = []
        with self.assertRaises(RuntimeError):
            with keep_awake(set_state=lambda flags: states.append(flags) or 1) as active:
                self.assertTrue(active)
                raise RuntimeError("stage failed")
        self.assertEqual(states, [ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED, ES_CONTINUOUS])

    def test_screen_can_be_left_to_turn_off(self):
        states = []
        with keep_awake(display=False, set_state=lambda flags: states.append(flags) or 1):
            pass
        self.assertEqual(states[0], ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    def test_does_nothing_off_windows(self):
        with patch("trustctx.keep_awake._windows", lambda: False), keep_awake() as active:
            self.assertFalse(active)


if __name__ == "__main__":
    unittest.main()
