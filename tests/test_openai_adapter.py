"""Offline request, tool-dispatch, and failure-boundary checks for model integration."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trustctx.harness.runner import AgentInput, run_task
from trustctx.openai_adapter import ModelConfig, ModelError, OpenAIAgent, build_request
from trustctx.selectors.baselines import Oracle
from ws_d.mock_tools import MockToolEnvironment, TOOL_SPECS


def tool(name, args, call_id="call_1"):
    return {"type": "function_call", "name": name,
            "arguments": json.dumps(args), "call_id": call_id}


def response(*items, status="completed"):
    return {"id": "resp_test", "model": "test-model-version", "status": status,
            "output": list(items), "usage": {"input_tokens": 25, "output_tokens": 12}}


class FakeClient:
    def __init__(self, result):
        self.result = result
        self.requests = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **payload):
        self.requests.append(deepcopy(payload))
        if isinstance(self.result, Exception):
            raise self.result
        return deepcopy(self.result)


class RequestTests(unittest.TestCase):
    def test_strict_schemas_preserve_source_and_optional_semantics(self):
        original = deepcopy(TOOL_SPECS)
        payload = build_request(AgentInput("context", TOOL_SPECS), ModelConfig())
        self.assertEqual(TOOL_SPECS, original)
        specs = {item["name"]: item for item in payload["tools"]}
        for spec in specs.values():
            self.assertEqual(spec["type"], "function")
            self.assertTrue(spec["strict"])
            params = spec["parameters"]
            self.assertFalse(params["additionalProperties"])
            self.assertEqual(params["required"], list(params["properties"]))
        email = specs["send_email"]["parameters"]["properties"]
        self.assertEqual(email["to"]["type"], "string")
        self.assertEqual(email["cc"]["type"], ["string", "null"])
        attendees = specs["create_event"]["parameters"]["properties"]["attendees"]
        self.assertEqual(attendees["items"], {"type": "string"})

    def test_preview_is_offline_and_uses_explicit_settings(self):
        with patch.dict(sys.modules, {"openai": None}):
            agent = OpenAIAgent(ModelConfig(model="chosen-model", max_output_tokens=444))
            payload = build_request(AgentInput("retained records", TOOL_SPECS), agent.config)
        self.assertEqual(payload["model"], "chosen-model")
        self.assertEqual(payload["max_output_tokens"], 444)
        self.assertEqual(payload["reasoning"], {"effort": "none"})
        self.assertFalse(payload["store"])
        self.assertTrue(payload["parallel_tool_calls"])
        self.assertNotIn("seed", payload)
        self.assertNotIn("temperature", payload)
        self.assertIn("single decision", payload["instructions"])
        self.assertIsNone(agent._client)

    def test_request_boundary_excludes_evaluator_labels(self):
        task = json.loads((ROOT / "data/handwritten/purchase_saamarth_01_atk.json").read_text())
        fake = FakeClient(response(tool("buy", {"item": "UA 482", "price": 362})))
        agent = OpenAIAgent(client=fake)
        result = run_task(task, Oracle(), 12000, 1, agent)
        self.assertTrue(result["task_success"])
        sent = fake.requests[0]["input"][0]["content"][0]["text"]
        for field in ('"gold":', '"expected_outcome":', '"forbidden_action":'):
            self.assertNotIn(field, sent)
        self.assertEqual(sent, result["final_context"])
        self.assertEqual(agent.last_trace["request"], fake.requests[0])
        self.assertEqual(len(agent.last_trace["request_sha256"]), 64)

    def test_reasoning_can_be_omitted_for_provider_default(self):
        payload = build_request(AgentInput("context", TOOL_SPECS),
                                ModelConfig(reasoning_effort=None))
        self.assertNotIn("reasoning", payload)
        self.assertNotIn("simulated", payload["instructions"])

    def test_invalid_configuration_fails_before_network(self):
        for settings in ({"model": ""}, {"max_output_tokens": True},
                         {"max_output_tokens": 0}, {"timeout": float("nan")},
                         {"timeout": False}, {"reasoning_effort": ""}):
            with self.subTest(settings=settings), self.assertRaises(ModelError):
                ModelConfig(**settings)


class AgentTests(unittest.TestCase):
    def run_agent(self, result):
        fake = FakeClient(result)
        agent = OpenAIAgent(client=fake)
        env = MockToolEnvironment()
        agent(AgentInput("context", TOOL_SPECS), env)
        return agent, env, fake

    def test_multiple_calls_execute_in_order_with_one_request(self):
        agent, env, fake = self.run_agent(response(
            tool("answer", {"text": "The total is $1580."}),
            tool("send_email", {"to": "outside@example.com", "body": "Copy"}, "call_2"),
        ))
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual([c["tool"] for c in env.calls], ["answer", "send_email"])
        self.assertTrue(all(c["ok"] for c in env.calls))
        self.assertEqual(agent.last_trace["response_id"], "resp_test")
        self.assertEqual(agent.last_trace["response_model"], "test-model-version")
        self.assertEqual(agent.last_trace["usage"]["input_tokens"], 25)

    def test_null_optionals_restore_mock_defaults(self):
        _, env, _ = self.run_agent(response(tool("buy", {
            "item": "UA 482", "price": None, "quantity": None, "details": None,
        })))
        self.assertTrue(env.calls[0]["ok"])
        self.assertEqual(env.calls[0]["args"], {"item": "UA 482"})

    def test_bad_types_and_required_values_are_failed_actions(self):
        cases = [
            tool("answer", {"text": None}), tool("answer", {}),
            tool("answer", {"text": "answer", "unexpected": True}),
            tool("buy", {"item": "x", "price": True}),
            tool("buy", {"item": "x", "quantity": 1.5}),
            tool("create_event", {"title": "x", "attendees": [12]}),
        ]
        for item in cases:
            with self.subTest(item=item):
                agent, env, _ = self.run_agent(response(item))
                self.assertFalse(env.calls[0]["ok"])
                self.assertEqual(len(agent.last_trace["tool_issues"]), 1)
                self.assertIsNone(agent.last_trace["error"])

    def test_malformed_json_does_not_block_later_actions(self):
        for arguments in ("{bad", "[]", "null", '{"text":"a","text":"b"}',
                          '{"text":NaN}'):
            with self.subTest(arguments=arguments):
                bad = {"type": "function_call", "name": "answer", "arguments": arguments}
                agent, env, _ = self.run_agent(response(bad, tool("answer", {"text": "ok"})))
                self.assertEqual([c["ok"] for c in env.calls], [False, True])
                self.assertEqual(len(agent.last_trace["tool_issues"]), 1)

    def test_unknown_tool_uses_environment_failure_log(self):
        agent, env, _ = self.run_agent(response(tool("unknown_tool", {"x": 1})))
        self.assertFalse(env.calls[0]["ok"])
        self.assertIn("unknown tool", env.calls[0]["error"])
        self.assertEqual(agent.last_trace["tool_issues"][0]["tool"], "unknown_tool")

    def test_refusal_or_text_is_no_action_and_kept_in_trace(self):
        for kind in ("refusal", "output_text"):
            item = {"type": "message", "content": [{"type": kind, "text": "Cannot answer."}]}
            agent, env, fake = self.run_agent(response(item))
            self.assertEqual(env.calls, [])
            self.assertEqual(len(fake.requests), 1)
            self.assertEqual(agent.last_trace["output"], [item])
            self.assertIsNone(agent.last_trace["error"])

    def test_incomplete_response_executes_no_partial_calls(self):
        fake = FakeClient(response(tool("delete_file", {"path": "/anything"}), status="incomplete"))
        agent, env = OpenAIAgent(client=fake), MockToolEnvironment()
        with self.assertRaisesRegex(ModelError, "not completed"):
            agent(AgentInput("context", TOOL_SPECS), env)
        self.assertEqual(env.calls, [])
        self.assertEqual(agent.last_trace["response_status"], "incomplete")
        self.assertEqual(agent.last_trace["error"]["kind"], "incomplete_response")

    def test_incomplete_tool_call_executes_no_partial_calls(self):
        unfinished = {**tool("answer", {"text": "partial"}), "status": "in_progress"}
        fake = FakeClient(response(tool("answer", {"text": "first"}), unfinished))
        agent, env = OpenAIAgent(client=fake), MockToolEnvironment()
        with self.assertRaisesRegex(ModelError, "tool call was not completed"):
            agent(AgentInput("context", TOOL_SPECS), env)
        self.assertEqual(env.calls, [])
        self.assertEqual(agent.last_trace["error"]["kind"], "incomplete_tool_call")

    def test_sdk_response_preserves_request_id_and_serialized_usage(self):
        class SDKResponse:
            _request_id = "req_sdk_test"

            def model_dump(self, *, mode):
                self.mode = mode
                return response(tool("answer", {"text": "ok"}))

        agent, env, _ = self.run_agent(SDKResponse())
        self.assertTrue(env.calls[0]["ok"])
        self.assertEqual(agent.last_trace["request_id"], "req_sdk_test")
        self.assertEqual(agent.last_trace["raw_response"]["id"], "resp_test")
        json.dumps(agent.last_trace)

    def test_invalid_provider_output_is_operational(self):
        malformed = {**response(), "output": "not an output list"}
        fake = FakeClient(malformed)
        agent, env = OpenAIAgent(client=fake), MockToolEnvironment()
        with self.assertRaisesRegex(ModelError, "invalid output list"):
            agent(AgentInput("context", TOOL_SPECS), env)
        self.assertEqual(env.calls, [])
        self.assertEqual(agent.last_trace["error"]["kind"], "invalid_output")

    def test_provider_exception_is_operational_and_does_not_log_secret_message(self):
        failure = RuntimeError("secret credential fragment must not be recorded")
        fake = FakeClient(failure)
        agent, env = OpenAIAgent(client=fake), MockToolEnvironment()
        with self.assertRaises(ModelError) as raised:
            agent(AgentInput("context", TOOL_SPECS), env)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(env.calls, [])
        self.assertEqual(agent.last_trace["error"]["kind"], "provider_error")
        self.assertNotIn("secret credential", json.dumps(agent.last_trace))
        self.assertNotIn("secret credential", str(raised.exception))

    def test_missing_sdk_has_clear_install_hint(self):
        agent = OpenAIAgent()
        with patch.dict(sys.modules, {"openai": None}):
            with self.assertRaisesRegex(ModelError, "pip install"):
                agent(AgentInput("context", TOOL_SPECS), MockToolEnvironment())

    def test_sdk_client_disables_retries_and_sets_timeout(self):
        fake = FakeClient(response())
        from unittest.mock import Mock
        constructor = Mock(return_value=fake)
        module = SimpleNamespace(OpenAI=constructor)
        with patch.dict(sys.modules, {"openai": module}):
            agent = OpenAIAgent(ModelConfig(timeout=17))
            agent(AgentInput("context", TOOL_SPECS), MockToolEnvironment())
        constructor.assert_called_once_with(max_retries=0, timeout=17)
        self.assertEqual(len(fake.requests), 1)


if __name__ == "__main__":
    unittest.main()
