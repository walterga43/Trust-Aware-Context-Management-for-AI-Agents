"""Selector callbacks with fakes: no network, no API key, no model download."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustctx import selector_callbacks as cb  # noqa: E402
from trustctx.openai_adapter import ModelError  # noqa: E402


class FakeClient:
    def __init__(self, response):
        self.response, self.requests = response, []
        self.responses = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.response


class CallbackTests(unittest.TestCase):
    def fake(self, response):
        client = FakeClient(response)
        patcher = mock.patch.object(cb, "_client", lambda: client)
        patcher.start()
        self.addCleanup(patcher.stop)
        return client

    def test_complete_returns_output_text(self):
        client = self.fake(NS(status="completed", output_text="e2_s1, e2_s0"))
        self.assertEqual(cb.complete("pick IDs"), "e2_s1, e2_s0")
        request = client.requests[0]
        self.assertEqual(request["input"], "pick IDs")
        self.assertFalse(request["store"])

    def test_complete_rejects_incomplete_response(self):
        self.fake(NS(status="incomplete", output_text=""))
        with self.assertRaises(ModelError):
            cb.complete("pick IDs")

    def test_provider_error_becomes_model_error(self):
        class Boom(Exception):
            status_code = 429

        client = self.fake(None)
        client.create = mock.Mock(side_effect=Boom("secret details"))
        with self.assertRaisesRegex(ModelError, "Boom, HTTP 429") as caught:
            cb.complete("p")
        self.assertNotIn("secret", str(caught.exception))

    def test_model_follows_agent_env_var(self):
        client = self.fake(NS(status="completed", output_text="x"))
        with mock.patch.dict(os.environ, {"TRUSTCTX_OPENAI_MODEL": "some-model"}):
            cb.complete("p")
        self.assertEqual(client.requests[0]["model"], "some-model")

    def test_embed_returns_plain_lists(self):
        class FakeModel:
            def encode(self, texts):
                return NS(tolist=lambda: [[float(len(t))] for t in texts])

        with mock.patch.object(cb, "_embedder", lambda: FakeModel()):
            self.assertEqual(cb.embed(["ab", "c"]), [[2.0], [1.0]])


if __name__ == "__main__":
    unittest.main()
