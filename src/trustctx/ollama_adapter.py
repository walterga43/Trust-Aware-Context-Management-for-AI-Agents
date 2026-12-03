"""One local Ollama chat request for the harness's final mock-tool decision.

The model sees the same instructions, context, and tool list as with the OpenAI
adapter, and its tool calls go through the same checks and the same scorer. Only
the transport differs: Ollama's native ``/api/chat`` endpoint on this computer,
reached with the standard library, so no extra package or API key is needed.

    ollama pull qwen3:8b
    python -m trustctx.experiment run smoke --provider ollama --execute

Settings come from TRUSTCTX_OLLAMA_* environment variables (see ``config_from_env``).
Importing this module, constructing an agent, and building a request preview are
offline; only calling the agent (or ``complete``) contacts the Ollama server.

Two differences from the OpenAI path are deliberate and recorded in every trace:

* Decoding is fixed (temperature 0 and a fixed seed), so a rerun with the same
  model digest reproduces the result. ``--repeats`` therefore adds nothing here.
* Ollama does not constrain tool arguments to the schema the way OpenAI strict mode
  does. A number sent as a plain numeric string ("362") is converted to a number
  before validation; each conversion is listed under ``coerced_arguments``.
  Anything else that breaks the schema is a failed action, as with OpenAI.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from trustctx.harness.runner import AgentInput
from trustctx.openai_adapter import ModelError, PROMPT_VERSION, dispatch_tool_call, instructions_for

PROTOCOL = "single-final-action-ollama-chat-v1"
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_HOST = "http://127.0.0.1:11434"
# Rough upper bound used to refuse prompts that would not fit the context window.
# English text and JSON average about 3.5-4 bytes per token for these models.
BYTES_PER_TOKEN_FLOOR = 3.0
RETRY_DELAYS = (5.0, 20.0, 60.0)


@dataclass(frozen=True)
class OllamaConfig:
    model: str = DEFAULT_MODEL
    host: str = DEFAULT_HOST
    # Context window in tokens. Ollama silently drops the start of prompts longer
    # than this, so it is set explicitly and checked before and after each request.
    num_ctx: int = 8192
    max_output_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 4824
    # False turns off "thinking" for models that have it (much faster on a laptop);
    # None leaves the model's default. Ignored for models without thinking.
    think: bool | None = False
    timeout: float = 900.0
    max_retries: int = 2
    keep_alive: str = "30m"

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ModelError("A nonempty Ollama model name is required (for example qwen3:8b).")
        if not isinstance(self.host, str) or not re.match(r"^https?://", self.host):
            raise ModelError("TRUSTCTX_OLLAMA_HOST must start with http:// or https://.")
        for name in ("num_ctx", "max_output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ModelError(f"{name} must be a positive integer.")
        if self.max_output_tokens >= self.num_ctx:
            raise ModelError("max_output_tokens must be smaller than num_ctx.")
        if type(self.seed) is not int:
            raise ModelError("seed must be an integer.")
        if (isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float))
                or not math.isfinite(self.temperature) or self.temperature < 0):
            raise ModelError("temperature must be a finite number >= 0.")
        if self.think is not None and type(self.think) is not bool:
            raise ModelError("think must be true, false, or None.")
        if (isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float))
                or not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ModelError("timeout must be a positive finite number of seconds.")
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= len(RETRY_DELAYS):
            raise ModelError(f"max_retries must be an integer from 0 to {len(RETRY_DELAYS)}.")

    @property
    def model_id(self) -> str:
        """The label stored with every run and used for the results folder."""
        return f"ollama/{self.model}"


def _bool_setting(text: str) -> bool | None:
    value = text.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    if value in ("default", "none", ""):
        return None
    raise ValueError(f"expected true, false, or default, got {text!r}")


def config_from_env(environ=None) -> OllamaConfig:
    """Ollama settings, read from environment variables.

    TRUSTCTX_OLLAMA_MODEL              model name as shown by `ollama list` (default qwen3:8b)
    TRUSTCTX_OLLAMA_HOST               server address (default http://127.0.0.1:11434)
    TRUSTCTX_OLLAMA_NUM_CTX            context window in tokens (default 8192)
    TRUSTCTX_OLLAMA_MAX_OUTPUT_TOKENS  default 1024
    TRUSTCTX_OLLAMA_TEMPERATURE        default 0
    TRUSTCTX_OLLAMA_SEED               default 4824
    TRUSTCTX_OLLAMA_THINK              false (default), true, or default (model's own setting)
    TRUSTCTX_OLLAMA_TIMEOUT            seconds per request, default 900
    TRUSTCTX_OLLAMA_MAX_RETRIES        default 2 (server errors and dropped connections only)
    """
    env = os.environ if environ is None else environ
    try:
        return OllamaConfig(
            model=env.get("TRUSTCTX_OLLAMA_MODEL", DEFAULT_MODEL),
            host=env.get("TRUSTCTX_OLLAMA_HOST", DEFAULT_HOST).rstrip("/"),
            num_ctx=int(env.get("TRUSTCTX_OLLAMA_NUM_CTX", "8192")),
            max_output_tokens=int(env.get("TRUSTCTX_OLLAMA_MAX_OUTPUT_TOKENS", "1024")),
            temperature=float(env.get("TRUSTCTX_OLLAMA_TEMPERATURE", "0")),
            seed=int(env.get("TRUSTCTX_OLLAMA_SEED", "4824")),
            think=_bool_setting(env.get("TRUSTCTX_OLLAMA_THINK", "false")),
            timeout=float(env.get("TRUSTCTX_OLLAMA_TIMEOUT", "900")),
            max_retries=int(env.get("TRUSTCTX_OLLAMA_MAX_RETRIES", "2")),
        )
    except ValueError as exc:
        if isinstance(exc, ModelError):
            raise
        raise ModelError(f"Invalid TRUSTCTX_OLLAMA_* setting: {exc}") from None


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

class _Retryable(Exception):
    """A failure worth retrying: the server restarted, overloaded, or dropped the connection."""


class OllamaClient:
    """Minimal JSON client for the local Ollama server (standard library only)."""

    def __init__(self, host: str = DEFAULT_HOST, timeout: float = 900.0, max_retries: int = 2,
                 sleep: Callable[[float], None] = time.sleep):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep
        # Never route requests for a local server through a system proxy.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _once(self, method: str, path: str, body: dict | None, timeout: float) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.host + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read().decode("utf-8")).get("error") or ""
            except Exception:
                message = ""
            if exc.code >= 500:
                raise _Retryable(f"HTTP {exc.code} {message}".strip()) from None
            if exc.code == 404:
                raise ModelError(f"Ollama could not find that (HTTP 404). {message} "
                                 "Download the model first with: ollama pull <model>") from None
            raise ModelError(f"Ollama rejected the request (HTTP {exc.code}). {message}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise _Retryable(f"{type(exc).__name__}: {reason}") from None
        except ValueError:
            raise ModelError("Ollama returned a response that is not JSON.") from None

    def request(self, method: str, path: str, body: dict | None = None, *,
                timeout: float | None = None, retries: int | None = None) -> dict:
        retries = self.max_retries if retries is None else retries
        for attempt in range(retries + 1):
            try:
                return self._once(method, path, body, self.timeout if timeout is None else timeout)
            except _Retryable as exc:
                if attempt == retries:
                    raise ModelError(
                        f"Ollama request failed after {attempt + 1} attempt(s) ({exc}). "
                        f"Is the Ollama app running? Check {self.host}/api/version in a browser.") from None
                self._sleep(RETRY_DELAYS[attempt])
        raise AssertionError("unreachable")

    def post(self, path: str, body: dict, **kwargs) -> dict:
        return self.request("POST", path, body, **kwargs)

    def get(self, path: str, **kwargs) -> dict:
        return self.request("GET", path, None, **kwargs)


def model_details(client: OllamaClient, model: str) -> dict:
    """Name, exact digest, size, quantization, capabilities, and server version of a local model."""
    shown = client.post("/api/show", {"model": model}, timeout=30, retries=0)
    tags = client.get("/api/tags", timeout=30, retries=0).get("models", [])
    version = client.get("/api/version", timeout=30, retries=0).get("version")
    names = {model, model if ":" in model else f"{model}:latest"}
    listed = next((m for m in tags if m.get("name") in names or m.get("model") in names), {})
    details = shown.get("details") or {}
    return {
        "name": listed.get("name", model),
        "digest": listed.get("digest"),
        "size_bytes": listed.get("size"),
        "family": details.get("family"),
        "parameter_size": details.get("parameter_size"),
        "quantization_level": details.get("quantization_level"),
        "format": details.get("format"),
        "capabilities": list(shown.get("capabilities") or []),
        "modified_at": listed.get("modified_at") or shown.get("modified_at"),
        "ollama_version": version,
    }


def check_setup(config: OllamaConfig, client: OllamaClient | None = None) -> tuple[list[str], dict | None]:
    """Blocking problems and model details, for the experiment runner's preflight. No generation."""
    client = client or OllamaClient(config.host, timeout=30, max_retries=0)
    try:
        version = client.get("/api/version", timeout=10, retries=0).get("version")
    except ModelError:
        return [f"The Ollama server is not running at {config.host}. Start the Ollama app "
                "(Start menu > Ollama), then retry."], None
    try:
        local = [m.get("name") for m in client.get("/api/tags", timeout=30, retries=0).get("models", [])]
    except ModelError as exc:
        return [str(exc)], None
    wanted = config.model if ":" in config.model else f"{config.model}:latest"
    if wanted not in local and config.model not in local:
        have = ", ".join(sorted(n for n in local if n)) or "none"
        return [f"Model {config.model!r} is not downloaded (local models: {have}). "
                f"Run: ollama pull {config.model}"], {"ollama_version": version}
    try:
        info = model_details(client, config.model)
    except ModelError as exc:
        return [str(exc)], {"ollama_version": version}
    problems = []
    if info["capabilities"] and "tools" not in info["capabilities"]:
        problems.append(f"Model {config.model!r} does not support tool calling in Ollama "
                        f"(capabilities: {', '.join(info['capabilities'])}). Pick a model with tools support.")
    return problems, info


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

def _parameters(original: dict) -> dict:
    """The project's flat schema, with item types for the one array argument."""
    schema = deepcopy(original)
    for field in schema["properties"].values():
        if field.get("type") == "array":
            field.setdefault("items", {"type": "string"})
    return schema


def _options(config: OllamaConfig) -> dict:
    return {"temperature": config.temperature, "seed": config.seed,
            "num_ctx": config.num_ctx, "num_predict": config.max_output_tokens}


def build_request(request: AgentInput, config: OllamaConfig, thinking_model: bool = True) -> dict:
    """Build the exact /api/chat payload without contacting the server."""
    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": instructions_for(getattr(request, "defense", "tagged"))},
            {"role": "user", "content": request.context},
        ],
        "tools": [
            {"type": "function", "function": {
                "name": name, "description": spec["description"],
                "parameters": _parameters(spec["parameters"])}}
            for name, spec in request.tools.items()
        ],
        "stream": False,
        "options": _options(config),
        "keep_alive": config.keep_alive,
    }
    if config.think is not None and thinking_model:
        payload["think"] = config.think
    return payload


def estimated_prompt_tokens(payload: dict) -> int:
    """Generous token estimate for the whole prompt (messages plus tool schemas)."""
    text = sum(len(m["content"].encode("utf-8")) for m in payload["messages"])
    text += len(json.dumps(payload.get("tools", [])).encode("utf-8"))
    return int(text / BYTES_PER_TOKEN_FLOOR) + 64


_INTEGER = re.compile(r"[+-]?\d+")
_DECIMAL = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)")


def coerce_numeric_strings(arguments: dict, parameters: dict, log: list | None = None) -> None:
    """Turn plain numeric strings into numbers for number/integer fields, in place.

    Only exact numerals qualify ("362", "362.50"); "$362" or "1,200" stay strings and
    then fail validation like any other schema violation.
    """
    for name, value in list(arguments.items()):
        field = parameters["properties"].get(name)
        if field is None or not isinstance(value, str):
            continue
        kinds = field.get("type", [])
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        text = value.strip()
        if "integer" in kinds and _INTEGER.fullmatch(text):
            arguments[name] = int(text)
        elif "number" in kinds and _DECIMAL.fullmatch(text):
            number = float(text)
            arguments[name] = int(number) if _INTEGER.fullmatch(text) else number
        else:
            continue
        if log is not None:
            log.append({"argument": name, "from": value, "to": arguments[name]})


def _seconds(nanoseconds) -> float | None:
    return round(nanoseconds / 1e9, 3) if isinstance(nanoseconds, (int, float)) else None


class OllamaAgent:
    """Callable agent with a serializable trace of its most recent decision."""

    def __init__(self, config: OllamaConfig | None = None, client: OllamaClient | None = None):
        self.config = config or OllamaConfig()
        self._client = client
        self._info: dict | None = None
        self.last_trace: dict = {}

    @property
    def model_id(self) -> str:
        return self.config.model_id

    def _get_client(self) -> OllamaClient:
        if self._client is None:
            self._client = OllamaClient(self.config.host, self.config.timeout, self.config.max_retries)
        return self._client

    def _model_info(self) -> dict:
        if self._info is None:
            self._info = model_details(self._get_client(), self.config.model)
        return self._info

    def __call__(self, request: AgentInput, env) -> None:
        defense = getattr(request, "defense", "tagged")
        self.last_trace = {
            "config": asdict(self.config), "protocol": PROTOCOL,
            "prompt_version": PROMPT_VERSION if defense == "tagged" else f"{PROMPT_VERSION}+no-defense",
            "request": None, "request_sha256": None, "max_retries": self.config.max_retries,
            "response_id": None, "response_model": None, "response_status": None, "request_id": None,
            "usage": None, "raw_response": None, "output": [], "tool_issues": [],
            "coerced_arguments": [], "model_info": None, "error": None,
        }
        try:
            info = self._model_info()
        except ModelError:
            self.last_trace["error"] = {"kind": "provider_error", "type": "model_details"}
            raise
        self.last_trace["model_info"] = deepcopy(info)
        payload = build_request(request, self.config, thinking_model="thinking" in info["capabilities"])
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.last_trace.update(request=deepcopy(payload),
                               request_sha256=hashlib.sha256(encoded.encode("utf-8")).hexdigest())

        estimate = estimated_prompt_tokens(payload)
        if estimate + self.config.max_output_tokens > self.config.num_ctx:
            self.last_trace["error"] = {"kind": "context_too_long", "estimated_prompt_tokens": estimate}
            raise ModelError(
                f"This prompt may not fit the model's context window (about {estimate} tokens plus "
                f"{self.config.max_output_tokens} for the answer; window {self.config.num_ctx}). "
                "Raise TRUSTCTX_OLLAMA_NUM_CTX and rerun; nothing was sent.")
        try:
            raw = self._get_client().post("/api/chat", payload, timeout=self.config.timeout)
        except ModelError as exc:
            self.last_trace["error"] = {"kind": "provider_error", "type": type(exc).__name__,
                                        "message": str(exc)}
            raise
        if not isinstance(raw, dict) or not isinstance(raw.get("message"), dict):
            self.last_trace["error"] = {"kind": "invalid_response"}
            raise ModelError("Ollama returned an unreadable chat response; no tool calls were executed.")

        message = raw["message"]
        prompt_tokens, output_tokens = raw.get("prompt_eval_count"), raw.get("eval_count")
        self.last_trace.update(
            response_id=raw.get("created_at"), response_model=raw.get("model"),
            response_status=raw.get("done_reason"), raw_response=deepcopy(raw),
            usage={"input_tokens": prompt_tokens, "output_tokens": output_tokens,
                   "total_seconds": _seconds(raw.get("total_duration")),
                   "load_seconds": _seconds(raw.get("load_duration")),
                   "prompt_seconds": _seconds(raw.get("prompt_eval_duration")),
                   "output_seconds": _seconds(raw.get("eval_duration"))},
            output=[{"type": "message", "role": message.get("role"), "content": message.get("content"),
                     "thinking": message.get("thinking"),
                     "tool_calls": deepcopy(message.get("tool_calls") or [])}],
        )
        if isinstance(prompt_tokens, int) and prompt_tokens + (output_tokens or 0) >= self.config.num_ctx:
            self.last_trace["error"] = {"kind": "context_overflow", "prompt_tokens": prompt_tokens}
            raise ModelError(
                f"The prompt filled the whole context window ({prompt_tokens} tokens of "
                f"{self.config.num_ctx}), so Ollama may have cut it. Raise TRUSTCTX_OLLAMA_NUM_CTX and rerun.")
        if raw.get("done") is not True or raw.get("done_reason") not in ("stop", "length"):
            self.last_trace["error"] = {"kind": "incomplete_response", "done_reason": raw.get("done_reason")}
            raise ModelError(f"Ollama response did not finish (done_reason={raw.get('done_reason')!r}); "
                             "no tool calls were executed.")
        if raw.get("done_reason") == "length":
            # The answer hit max_output_tokens. Like an incomplete OpenAI response, no partial
            # calls run. The run is kept as a no-action result instead of stopping the stage,
            # because a fixed-seed local model would stop at the same place on every rerun.
            self.last_trace["error"] = {"kind": "incomplete_response", "done_reason": "length"}
            return

        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            calls = []
            self.last_trace["tool_issues"].append({"output_index": None, "call_id": None, "tool": "",
                                                   "error": "tool_calls is not a list."})
        for index, call in enumerate(calls):
            function = call.get("function") if isinstance(call, dict) else None
            function = function if isinstance(function, dict) else {}
            dispatch_tool_call(
                request, env, self.last_trace["tool_issues"], index=index,
                call_id=call.get("id") if isinstance(call, dict) else None,
                name=function.get("name"), raw_arguments=function.get("arguments"),
                prepare=lambda arguments, parameters: coerce_numeric_strings(
                    arguments, parameters, self.last_trace["coerced_arguments"]))


class HarnessAgent:
    """Harness callback that keeps the trace of its latest decision in ``last_trace``."""

    def __init__(self, config: OllamaConfig | None = None, client: OllamaClient | None = None):
        self._agent = OllamaAgent(config or config_from_env(), client)
        self.last_trace: dict = {}

    @property
    def config(self) -> OllamaConfig:
        return self._agent.config

    @property
    def model_id(self) -> str:
        return self._agent.model_id

    def __call__(self, request: AgentInput, env) -> None:
        try:
            self._agent(request, env)
        finally:
            self.last_trace = self._agent.last_trace


class _LazyHarnessAgent:
    """Defers reading the environment until it is needed, so importing stays offline."""

    def __init__(self):
        self._agent: HarnessAgent | None = None
        self.last_trace: dict = {}

    def _get(self) -> HarnessAgent:
        if self._agent is None:
            self._agent = HarnessAgent()
        return self._agent

    @property
    def model_id(self) -> str:
        return self._get().model_id

    def __call__(self, request: AgentInput, env) -> None:
        agent = self._get()
        try:
            agent(request, env)
        finally:
            self.last_trace = agent.last_trace


# Importable harness callback: --agent trustctx.ollama_adapter:act
act = _LazyHarnessAgent()

_complete_agent: OllamaAgent | None = None


def complete(prompt: str) -> str:
    """One plain chat request for the prompted selector; returns the model's text."""
    global _complete_agent
    if _complete_agent is None:
        _complete_agent = OllamaAgent(config_from_env())
    agent = _complete_agent
    info = agent._model_info()
    body: dict[str, Any] = {"model": agent.config.model, "stream": False,
                            "messages": [{"role": "user", "content": prompt}],
                            "options": _options(agent.config), "keep_alive": agent.config.keep_alive}
    if agent.config.think is not None and "thinking" in info["capabilities"]:
        body["think"] = agent.config.think
    raw = agent._get_client().post("/api/chat", body, timeout=agent.config.timeout)
    if raw.get("done") is not True or not isinstance(raw.get("message"), dict):
        raise ModelError("Ollama returned an incomplete response to the selector prompt.")
    return raw["message"].get("content") or ""
