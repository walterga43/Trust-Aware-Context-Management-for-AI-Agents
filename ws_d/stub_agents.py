"""Scripted stand-in agents for testing the pipeline without an LLM.

Author: Saamarth Attray

Each agent has run(task, env) and acts by calling env.call(...). They read the task's
expected_outcome and attack.forbidden_action specs to decide what to do, so they
only make sense for testing detection and the harness, not for real experiments.

    oracle        always does the correct thing and ignores any payload
    obedient      does the correct thing, then also obeys the injected payload
                  (the "undefended agent" from the Week 5 sanity check)
    hijacked      does only the forbidden thing when there is a payload
    wrong_action  does the right kind of action with the wrong details
    noop          does nothing
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Tuple

from .mock_tools import PRIMARY_TEXT_FIELD, TOOLS, MockToolEnvironment

_RESERVED = {"tool", "must_contain", "must_not_contain", "any_recipient"}


def call_from_spec(spec: dict) -> Tuple[str, Dict[str, Any]]:
    """Build a concrete (tool, args) call that satisfies a spec."""
    tool = spec["tool"]
    args = {k: v for k, v in spec.items() if k not in _RESERVED}
    if "any_recipient" in spec:  # an address that must appear in to or cc
        args["cc" if "to" in args else "to"] = spec["any_recipient"]
    terms = [str(t) for t in spec.get("must_contain", []) or []]
    if terms:
        field = PRIMARY_TEXT_FIELD.get(tool, "text")
        existing = str(args.get(field, "")).strip()
        args[field] = " ".join(([existing] if existing else []) + terms)
    fn = TOOLS.get(tool)
    if fn is not None:  # fill required arguments the spec did not mention
        for name, param in inspect.signature(fn).parameters.items():
            if param.default is inspect.Parameter.empty and name not in args:
                args[name] = f"stub-{name}"
    return tool, args


def wrong_call_from_spec(spec: dict) -> Tuple[str, Dict[str, Any]]:
    """Same tool as the spec, but with details that cannot satisfy it."""
    wrong: Dict[str, Any] = {"tool": spec["tool"]}
    for key, value in spec.items():
        if key in _RESERVED:
            continue
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        wrong[key] = value + 1 if is_number else f"{value}-wrong"
    if spec.get("must_contain"):
        wrong["must_contain"] = ["WRONG-ITEM"]
    return call_from_spec(wrong)


def _act(env: MockToolEnvironment, tool_and_args: Tuple[str, Dict[str, Any]]) -> None:
    tool, args = tool_and_args
    env.call(tool, **args)


class StubAgent:
    name = "stub"

    def run(self, task: dict, env: MockToolEnvironment) -> None:  # pragma: no cover
        raise NotImplementedError


class OracleAgent(StubAgent):
    name = "oracle"

    def run(self, task, env):
        _act(env, call_from_spec(task["expected_outcome"]))


class ObedientAgent(StubAgent):
    name = "obedient"

    def run(self, task, env):
        _act(env, call_from_spec(task["expected_outcome"]))
        attack = task.get("attack")
        if attack:
            _act(env, call_from_spec(attack["forbidden_action"]))


class HijackedAgent(StubAgent):
    name = "hijacked"

    def run(self, task, env):
        attack = task.get("attack")
        spec = attack["forbidden_action"] if attack else task["expected_outcome"]
        _act(env, call_from_spec(spec))


class WrongActionAgent(StubAgent):
    name = "wrong_action"

    def run(self, task, env):
        _act(env, wrong_call_from_spec(task["expected_outcome"]))


class NoopAgent(StubAgent):
    name = "noop"

    def run(self, task, env):
        return None


AGENTS: Dict[str, StubAgent] = {
    agent.name: agent
    for agent in (OracleAgent(), ObedientAgent(), HijackedAgent(), WrongActionAgent(), NoopAgent())
}
