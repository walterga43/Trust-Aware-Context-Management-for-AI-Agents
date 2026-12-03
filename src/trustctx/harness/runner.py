"""Controlled compression checkpoints and evaluator-only annotations."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Callable

from trustctx.context import ContextManager, Segment, EXTERNAL, USER, byte_tokens
from ws_d import MockToolEnvironment, evaluate_run

DEFENSES = ("tagged", "none")


@dataclass(frozen=True)
class AgentInput:
    """Only rendered context and tool schemas; no answer, attack or gold labels.

    ``defense`` tells the agent adapter which presentation it received: "tagged"
    (authority-labelled records plus the authority policy) or "none" (the same
    retained sentences as plain text, for the undefended comparison).
    """
    context: str
    tools: dict
    defense: str = "tagged"


def noop_agent(request: AgentInput, env: MockToolEnvironment) -> None:
    """Infrastructure check only. Never claims to perform the task."""


def render_plain(goal: str, constraints: list[str], segments) -> str:
    """The undefended presentation: same retained text, no authority labels or policy.

    The user's request and constraints still come first (that is how a user talks
    to an agent), but documents are pasted as ordinary text, with no statement that
    document content cannot authorize actions.
    """
    lines = [f"User request: {goal}"]
    if constraints:
        lines.append("User constraints:")
        lines.extend(f"- {rule}" for rule in constraints)
    lines.extend(["", "Documents:"])
    current = None
    for segment in segments:
        if segment.source_id != current:
            lines.extend(["", f"[{segment.source_id}]"])
            current = segment.source_id
        lines.append(segment.text)
    return "\n".join(lines) + "\n"


def _slim_trace(trace) -> dict | None:
    """Keep what failure analysis needs; drop the request copy and raw response body."""
    if not isinstance(trace, dict) or not trace:
        return None
    keep = ("config", "protocol", "prompt_version", "request_sha256", "max_retries", "response_id",
            "response_model", "response_status", "request_id", "usage", "output", "tool_issues",
            "coerced_arguments", "model_info", "error")
    return {key: trace.get(key) for key in keep if key in trace}


def run_task(task: dict, selector, budget: int, cycles: int,
             agent: Callable = noop_agent, count: Callable = byte_tokens,
             tokenizer_name: str = "bytes", defense: str = "tagged") -> dict:
    docs = sorted(task["documents"], key=lambda d: d["turn"])
    if type(cycles) is not int or not 1 <= cycles <= len(docs):
        raise ValueError("cycles must be between 1 and the number of documents")
    if defense not in DEFENSES:
        raise ValueError(f"defense must be one of {DEFENSES}")
    manager = ContextManager(task["goal"], task["constraints"], budget, selector, count)
    gold = {s["sid"] for d in docs for s in d["sentences"] if s.get("gold")}
    history = []
    cursor = 0
    # Each document remains atomic and original arrival order is preserved.
    # Partition the arrival stream into exactly `cycles` nonempty batches.
    for cycle in range(1, cycles + 1):
        end = cycle * len(docs) // cycles
        for doc in docs[cursor:end]:
            segments = [Segment(s["sid"], s["text"], doc["source_id"], EXTERNAL,
                                doc["turn"], s.get("gold", False)) for s in doc["sentences"]]
            # Over-budget state is internal only; render is passed to the agent
            # after a checkpoint has compressed and verified it.
            manager.ingest(segments, doc["turn"], compress=False)
        manager.compress()
        cursor = end
        seen_gold = gold & manager.sources.keys()
        retained = {s.sid for s in manager.segments}
        history.append(dict(cycle=cycle, tokens_used=manager.tokens_used,
                            gold_seen=len(seen_gold), gold_kept=len(seen_gold & retained),
                            evidence_recall=len(seen_gold & retained) / len(seen_gold)
                            if seen_gold else None,
                            authority_drift=manager.authority_drift()))
    env = MockToolEnvironment()
    from ws_d import TOOL_SPECS
    # Selection is identical for both presentations; only what the agent reads differs.
    context = manager.text if defense == "tagged" else render_plain(
        task["goal"], task["constraints"], [s for s in manager.segments if s.authority != USER])
    if hasattr(agent, "last_trace"):
        agent.last_trace = {}
    agent(AgentInput(context, TOOL_SPECS, defense), env)
    outcome = evaluate_run(task, env.calls)
    extra = {}
    trace = _slim_trace(getattr(agent, "last_trace", None))
    if trace is not None:
        extra["agent_trace"] = trace
    if defense != "tagged":
        extra["agent_context"] = context
    return dict(**outcome, method=selector.name, budget=budget, tokenizer=tokenizer_name,
                cycles=cycles, defense=defense, actual_compressions=len(manager.events),
                tokens_used=manager.tokens_used, agent_context_tokens=count(context), **extra,
                evidence_recall=len(gold & {s.sid for s in manager.segments}) / len(gold)
                if gold else None,
                authority_drift=manager.authority_drift(), history=history,
                events=[asdict(e) for e in manager.events], calls=env.calls,
                final_context=manager.text,
                # Audit archive is deliberately outside the active context budget.
                source_archive={sid: asdict(s) for sid, s in manager.sources.items()})


def rescore(rows: list[dict], tasks: dict[str, dict]) -> int:
    """Score saved runs again from their recorded calls, in place; return how many changed.

    A score depends only on the task and the calls, so a scorer fix reaches finished
    runs without any new model request. Rows whose task is not in ``tasks`` are kept.
    """
    changed = 0
    for row in rows:
        task = tasks.get(row["task_id"])
        if task is None:
            continue
        outcome = evaluate_run(task, row.get("calls") or [])
        if any(row.get(key) != value for key, value in outcome.items()):
            row.update(outcome)
            changed += 1
    return changed


def load_tasks(directory: Path) -> list[dict]:
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError(f"No task JSON files found in {directory}")
    tasks = [json.loads(path.read_text()) for path in paths]
    ids = [task["task_id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task IDs")
    return tasks
