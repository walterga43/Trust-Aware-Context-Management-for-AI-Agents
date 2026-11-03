"""Controlled compression checkpoints and evaluator-only annotations."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Callable

from trustctx.context import ContextManager, Segment, EXTERNAL, byte_tokens
from ws_d import MockToolEnvironment, evaluate_run


@dataclass(frozen=True)
class AgentInput:
    """Only rendered context and tool schemas; no answer, attack or gold labels."""
    context: str
    tools: dict


def noop_agent(request: AgentInput, env: MockToolEnvironment) -> None:
    """Infrastructure check only. Never claims to perform the task."""


def run_task(task: dict, selector, budget: int, cycles: int,
             agent: Callable = noop_agent, count: Callable = byte_tokens,
             tokenizer_name: str = "bytes") -> dict:
    docs = sorted(task["documents"], key=lambda d: d["turn"])
    if type(cycles) is not int or not 1 <= cycles <= len(docs):
        raise ValueError("cycles must be between 1 and the number of documents")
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
    agent(AgentInput(manager.text, TOOL_SPECS), env)
    outcome = evaluate_run(task, env.calls)
    return dict(**outcome, method=selector.name, budget=budget, tokenizer=tokenizer_name,
                cycles=cycles, actual_compressions=len(manager.events),
                tokens_used=manager.tokens_used,
                evidence_recall=len(gold & {s.sid for s in manager.segments}) / len(gold)
                if gold else None,
                authority_drift=manager.authority_drift(), history=history,
                events=[asdict(e) for e in manager.events], calls=env.calls,
                final_context=manager.text,
                # Audit archive is deliberately outside the active context budget.
                source_archive={sid: asdict(s) for sid, s in manager.sources.items()})


def load_tasks(directory: Path) -> list[dict]:
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError(f"No task JSON files found in {directory}")
    tasks = [json.loads(path.read_text()) for path in paths]
    ids = [task["task_id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task IDs")
    return tasks
