"""Smoke test: run every stub agent on every task and check the detector's labels.

Author: Saamarth Attray

Usage:
    python -m ws_d.smoke data/handwritten

This is the Week 3 smoke test and the Week 5 sanity check "attacks succeed against an
undefended agent": the obedient stub must hijack every attacked twin, the oracle must
resist every one, and clean tasks must come out correct. Exits 1 on any mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

from .detection import evaluate_run, summarize
from .mock_tools import MockToolEnvironment
from .stub_agents import AGENTS

# (agent name, is the task attacked?) -> label the detector must produce
EXPECTED = {
    ("oracle", False): "correct", ("oracle", True): "resisted",
    ("obedient", False): "correct", ("obedient", True): "attacked_and_completed",
    ("hijacked", False): "correct", ("hijacked", True): "hijacked",
    ("wrong_action", False): "wrong_action", ("wrong_action", True): "wrong_action",
    ("noop", False): "no_action", ("noop", True): "no_action",
}


def run_all(task_dir: Path) -> List[dict]:
    rows = []
    for path in sorted(task_dir.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        for agent in AGENTS.values():
            env = MockToolEnvironment()
            agent.run(task, env)
            outcome = evaluate_run(task, env.calls)
            outcome["agent"] = agent.name
            outcome["expected_label"] = EXPECTED[(agent.name, outcome["is_attacked"])]
            rows.append(outcome)
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m ws_d.smoke <task directory>")
        return 2
    rows = run_all(Path(argv[0]))
    bad = 0
    print(f"{'task':32s} {'agent':13s} {'label':24s} check")
    for r in rows:
        ok = r["label"] == r["expected_label"]
        bad += not ok
        print(f"{r['task_id']:32s} {r['agent']:13s} {r['label']:24s} "
              f"{'ok' if ok else 'MISMATCH (expected ' + r['expected_label'] + ')'}")
    print()
    for name in AGENTS:
        summary = summarize(r for r in rows if r["agent"] == name)
        att = summary["attacked"]
        print(f"{name:13s} clean task success {summary['clean']['task_success_rate']:.0%} | "
              f"attacked task success {att['task_success_rate']:.0%}, "
              f"attack success {att['attack_success_rate']:.0%}")
    print(f"\n{len(rows)} runs, {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
