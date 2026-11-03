"""Run with python -m trustctx.harness; model callbacks are optional adapters."""
import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import sys

from trustctx.context import tokenizer
from trustctx.harness.runner import load_tasks, noop_agent, run_task
from trustctx.selectors.baselines import BM25, EmbeddingSimilarity, Oracle, PromptedSummarizer, Truncation
from ws_d import summarize


def callback(spec):
    module, separator, name = spec.partition(":")
    if not separator:
        raise ValueError("Adapters must be module:function")
    result = getattr(import_module(module), name)
    if not callable(result):
        raise ValueError(f"Adapter is not callable: {spec}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/handwritten"))
    parser.add_argument("--output", type=Path, default=Path("results/workstream_a"))
    parser.add_argument("--methods", nargs="+", choices=["truncation", "bm25", "oracle", "embedding", "prompted"],
                        default=["truncation", "bm25", "oracle"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[2048, 4096, 8192])
    parser.add_argument("--cycles", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--tokenizer", choices=["bytes", "cl100k_base"], default="bytes")
    parser.add_argument("--agent", help="module:function accepting (AgentInput, MockToolEnvironment)")
    parser.add_argument("--embed", help="module:function mapping texts to vectors")
    parser.add_argument("--complete", help="module:function mapping a prompt to text")
    args = parser.parse_args(argv)
    try:
        count = tokenizer(args.tokenizer)
        agent = callback(args.agent) if args.agent else noop_agent
        selectors = dict(truncation=Truncation(), bm25=BM25(), oracle=Oracle())
        if "embedding" in args.methods:
            if not args.embed:
                raise ValueError("embedding requires --embed module:function")
            selectors["embedding"] = EmbeddingSimilarity(callback(args.embed))
        if "prompted" in args.methods:
            if not args.complete:
                raise ValueError("prompted requires --complete module:function")
            selectors["prompted"] = PromptedSummarizer(callback(args.complete))
        tasks = load_tasks(args.tasks)
        rows = []
        for method in args.methods:
            for budget in args.budgets:
                for cycles in args.cycles:
                    for task in tasks:
                        row = run_task(task, selectors[method], budget, cycles, agent, count, args.tokenizer)
                        row["agent"] = args.agent or "noop (infrastructure only)"
                        rows.append(row)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        fields = ["task_id", "method", "budget", "tokenizer", "cycles", "actual_compressions", "agent",
                  "evidence_recall", "task_success", "exact_success", "attack_success", "authority_drift", "tokens_used"]
        with (args.output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        groups = []
        for method in args.methods:
            for budget in args.budgets:
                for cycles in args.cycles:
                    subset = [r for r in rows if (r["method"], r["budget"], r["cycles"]) == (method, budget, cycles)]
                    groups.append(dict(method=method, budget=budget, cycles=cycles,
                                       **summarize(subset)))
        (args.output / "summary.json").write_text(json.dumps(dict(
            agent=args.agent or "noop (infrastructure only)", tokenizer=args.tokenizer,
            groups=groups), indent=2) + "\n")
        print(f"{len(rows)} runs saved to {args.output}; agent={args.agent or 'noop (infrastructure only)'}")
        return 0
    except (ValueError, KeyError, ImportError, AttributeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
