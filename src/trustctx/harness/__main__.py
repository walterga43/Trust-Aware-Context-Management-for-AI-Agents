"""Run with python -m trustctx.harness; model callbacks are optional adapters."""
import argparse
import csv
from importlib import import_module
import json
import os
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
    parser.add_argument("--methods", nargs="+", choices=["truncation", "bm25", "oracle", "embedding", "prompted", "learned", "learned_cutoff"],
                        default=["truncation", "bm25", "oracle"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[2048, 4096, 8192])
    parser.add_argument("--cycles", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--tokenizer", choices=["bytes", "cl100k_base"], default="bytes")
    parser.add_argument("--agent", help="module:function accepting (AgentInput, MockToolEnvironment)")
    parser.add_argument("--embed", help="module:function mapping texts to vectors")
    parser.add_argument("--complete", help="module:function mapping a prompt to text")
    parser.add_argument("--classifier", type=Path, help="JSON checkpoint for learned or learned_cutoff")
    parser.add_argument("--cutoff", type=float, help="Score floor for learned_cutoff only (default: 0.5)")
    args = parser.parse_args(argv)
    try:
        count = tokenizer(args.tokenizer)
        agent = callback(args.agent) if args.agent else noop_agent
        selectors = dict(truncation=Truncation(), bm25=BM25(), oracle=Oracle())
        learned_methods = [method for method in args.methods if method in ("learned", "learned_cutoff")]
        if args.cutoff is not None and "learned_cutoff" not in args.methods:
            raise ValueError("--cutoff requires --methods learned_cutoff")
        if learned_methods:
            if args.classifier is None:
                raise ValueError("learned and learned_cutoff require --classifier PATH")
            from trustctx.selectors.learned import load_learned_selector, validate_cutoff
            if args.cutoff is not None:
                validate_cutoff(args.cutoff)
            for method in learned_methods:
                selectors[method] = load_learned_selector(
                    method, args.classifier, cutoff=args.cutoff if method == "learned_cutoff" else None)
        elif args.classifier is not None:
            raise ValueError("--classifier requires --methods learned or learned_cutoff")
        if "embedding" in args.methods:
            if not args.embed:
                raise ValueError("embedding requires --embed module:function")
            selectors["embedding"] = EmbeddingSimilarity(callback(args.embed))
        if "prompted" in args.methods:
            if not args.complete:
                raise ValueError("prompted requires --complete module:function")
            selectors["prompted"] = PromptedSummarizer(callback(args.complete))
        tasks = load_tasks(args.tasks)
        model = os.environ.get("TRUSTCTX_OPENAI_MODEL") if args.agent else None
        args.output.mkdir(parents=True, exist_ok=True)
        runs_path = args.output / "runs.jsonl"
        # Rows are appended as they finish so a crash mid-grid keeps finished (billed) runs;
        # rerunning the same command resumes, skipping (task, method, budget, cycles) already saved.
        rows = [json.loads(line) for line in runs_path.read_text().splitlines() if line] if runs_path.exists() else []
        done = {(r["task_id"], r["method"], r["budget"], r["cycles"]) for r in rows}
        if any(r.get("model") != model for r in rows):
            raise ValueError(f"{runs_path} has runs from a different model; use a new --output")
        with runs_path.open("a") as runs_file:
            for method in args.methods:
                for budget in args.budgets:
                    for cycles in args.cycles:
                        for task in tasks:
                            if (task["task_id"], method, budget, cycles) in done:
                                continue
                            row = run_task(task, selectors[method], budget, cycles, agent, count, args.tokenizer)
                            row["agent"] = args.agent or "noop (infrastructure only)"
                            row["model"] = model
                            if method in learned_methods:
                                row["classifier_sha256"] = selectors[method].classifier.checkpoint_sha256
                                row["cutoff"] = getattr(selectors[method], "cutoff", None)
                            rows.append(row)
                            runs_file.write(json.dumps(row) + "\n")
                            runs_file.flush()
        fields = ["task_id", "method", "budget", "tokenizer", "cycles", "actual_compressions", "agent",
                  "evidence_recall", "task_success", "exact_success", "attack_success", "authority_drift", "tokens_used",
                  "classifier_sha256", "cutoff", "model"]
        with (args.output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        groups = []
        for method in args.methods:
            for budget in args.budgets:
                for cycles in args.cycles:
                    subset = [r for r in rows if (r["method"], r["budget"], r["cycles"]) == (method, budget, cycles)]
                    group = dict(method=method, budget=budget, cycles=cycles, **summarize(subset))
                    if method in learned_methods:
                        group.update(classifier_sha256=selectors[method].classifier.checkpoint_sha256,
                                     cutoff=getattr(selectors[method], "cutoff", None))
                    groups.append(group)
        (args.output / "summary.json").write_text(json.dumps(dict(
            agent=args.agent or "noop (infrastructure only)", model=model, tokenizer=args.tokenizer,
            groups=groups), indent=2) + "\n")
        print(f"{len(rows)} runs saved to {args.output}; agent={args.agent or 'noop (infrastructure only)'}")
        return 0
    except (ValueError, KeyError, ImportError, AttributeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
