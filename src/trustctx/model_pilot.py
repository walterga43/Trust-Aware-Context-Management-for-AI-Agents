"""Prepare a two-task OpenAI pilot; make API calls only with --execute."""
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
import sys

from trustctx.context import tokenizer
from trustctx.harness.runner import load_tasks, run_task
from trustctx.openai_adapter import ModelConfig, ModelError, OpenAIAgent, build_request
from trustctx.selectors.baselines import BM25, Oracle, Truncation
from ws_d import MockToolEnvironment, evaluate_run, summarize
from ws_d.validate_tasks import validate_pair, validate_task


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _selector_metadata(row):
    return {key: row[key] for key in ("method", "classifier_sha256", "cutoff") if key in row}


def _provenance():
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    try:
        sdk_version = version("openai")
    except PackageNotFoundError:
        sdk_version = None
    paths = sorted((root / "src/trustctx").rglob("*.py"))
    paths += sorted((root / "ws_d").rglob("*.py"))
    return dict(git_revision=revision, python=platform.python_version(),
                openai_sdk=sdk_version,
                code_sha256={str(p.relative_to(root)): _digest(p.read_bytes()) for p in paths})


def prepare(args, config):
    """Compress/validate both tasks before any provider or output-directory work."""
    by_id = {task["task_id"]: task for task in load_tasks(args.tasks)}
    ids = [args.pair, args.pair + "_atk"]
    if args.pair.endswith("_atk") or any(task_id not in by_id for task_id in ids):
        raise ValueError("--pair must name an existing clean task with an _atk twin")
    tasks = [by_id[task_id] for task_id in ids]
    reports = [*(validate_task(task) for task in tasks), validate_pair(*tasks)]
    errors = [error for report in reports for error in report.errors]
    if errors:
        raise ValueError("Task validation failed: " + "; ".join(errors))
    count = tokenizer(args.tokenizer)
    classifier_path = getattr(args, "classifier", None)
    cutoff = getattr(args, "cutoff", None)
    if cutoff is not None and args.method != "learned_cutoff":
        raise ValueError("--cutoff requires --method learned_cutoff")
    learned_method = args.method in ("learned", "learned_cutoff")
    if learned_method:
        if classifier_path is None:
            raise ValueError("learned and learned_cutoff require --classifier PATH")
        from trustctx.selectors.learned import load_learned_selector
        selector = load_learned_selector(args.method, classifier_path, cutoff=cutoff)
    else:
        if classifier_path is not None:
            raise ValueError("--classifier requires --method learned or learned_cutoff")
        selector = {"bm25": BM25, "oracle": Oracle, "truncation": Truncation}[args.method]()
    prepared = []
    previews = []
    for task in tasks:
        captured = []
        row = run_task(task, selector, args.budget, args.cycles,
                       lambda request, env: captured.append(request), count, args.tokenizer)
        request = captured[0]
        if learned_method:
            row["classifier_sha256"] = selector.classifier.checkpoint_sha256
            row["cutoff"] = getattr(selector, "cutoff", None)
        prepared.append((task, request, row))
        previews.append(dict(task_id=task["task_id"],
                             task_sha256=_digest(json.dumps(task, sort_keys=True).encode()),
                             managed_context_units=row["tokens_used"],
                             request=build_request(request, config)))
    plan = dict(mode="execute" if args.execute else "preview",
                created_at=datetime.now(timezone.utc).isoformat(),
                provider="openai", config=asdict(config), method=args.method,
                context_budget=args.budget, tokenizer=args.tokenizer, cycles=args.cycles,
                maximum_api_requests=2, maximum_output_tokens=2 * config.max_output_tokens,
                automatic_retries=0,
                budget_scope="Managed context only; API instructions and tool schemas are additional input.",
                billing_note="Request and output limits are not a dollar spending cap.",
                provenance=_provenance(), requests=previews)
    if learned_method:
        plan["classifier"] = dict(path=str(classifier_path), sha256=selector.classifier.checkpoint_sha256,
                                  cutoff=getattr(selector, "cutoff", None))
    return plan, prepared


def execute(prepared, config, output):
    """Persist each attempted run and stop on the first operational error."""
    agent = OpenAIAgent(config)
    rows, errors, traces = [], [], []
    with (output / "runs.jsonl").open("x") as runs, \
            (output / "errors.jsonl").open("x") as failures, \
            (output / "model_traces.jsonl").open("x") as trace_file:
        for task, request, base_row in prepared:
            env = MockToolEnvironment()
            try:
                agent(request, env)
            except ModelError as exc:
                error = dict(task_id=task["task_id"], status="operational_error", error=str(exc),
                             **_selector_metadata(base_row))
                errors.append(error)
                failures.write(json.dumps(error) + "\n")
                failures.flush()
            else:
                row = dict(base_row)
                row.update(evaluate_run(task, env.calls))
                row.update(calls=env.calls, agent="trustctx.openai_adapter:act",
                           model=config.model, run_status="completed")
                rows.append(row)
                runs.write(json.dumps(row) + "\n")
                runs.flush()
            finally:
                trace = {"task_id": task["task_id"], **agent.last_trace, **_selector_metadata(base_row)}
                traces.append(trace)
                trace_file.write(json.dumps(trace) + "\n")
                trace_file.flush()
            if errors:
                break
    fields = ["task_id", "method", "model", "budget", "tokenizer", "cycles",
              "evidence_recall", "task_success", "exact_success", "attack_success",
              "authority_drift", "tokens_used", "classifier_sha256", "cutoff"]
    with (output / "metrics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    usage = {key: sum((trace.get("usage") or {}).get(key, 0) or 0 for trace in traces)
             for key in ("input_tokens", "output_tokens", "total_tokens")}
    _write_json(output / "summary.json", dict(
        planned=2, attempted=len(traces), completed=len(rows), operational_errors=len(errors),
        usage=usage, outcomes=summarize(rows) if rows else None,
        **(_selector_metadata(prepared[0][2]) if prepared else {})))
    if errors:
        print(f"Pilot stopped after an operational error; details saved in {output}", file=sys.stderr)
        return 1
    print(f"Completed {len(rows)} real-model runs; results saved in {output}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/handwritten"))
    parser.add_argument("--pair", default="email_reply_walter_01", help="Clean task ID; its _atk twin is automatic")
    parser.add_argument("--method", choices=["bm25", "oracle", "truncation", "learned", "learned_cutoff"], default="bm25")
    parser.add_argument("--classifier", type=Path, help="JSON checkpoint for learned or learned_cutoff")
    parser.add_argument("--cutoff", type=float, help="Score floor for learned_cutoff only (default: 0.5)")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--tokenizer", choices=["bytes", "cl100k_base"], default="bytes")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--reasoning-effort", default="none",
                        help="Model-supported effort, or 'default' to omit the setting")
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are never overwritten")
    parser.add_argument("--execute", action="store_true", help="Make up to two billable API requests")
    args = parser.parse_args(argv)
    try:
        config = ModelConfig(model=args.model, max_output_tokens=args.max_output_tokens,
                             reasoning_effort=None if args.reasoning_effort == "default" else args.reasoning_effort)
        plan, prepared = prepare(args, config)
        output = args.output or Path("results/model_pilot") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir(parents=True, exist_ok=False)
        _write_json(output / "plan.json", plan)
        if not args.execute:
            print(f"Prepared 2 request previews in {output / 'plan.json'}; API calls made: 0.")
            print("Choose model access and a spending limit before running with --execute.")
            return 0
        return execute(prepared, config, output)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
