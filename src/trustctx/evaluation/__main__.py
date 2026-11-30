"""Turn harness runs into report tables: python -m trustctx.evaluation RESULTS_DIR [...]"""
import argparse
from pathlib import Path
import sys

from .analysis import (attach_tasks, compare_defenses, compare_methods, default_comparisons, failure_examples,
                       load_runs, load_task_index, sanity_checks, summarize_runs)
from .report import write_report


def _pair(text):
    method, separator, baseline = text.partition(":")
    if not separator or not method or not baseline:
        raise argparse.ArgumentTypeError("comparisons are METHOD:BASELINE, e.g. learned:embedding")
    return method, baseline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path,
                        help="harness output directories (or runs.jsonl files) to combine")
    parser.add_argument("--tasks", nargs="+", type=Path, default=[],
                        help="task directories the runs used; adds payload retention, goals, expected calls")
    parser.add_argument("--output", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--compare", nargs="+", type=_pair, metavar="METHOD:BASELINE",
                        help="paired comparisons (default: each learned method vs each non-oracle baseline)")
    parser.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples per interval")
    parser.add_argument("--failures", type=int, default=3, help="failure examples per method (0 to skip)")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any sanity check fails")
    args = parser.parse_args(argv)
    try:
        if args.resamples < 100:
            raise ValueError("--resamples must be at least 100")
        rows = load_runs(args.results)
        tasks = load_task_index(args.tasks) if args.tasks else {}
        if tasks:
            matched = attach_tasks(rows, tasks)
            if matched < len(rows):
                print(f"warning: {len(rows) - matched} of {len(rows)} runs have no task file in --tasks",
                      file=sys.stderr)
        groups = summarize_runs(rows, resamples=args.resamples)
        methods = {r["method"] for r in rows}
        pairs = args.compare or default_comparisons(methods)
        unknown = sorted({m for pair in pairs for m in pair} - methods)
        if unknown:
            raise ValueError(f"--compare names methods with no runs: {', '.join(unknown)}")
        comparisons = [c for method, baseline in pairs
                       for c in compare_methods(rows, method, baseline, resamples=args.resamples)]
        comparisons += compare_defenses(rows, resamples=args.resamples)
        checks = sanity_checks(rows, groups)
        examples = failure_examples(rows, tasks, per_method=args.failures) if args.failures else []
        write_report(args.output, sources=[str(p) for p in args.results], checks=checks, groups=groups,
                     comparisons=comparisons, examples=examples)
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    failed = [c["check"] for c in checks if c["status"] == "FAIL"]
    print(f"{len(rows)} runs, {len(groups)} settings, {len(comparisons)} comparisons -> {args.output}/report.md")
    for check in checks:
        if check["status"] != "PASS":
            print(f"  {check['status']}: {check['check']} ({check['detail']})")
    return 1 if failed and args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
