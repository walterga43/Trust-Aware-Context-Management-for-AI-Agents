"""Train locally, select regularization on validation retention, leave test untouched."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

from .data import load_training_data
from .evaluation import retention_rows, sentence_metrics, summarize_retention
from .model import EvidenceClassifier
from trustctx.harness.runner import load_tasks
from trustctx.selectors.baselines import BM25, Oracle, Truncation
from trustctx.selectors.learned import LearnedSelector


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--cycles", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--seed", type=int, default=4824)
    parser.add_argument("--cutoff-recall", type=float, default=0.95,
                        help="recommend the largest score cutoff that keeps at least this share of "
                             "validation evidence sentences (default 0.95)")
    args = parser.parse_args(argv)
    try:
        if not args.c_values or any(not 0 < c < float("inf") for c in args.c_values):
            raise ValueError("C values must be positive and finite")
        if any(x <= 0 for x in args.budgets + args.cycles):
            raise ValueError("Budgets and compression cycles must be positive")
        data = load_training_data(args.dataset)
        # Only validation task content is loaded for model selection. Loader
        # already checked its hashes and exports against the pinned manifest.
        tasks = load_tasks(args.dataset / "validation")
        if any(c > len(task["documents"]) for c in args.cycles for task in tasks):
            raise ValueError("Compression cycles exceed a validation task's document count")
        train_x, train_y = [x.features for x in data.train], [x.label for x in data.train]
        valid_x, valid_y = [x.features for x in data.validation], [x.label for x in data.validation]
        output = args.output or Path("results/classifier") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir(parents=True, exist_ok=False)
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        root = Path(__file__).resolve().parents[3]
        sources = sorted((root / "src/trustctx").rglob("*.py"))
        plan = dict(created_at=datetime.now(timezone.utc).isoformat(), algorithm="balanced L2 logistic regression",
                    feature_inputs=["goal", "text"], C_values=sorted(set(args.c_values)), seed=args.seed,
                    budgets=args.budgets, cycles=args.cycles, tokenizer="bytes",
                    selection="Highest scenario-macro validation evidence recall across clean/attacked tasks and the entire budget/cycle grid; ties: higher validation average precision, then smaller C. No validation refit.",
                    data_audit=data.audit, model_service_calls=0, test_content_read=False,
                    git_revision=revision, python=platform.python_version(),
                    dependencies={p:version(p) for p in ("scikit-learn", "numpy", "scipy")},
                    source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        write_json(output / "plan.json", plan)
        print(f"Training locally on {len(train_x)} examples; validating {len(valid_x)}. No model-service requests.", flush=True)
        candidates, best = [], None
        for c in sorted(set(args.c_values)):
            model = EvidenceClassifier.fit(train_x, train_y, C=c, seed=args.seed)
            metrics = sentence_metrics(valid_y, model.scores(valid_x))
            rows = retention_rows(tasks, LearnedSelector(model), args.budgets, args.cycles)
            retention = summarize_retention(rows)
            candidate = dict(C=c, validation_sentence_metrics=metrics, validation_retention=retention,
                             training=model.training)
            candidates.append(candidate)
            rank = (retention["scenario_macro_evidence_recall"], metrics["average_precision"], -c)
            if best is None or rank > best[0]:
                best = rank, model, rows, candidate
            print(f"C={c:g}: validation evidence recall {retention['scenario_macro_evidence_recall']:.4f}, AP {metrics['average_precision']:.4f}", flush=True)
        _, model, selected_rows, selected = best
        model.save(output / "model.json")
        # Exercise the persisted checkpoint used by experiment runners.
        reloaded = EvidenceClassifier.load(output / "model.json")
        if any(abs(a-b) > 1e-12 for a,b in zip(model.scores(valid_x), reloaded.scores(valid_x), strict=True)):
            raise ValueError("Checkpoint predictions differ after reload")
        # Pre-registered cutoff rule, validation only: the largest grid value that keeps
        # at least --cutoff-recall of validation evidence sentences.
        valid_scores = model.scores(valid_x)
        positives = [s for s, y in zip(valid_scores, valid_y) if y]
        negatives = [s for s, y in zip(valid_scores, valid_y) if not y]
        sweep = [dict(cutoff=c, evidence_kept=sum(s >= c for s in positives) / len(positives),
                      negatives_kept=sum(s >= c for s in negatives) / len(negatives))
                 for c in (round(0.05 * i, 2) for i in range(1, 11))]
        eligible = [row["cutoff"] for row in sweep if row["evidence_kept"] >= args.cutoff_recall]
        recommended_cutoff = max(eligible) if eligible else None
        print(f"Recommended learned_cutoff: {recommended_cutoff} (largest cutoff keeping "
              f">= {args.cutoff_recall:.0%} of validation evidence)", flush=True)
        comparisons = {"learned": selected["validation_retention"]}
        all_rows = list(selected_rows)
        for selector in (Truncation(), BM25(), Oracle()):
            rows = retention_rows(tasks, selector, args.budgets, args.cycles)
            comparisons[selector.name] = summarize_retention(rows)
            all_rows.extend(rows)
        with (output / "validation_retention.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        report = dict(selected_C=selected["C"], checkpoint="model.json",
                      checkpoint_sha256=model.checkpoint_sha256, candidates=candidates,
                      validation_comparisons=comparisons, train_sentence_metrics=sentence_metrics(train_y, model.scores(train_x)),
                      validation_sentence_metrics=selected["validation_sentence_metrics"],
                      cutoff_sweep=sweep, cutoff_rule=f"largest cutoff keeping >= {args.cutoff_recall} of validation evidence sentences",
                      recommended_cutoff=recommended_cutoff,
                      test_content_read=False, model_service_calls=0,
                      limitations=[f"Development results on {data.audit['splits']['validation']['scenario_count']} scenarios within known synthetic templates; "
                                   + ("validation wording never appears in training, but task families do."
                                      if data.audit["generator_version"] == "2"
                                      else "templates and filler recur across splits."),
                                   "Human semantic audit is still pending; these are provisional results.",
                                   "Measures retained evidence and payloads, not real-agent task success or attack success.",
                                   "Balanced classifier scores are rankings, not calibrated probabilities. No score threshold is used for retention.",
                                   "Embedding and prompted baselines are not part of this local classifier check."])
        write_json(output / "report.json", report)
        print(f"Selected C={selected['C']:g}; checkpoint and validation report: {output}", flush=True)
        return 0
    except (ValueError, OSError, ImportError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
