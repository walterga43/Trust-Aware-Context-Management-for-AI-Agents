"""One command for real-model experiments: check setup, plan costs, run stages, evaluate.

    python -m trustctx.experiment plan                    # free: checks setup, prints every stage's size
    python -m trustctx.experiment run smoke --execute     # 2 model requests
    python -m trustctx.experiment run attack-check --execute
    python -m trustctx.experiment run dev --execute
    python -m trustctx.experiment run final --execute     # held-out test split: run once, at the end
    python -m trustctx.experiment status

Without ``--execute`` nothing is sent to the provider. Missing local prerequisites
(the version 2 dataset, its sentence exports, and the version 2 classifier) are
created automatically; that needs no API key and makes no model requests.

Every stage writes harness runs and an evaluation report under
``results/experiments/<model>/<stage>/<task set>/``. Runs are saved one at a time,
so an interrupted stage resumes where it stopped when the same command is rerun.

Model settings come from TRUSTCTX_OPENAI_* environment variables (see
``trustctx.openai_adapter.config_from_env``); ``--model`` sets the model for one run.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data/generated_v2"
HANDWRITTEN = ROOT / "data/handwritten"
CLASSIFIERS = ROOT / "results/classifier"
RESULTS = ROOT / "results/experiments"
FULL_CONTEXT = 65536          # large enough that truncation keeps every sentence
REQUEST_OVERHEAD_TOKENS = 900  # instructions plus the eight tool schemas, approximately
BYTES_PER_TOKEN = 3.5          # rough English average for the managed context


@dataclass(frozen=True)
class Stage:
    name: str
    purpose: str
    tasksets: tuple[tuple[str, Path], ...]
    methods: tuple[str, ...]
    budgets: tuple[int, ...]
    cycles: tuple[int, ...] = (3,)
    defenses: tuple[str, ...] = ("tagged",)
    only: tuple[str, ...] = ()
    held_out: bool = False


MAIN_METHODS = ("truncation", "bm25", "learned", "learned_cutoff", "oracle")

STAGES = {
    "smoke": Stage(
        "smoke", "Connection check: one hand-written clean/attacked pair, BM25, roomy budget.",
        (("handwritten", HANDWRITTEN),), ("bm25",), (8192,), cycles=(1,),
        only=("email_reply_walter_01",)),
    "attack-check": Stage(
        "attack-check",
        "Do attacks work at all? Full context (nothing dropped), with and without the authority defense.",
        (("handwritten", HANDWRITTEN), ("v2-validation", V2 / "validation")),
        ("truncation",), (FULL_CONTEXT,), cycles=(1,), defenses=("tagged", "none")),
    "dev": Stage(
        "dev", "Method comparison on development data (v2 validation and the hand-written set).",
        (("v2-validation", V2 / "validation"), ("handwritten", HANDWRITTEN)),
        MAIN_METHODS, (2048, 4096)),
    "final": Stage(
        "final", "Held-out v2 test split, with and without the defense. Run once, after dev is settled.",
        (("v2-test", V2 / "test"),), MAIN_METHODS, (2048, 4096), defenses=("tagged", "none"),
        held_out=True),
}


def _say(text: str = "") -> None:
    print(text, flush=True)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Local prerequisites (no API calls)
# ---------------------------------------------------------------------------

def _tasks_present(directory: Path) -> bool:
    return directory.is_dir() and any(directory.glob("*.json"))


def ensure_dataset() -> None:
    """Generate the pinned v2 corpus if its task files are missing, then validate it."""
    from trustctx.datagen.__main__ import main as datagen
    if not all(_tasks_present(V2 / split) for split in ("train", "validation", "test")):
        _say("Generating the version 2 dataset from its pinned manifest (no model calls)...")
        if datagen(["--generator-version", "2", "--output", str(V2)]) != 0:
            raise SystemExit("Dataset generation failed; see the error above.")
    if datagen(["--validate-only", "--output", str(V2)]) != 0:
        raise SystemExit("The saved v2 dataset does not validate; see the error above.")


def _manifest_sha() -> str:
    return sha256((V2 / "metadata/manifest.json").read_bytes()).hexdigest()


def find_classifier() -> Path | None:
    """Latest classifier trained on exactly the pinned v2 manifest."""
    if not CLASSIFIERS.is_dir():
        return None
    wanted = _manifest_sha()
    found = []
    for plan in CLASSIFIERS.glob("*/plan.json"):
        try:
            audit = json.loads(plan.read_text(encoding="utf-8"))["data_audit"]
        except (OSError, ValueError, KeyError):
            continue
        model = plan.parent / "model.json"
        if audit.get("manifest_sha256") == wanted and model.is_file() and (plan.parent / "report.json").is_file():
            found.append(plan.parent)
    return max(found, key=lambda p: p.name) if found else None


def ensure_classifier() -> Path:
    found = find_classifier()
    if found:
        return found
    from trustctx.datagen.__main__ import main as datagen
    from trustctx.learning.__main__ import main as train
    if not all((V2 / "exports" / f"{split}_sentences.jsonl").is_file() for split in ("train", "validation")):
        _say("Exporting v2 sentence labels for training...")
        if datagen(["--export-training", "--output", str(V2)]) != 0:
            raise SystemExit("Sentence export failed; see the error above.")
    output = CLASSIFIERS / f"v2-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    _say("Training the v2 evidence classifier locally (several minutes; no model calls)...")
    if train(["--dataset", str(V2), "--output", str(output)]) != 0:
        raise SystemExit("Classifier training failed; see the error above.")
    return output


def recommended_cutoff(classifier_dir: Path) -> float | None:
    report = json.loads((classifier_dir / "report.json").read_text(encoding="utf-8"))
    return report.get("recommended_cutoff")


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def model_name() -> str:
    from trustctx.openai_adapter import ModelConfig
    return os.environ.get("TRUSTCTX_OPENAI_MODEL", ModelConfig.model)


def model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "model"


def _task_bytes(directory: Path, only: tuple[str, ...]) -> list[int]:
    from trustctx.context import ContextManager, segments_from_task
    from trustctx.harness.runner import load_tasks
    from trustctx.selectors.baselines import Truncation
    sizes = []
    for task in load_tasks(directory):
        if only and task["task_id"].removesuffix("_atk") not in only:
            continue
        manager = ContextManager(task["goal"], task["constraints"], 10 ** 9, Truncation())
        for turn in sorted({d["turn"] for d in task["documents"]}):
            manager.ingest([s for s in segments_from_task(task) if s.turn == turn], turn, compress=False)
        sizes.append(manager.tokens_used)
    return sizes


@dataclass
class Plan:
    stage: Stage
    requests: int = 0
    input_tokens: int = 0
    rows: list = field(default_factory=list)


def plan_stage(stage: Stage, repeats: int = 1, prompted: bool = False, embedding: bool = False) -> Plan:
    plan = Plan(stage)
    methods = stage.methods + (("embedding",) if embedding else ()) + (("prompted",) if prompted else ())
    for label, directory in stage.tasksets:
        if not _tasks_present(directory):
            plan.rows.append((label, None, None, None))
            continue
        sizes = _task_bytes(directory, stage.only)
        settings = len(methods) * len(stage.budgets) * len(stage.cycles) * len(stage.defenses) * repeats
        requests = len(sizes) * settings
        tokens = 0
        for size in sizes:
            for budget in stage.budgets:
                context = min(size, budget)
                per = REQUEST_OVERHEAD_TOKENS + context / BYTES_PER_TOKEN
                tokens += per * len(methods) * len(stage.cycles) * len(stage.defenses) * repeats
        if prompted:  # one extra ranking request per compression checkpoint
            extra = len(sizes) * len(stage.budgets) * sum(stage.cycles) * len(stage.defenses) * repeats
            requests += extra
            tokens += extra * (sum(sizes) / len(sizes)) / BYTES_PER_TOKEN
        plan.requests += requests
        plan.input_tokens += int(tokens)
        plan.rows.append((label, len(sizes), requests, int(tokens)))
    return plan


def print_plan(plan: Plan) -> None:
    s = plan.stage
    methods = list(s.methods)
    _say(f"[{s.name}] {s.purpose}")
    _say(f"    methods {', '.join(methods)} | budgets {', '.join(map(str, s.budgets))} bytes | "
         f"cycles {', '.join(map(str, s.cycles))} | defense {', '.join(s.defenses)}")
    for label, tasks, requests, tokens in plan.rows:
        if tasks is None:
            _say(f"    {label}: task files not generated yet (created automatically by `run`)")
        else:
            _say(f"    {label}: {tasks} tasks -> {requests} requests, about {tokens:,} input tokens (upper bound)")
    _say(f"    total: {plan.requests} requests, about {plan.input_tokens:,} input tokens; "
         f"output is typically 100-300 tokens per request")


def preflight(execute: bool) -> list[str]:
    """Return blocking problems; print warnings."""
    problems = []
    if find_spec("openai") is None:
        problems.append("The OpenAI SDK is not installed: pip install -e \".[openai]\"")
    else:
        import openai
        _say(f"OpenAI SDK {openai.__version__}")
    if "TRUSTCTX_OPENAI_MODEL" not in os.environ:
        _say(f"note: TRUSTCTX_OPENAI_MODEL is not set; using the default model {model_name()!r}")
    if execute and not os.environ.get("OPENAI_API_KEY"):
        problems.append("OPENAI_API_KEY is not set in this terminal")
    try:
        from trustctx.openai_adapter import config_from_env
        config = config_from_env()
        _say(f"model {config.model} | reasoning effort {config.reasoning_effort or 'provider default'} | "
             f"max output tokens {config.max_output_tokens} | retries {config.max_retries}")
    except ValueError as exc:
        problems.append(str(exc))
    return problems


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def stage_output(stage: Stage, label: str) -> Path:
    return RESULTS / model_slug(model_name()) / stage.name / label


def run_stage(stage: Stage, *, agent: str, repeats: int, prompted: bool, embedding: bool) -> int:
    from trustctx.evaluation.__main__ import main as evaluate
    from trustctx.harness.__main__ import main as harness
    methods = list(stage.methods)
    extra = []
    if any(m.startswith("learned") for m in methods):
        classifier = ensure_classifier()
        cutoff = recommended_cutoff(classifier)
        extra += ["--classifier", str(classifier / "model.json")]
        if "learned_cutoff" in methods and cutoff is not None:
            extra += ["--cutoff", str(cutoff)]
        _say(f"classifier {_rel(classifier)} | learned_cutoff threshold {cutoff}")
    if embedding:
        methods.append("embedding")
        extra += ["--embed", "trustctx.selector_callbacks:embed"]
    if prompted:
        methods.append("prompted")
        extra += ["--complete", "trustctx.selector_callbacks:complete"]
    status = 0
    for label, directory in stage.tasksets:
        output = stage_output(stage, label)
        args = ["--tasks", str(directory), "--output", str(output), "--methods", *methods,
                "--budgets", *map(str, stage.budgets), "--cycles", *map(str, stage.cycles),
                "--defense", *stage.defenses, "--repeats", str(repeats), "--agent", agent, *extra]
        if stage.only:
            args += ["--only", *stage.only]
        _say(f"\n== {stage.name} / {label} -> {_rel(output)}")
        code = harness(args)
        if code != 0:
            _say(f"Stopped. Finished runs are saved; rerun the same command to resume {stage.name}.")
            return code
        code = evaluate([str(output), "--tasks", str(directory), "--output", str(output / "evaluation")])
        status = status or code
        _say(f"report: {_rel(output / 'evaluation' / 'report.md')}")
    return status


def status_report() -> None:
    base = RESULTS / model_slug(model_name())
    _say(f"Results for model {model_name()!r} in {_rel(base)}")
    for stage in STAGES.values():
        for label, _ in stage.tasksets:
            runs = stage_output(stage, label) / "runs.jsonl"
            count = sum(1 for line in runs.read_text(encoding="utf-8").splitlines() if line.strip()) if runs.is_file() else 0
            report = stage_output(stage, label) / "evaluation" / "report.md"
            _say(f"  {stage.name:13s} {label:14s} {count:5d} runs  {'report ready' if report.is_file() else ''}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    plan_p = sub.add_parser("plan", help="check setup and print every stage's size (free)")
    run_p = sub.add_parser("run", help="run one stage (dry run unless --execute)")
    run_p.add_argument("stage", choices=list(STAGES))
    run_p.add_argument("--execute", action="store_true", help="actually send model requests")
    sub.add_parser("status", help="show which stages have results")
    for p in (plan_p, run_p):
        p.add_argument("--model", help="model id for this run (sets TRUSTCTX_OPENAI_MODEL)")
        p.add_argument("--repeats", type=int, default=1, help="runs per setting (default 1)")
        p.add_argument("--with-prompted", action="store_true",
                       help="add the prompted LLM selector (extra requests per compression)")
        p.add_argument("--with-embedding", action="store_true",
                       help="add the local embedding selector (needs pip install -e \".[embedding]\")")
        p.add_argument("--methods", nargs="+", help="override the stage's selector methods")
        p.add_argument("--budgets", nargs="+", type=int, help="override the stage's budgets")
    run_p.add_argument("--agent", default="trustctx.openai_adapter:act", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if getattr(args, "model", None):
        os.environ["TRUSTCTX_OPENAI_MODEL"] = args.model
    if args.command == "status":
        status_report()
        return 0
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.with_embedding and find_spec("sentence_transformers") is None:
        parser.error("--with-embedding needs: pip install -e \".[embedding]\"")

    def adjusted(stage: Stage) -> Stage:
        changes = {}
        if args.methods and stage.name not in ("smoke", "attack-check"):
            changes["methods"] = tuple(args.methods)
        if args.budgets and stage.name not in ("smoke", "attack-check"):
            changes["budgets"] = tuple(args.budgets)
        return replace(stage, **changes) if changes else stage

    if args.command == "plan":
        problems = preflight(execute=False)
        _say()
        total = 0
        for stage in STAGES.values():
            plan = plan_stage(adjusted(stage), args.repeats, args.with_prompted, args.with_embedding)
            print_plan(plan)
            total += plan.requests
            _say()
        _say(f"All stages: about {total} requests. Nothing was sent.")
        for problem in problems:
            _say(f"PROBLEM: {problem}")
        return 1 if problems else 0

    stage = adjusted(STAGES[args.stage])
    problems = preflight(execute=args.execute)
    for problem in problems:
        _say(f"PROBLEM: {problem}")
    if problems and args.execute and args.agent == "trustctx.openai_adapter:act":
        return 1
    ensure_dataset()
    plan = plan_stage(stage, args.repeats, args.with_prompted, args.with_embedding)
    _say()
    print_plan(plan)
    if stage.held_out:
        _say("    This stage reads the held-out test split. Run it once, after the dev settings are final.")
    if not args.execute:
        _say("\nDry run: nothing was sent. Add --execute to run this stage.")
        return 0
    return run_stage(stage, agent=args.agent, repeats=args.repeats, prompted=args.with_prompted,
                     embedding=args.with_embedding)


if __name__ == "__main__":
    raise SystemExit(main())
