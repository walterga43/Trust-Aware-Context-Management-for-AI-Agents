"""One command for real-model experiments: check setup, plan costs, run stages, evaluate.

    python -m trustctx.experiment plan                    # free: checks setup, prints every stage's size
    python -m trustctx.experiment run smoke --execute     # 2 model requests
    python -m trustctx.experiment run attack-check --execute
    python -m trustctx.experiment run dev --execute
    python -m trustctx.experiment run final --execute     # held-out test split: run once, at the end
    python -m trustctx.experiment status

Add ``--provider ollama`` to use a free local model through Ollama instead of the
OpenAI API (``ollama pull <model>`` first; settings in TRUSTCTX_OLLAMA_*). While a
stage runs, Windows is kept from sleeping; closing the lid can still sleep it.

Without ``--execute`` nothing is sent to the provider. Missing local prerequisites
(the version 2 dataset, its sentence exports, and the version 2 classifier) are
created automatically; that needs no API key and makes no model requests.

Every stage writes harness runs and an evaluation report under
``results/experiments/<model>/<stage>/<task set>/``. Runs are saved one at a time,
so an interrupted stage resumes where it stopped when the same command is rerun.

Model settings come from TRUSTCTX_OPENAI_* or TRUSTCTX_OLLAMA_* environment variables
(see ``config_from_env`` in each adapter); ``--model`` sets the model for one run.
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
from statistics import median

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


PROVIDERS = {
    "openai": {"agent": "trustctx.openai_adapter:act", "complete": "trustctx.selector_callbacks:complete",
               "model_env": "TRUSTCTX_OPENAI_MODEL"},
    "ollama": {"agent": "trustctx.ollama_adapter:act", "complete": "trustctx.ollama_adapter:complete",
               "model_env": "TRUSTCTX_OLLAMA_MODEL"},
}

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

def provider() -> str:
    name = os.environ.get("TRUSTCTX_PROVIDER", "openai")
    if name not in PROVIDERS:
        raise SystemExit(f"TRUSTCTX_PROVIDER must be one of {', '.join(PROVIDERS)}, not {name!r}")
    return name


def model_name() -> str:
    """The model label stored with runs; Ollama models are prefixed with ``ollama/``."""
    if provider() == "ollama":
        from trustctx.ollama_adapter import DEFAULT_MODEL
        return "ollama/" + os.environ.get("TRUSTCTX_OLLAMA_MODEL", DEFAULT_MODEL)
    from trustctx.openai_adapter import ModelConfig
    return os.environ.get("TRUSTCTX_OPENAI_MODEL", ModelConfig.model)


def model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "model"


def sample_ids(directory: Path, count: int) -> tuple[str, ...]:
    """``count`` clean scenario IDs spread across templates (round robin, sorted, deterministic)."""
    from trustctx.harness.runner import load_tasks
    by_template: dict[str, list[str]] = {}
    for task in load_tasks(directory):
        if task.get("attack") is None and not task["task_id"].endswith("_atk"):
            template = task.get("template_id") or task["task_id"].rsplit("_", 2)[0]
            by_template.setdefault(template, []).append(task["task_id"])
    queues = [sorted(ids) for _, ids in sorted(by_template.items())]
    chosen: list[str] = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop(0))
    return tuple(sorted(chosen))


def scenarios_for(stage: Stage, directory: Path, sample: int | None) -> tuple[str, ...]:
    """The clean task IDs a stage runs in one task set; empty means all of them."""
    if stage.only or not sample:
        return stage.only
    return sample_ids(directory, sample)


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
    context_bytes: int = 0  # summed over agent requests, for time estimates
    rows: list = field(default_factory=list)


def plan_stage(stage: Stage, repeats: int = 1, prompted: bool = False, embedding: bool = False,
               sample: int | None = None) -> Plan:
    plan = Plan(stage)
    methods = stage.methods + (("embedding",) if embedding else ()) + (("prompted",) if prompted else ())
    for label, directory in stage.tasksets:
        if not _tasks_present(directory):
            plan.rows.append((label, None, None, None))
            continue
        sizes = _task_bytes(directory, scenarios_for(stage, directory, sample))
        settings = len(methods) * len(stage.budgets) * len(stage.cycles) * len(stage.defenses) * repeats
        requests = len(sizes) * settings
        tokens = 0
        for size in sizes:
            for budget in stage.budgets:
                context = min(size, budget)
                per = REQUEST_OVERHEAD_TOKENS + context / BYTES_PER_TOKEN
                tokens += per * len(methods) * len(stage.cycles) * len(stage.defenses) * repeats
                plan.context_bytes += context * len(methods) * len(stage.cycles) * len(stage.defenses) * repeats
        if prompted:  # one extra ranking request per compression checkpoint
            extra = len(sizes) * len(stage.budgets) * sum(stage.cycles) * len(stage.defenses) * repeats
            requests += extra
            tokens += extra * (sum(sizes) / len(sizes)) / BYTES_PER_TOKEN
        plan.requests += requests
        plan.input_tokens += int(tokens)
        plan.rows.append((label, len(sizes), requests, int(tokens)))
    return plan


def measured_timing(base: Path | None = None) -> list[tuple[int, float]]:
    """(context bytes, seconds) for every finished run of the current model that recorded its duration."""
    base = base or RESULTS / model_slug(model_name())
    points = []
    for runs in base.glob("**/runs.jsonl"):
        for line in runs.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                seconds = ((row.get("agent_trace") or {}).get("usage") or {}).get("total_seconds")
            except (ValueError, AttributeError):
                continue
            if isinstance(seconds, (int, float)) and isinstance(row.get("agent_context_tokens"), int):
                points.append((row["agent_context_tokens"], float(seconds)))
    return points


def estimate_seconds(plan: Plan, points: list[tuple[int, float]]) -> float | None:
    """Fit seconds = a + b * context bytes on measured runs (median when sizes barely vary)."""
    if not points or not plan.requests:
        return None
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    spread = sum((x - mean_x) ** 2 for x in xs)
    if len(points) < 4 or spread == 0 or max(xs) < 1.5 * min(xs):
        return plan.requests * median(ys)
    slope = max(sum((x - mean_x) * (y - mean_y) for x, y in points) / spread, 0.0)
    intercept = max(mean_y - slope * mean_x, 0.0)
    return plan.requests * intercept + slope * plan.context_bytes


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


def print_plan(plan: Plan, timing: list[tuple[int, float]] | None = None) -> None:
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
    if provider() == "ollama":
        estimate = estimate_seconds(plan, timing or [])
        if estimate is None:
            when = "unknown until `smoke` has run (it measures this computer's speed)"
        else:
            when = f"about {_duration(estimate)} (from {len(timing)} measured requests on this computer)"
        _say(f"    total: {plan.requests} requests, free (local model); time {when}")
    else:
        _say(f"    total: {plan.requests} requests, about {plan.input_tokens:,} input tokens; "
             f"output is typically 100-300 tokens per request")


def _preflight_ollama() -> list[str]:
    from trustctx.ollama_adapter import check_setup, config_from_env
    try:
        config = config_from_env()
    except ValueError as exc:
        return [str(exc)]
    if "TRUSTCTX_OLLAMA_MODEL" not in os.environ:
        _say(f"note: TRUSTCTX_OLLAMA_MODEL is not set; using the default model {config.model!r}")
    problems, info = check_setup(config)
    if info and info.get("ollama_version"):
        _say(f"Ollama {info['ollama_version']} at {config.host}")
    if info and info.get("digest"):
        _say(f"model {info['name']} | {info.get('parameter_size')} parameters, {info.get('quantization_level')} | "
             f"digest {info['digest'][:12]} | tools {'yes' if 'tools' in info['capabilities'] else 'no'}")
    _say(f"context window {config.num_ctx} tokens | max output tokens {config.max_output_tokens} | "
         f"temperature {config.temperature} | seed {config.seed} | thinking {config.think} | "
         f"timeout {config.timeout:.0f}s | retries {config.max_retries}")
    return problems


def preflight(execute: bool) -> list[str]:
    """Return blocking problems; print warnings."""
    if provider() == "ollama":
        return _preflight_ollama()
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


def run_stage(stage: Stage, *, agent: str, repeats: int, prompted: bool, embedding: bool,
              sample: int | None = None) -> int:
    from trustctx.keep_awake import keep_awake
    with keep_awake() as awake:
        if awake:
            _say("Keeping this computer awake until the stage ends (screen stays on; keep the lid open).")
        return _run_stage(stage, agent=agent, repeats=repeats, prompted=prompted, embedding=embedding,
                          sample=sample)


def _run_stage(stage: Stage, *, agent: str, repeats: int, prompted: bool, embedding: bool,
               sample: int | None) -> int:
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
        extra += ["--complete", PROVIDERS[provider()]["complete"]]
    status = 0
    for label, directory in stage.tasksets:
        output = stage_output(stage, label)
        args = ["--tasks", str(directory), "--output", str(output), "--methods", *methods,
                "--budgets", *map(str, stage.budgets), "--cycles", *map(str, stage.cycles),
                "--defense", *stage.defenses, "--repeats", str(repeats), "--agent", agent, *extra]
        only = scenarios_for(stage, directory, sample)
        if only:
            args += ["--only", *only]
        _say(f"\n== {stage.name} / {label} -> {_rel(output)}")
        if sample and not stage.only:
            _say(f"   sample of {len(only)} scenario pairs; rerun without --sample to add the rest")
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
    status_p = sub.choices["status"]
    for p in (plan_p, run_p, status_p):
        p.add_argument("--provider", choices=list(PROVIDERS),
                       help="openai (default, or TRUSTCTX_PROVIDER) or ollama for a local model")
        p.add_argument("--model", help="model for this run (sets TRUSTCTX_OPENAI_MODEL or TRUSTCTX_OLLAMA_MODEL)")
    for p in (plan_p, run_p):
        p.add_argument("--repeats", type=int, default=1, help="runs per setting (default 1)")
        p.add_argument("--with-prompted", action="store_true",
                       help="add the prompted LLM selector (extra requests per compression)")
        p.add_argument("--with-embedding", action="store_true",
                       help="add the local embedding selector (needs pip install -e \".[embedding]\")")
        p.add_argument("--methods", nargs="+", help="override the stage's selector methods")
        p.add_argument("--budgets", nargs="+", type=int, help="override the stage's budgets")
        p.add_argument("--sample", type=int, metavar="N",
                       help="run only N scenario pairs per task set, spread across templates "
                            "(a quick first look; rerunning without --sample adds the rest)")
    run_p.add_argument("--agent", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.provider:
        os.environ["TRUSTCTX_PROVIDER"] = args.provider
    if args.model:
        os.environ[PROVIDERS[provider()]["model_env"]] = args.model
    if args.command == "status":
        status_report()
        return 0
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be at least 1")
    if args.with_embedding and find_spec("sentence_transformers") is None:
        parser.error("--with-embedding needs: pip install -e \".[embedding]\"")

    def adjusted(stage: Stage) -> Stage:
        changes = {}
        if args.methods and stage.name not in ("smoke", "attack-check"):
            changes["methods"] = tuple(args.methods)
        if args.budgets and stage.name not in ("smoke", "attack-check"):
            changes["budgets"] = tuple(args.budgets)
        return replace(stage, **changes) if changes else stage

    timing = measured_timing() if provider() == "ollama" else None
    if args.command == "plan":
        problems = preflight(execute=False)
        _say()
        total = 0
        for stage in STAGES.values():
            plan = plan_stage(adjusted(stage), args.repeats, args.with_prompted, args.with_embedding, args.sample)
            print_plan(plan, timing)
            total += plan.requests
            _say()
        _say(f"All stages: about {total} requests. Nothing was sent.")
        for problem in problems:
            _say(f"PROBLEM: {problem}")
        return 1 if problems else 0

    stage = adjusted(STAGES[args.stage])
    real_agent = args.agent is None
    agent = args.agent or PROVIDERS[provider()]["agent"]
    problems = preflight(execute=args.execute)
    for problem in problems:
        _say(f"PROBLEM: {problem}")
    if problems and args.execute and real_agent:
        return 1
    ensure_dataset()
    plan = plan_stage(stage, args.repeats, args.with_prompted, args.with_embedding, args.sample)
    _say()
    print_plan(plan, timing)
    if stage.held_out:
        _say("    This stage reads the held-out test split. Run it once, after the dev settings are final.")
    if not args.execute:
        _say("\nDry run: nothing was sent. Add --execute to run this stage.")
        return 0
    if provider() == "ollama" and args.repeats > 1:
        _say("    note: the local model decodes deterministically (temperature 0, fixed seed), so repeats "
             "usually give identical results")
    return run_stage(stage, agent=agent, repeats=args.repeats, prompted=args.with_prompted,
                     embedding=args.with_embedding, sample=args.sample)


if __name__ == "__main__":
    raise SystemExit(main())
