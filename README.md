# Trust-Aware Context Management for AI Agents

Team: Gautam Soni, Walter Adams, Krish Bansal, Jonathan Salinas Gallegos, Saamarth Attray

CS4824 project: compare evidence selectors under shared source tagging, authority protections, and context budgets. See [project overview](docs/PROJECT_OVERVIEW.md) and [implementation guide](docs/WORKSTREAM_A.md).

## Testing a real model (start here)

Windows PowerShell, from the repository folder:

```powershell
# once per checkout: project environment with the pinned packages
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[openai,learning]"

# Free local model (what the team uses): install Ollama, then `ollama pull qwen3:8b` once
.venv\Scripts\python -m trustctx.experiment plan --provider ollama      # checks Ollama, estimates hours
.venv\Scripts\python -m trustctx.experiment run smoke --provider ollama --execute
.venv\Scripts\python -m trustctx.experiment run attack-check --provider ollama --execute
.venv\Scripts\python -m trustctx.experiment run dev --provider ollama --execute
.venv\Scripts\python -m trustctx.experiment run final --provider ollama --execute

# Or an OpenAI model (paid API key)
$env:OPENAI_API_KEY = "<your key>"
$env:TRUSTCTX_OPENAI_MODEL = "<model id>"
.venv\Scripts\python -m trustctx.experiment plan                    # free: checks setup and prints each stage's size
.venv\Scripts\python -m trustctx.experiment run smoke --execute     # 2 requests
.venv\Scripts\python -m trustctx.experiment run attack-check --execute
.venv\Scripts\python -m trustctx.experiment run dev --execute
.venv\Scripts\python -m trustctx.experiment run final --execute     # held-out test split, once
```

The runner generates the version 2 dataset and trains the classifier if they are missing, saves every run as it finishes (rerun to resume), and writes an evaluation report per stage under `results/experiments/`. See [real-model testing](docs/REAL_MODEL_TESTING.md) for what each stage answers and what to check after it.

Experiments use the **version 2 dataset** ([data/generated_v2](data/generated_v2/README.md)): 200 scenario pairs whose validation and test wording never appears in training, with evidence spread across documents, cue-free distractors, and task-aligned attacks. The human audit is still pending: `python -m trustctx.datagen.audit data/generated_v2` writes a one-page review sheet to `data/audit/`.

## Development commands

From the repository root, Python 3.10+:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m ws_d.validate_tasks data/handwritten
PYTHONPATH=src python3 -m trustctx.harness
```

The second command checks every task file against the rules in [WRITING_TASKS.md](docs/WRITING_TASKS.md). The third runs the three model-free baselines on the included 20 task files (10 clean/attacked pairs, one per template) over three budgets and three compression settings (540 runs). It writes JSONL traces, CSV metrics, and a JSON summary to `results/workstream_a/`. The default agent does nothing: task/attack success values are infrastructure checks, not model performance measurements. Embedding and prompted baselines require model callbacks; see the guide.

Team roles and research plan: [proposal](docs/PROJECT_PROPOSAL.md).

To prepare the first real-model experiment, see [OpenAI pilot setup](docs/MODEL_SETUP.md).
`PYTHONPATH=src python3 -m trustctx.model_pilot` previews a clean/attacked pair with
zero API calls; live execution requires an explicit `--execute` flag.

Generate the version 2 corpus locally (200 clean scenarios plus attacked twins, split 70/15/15 by scenario), validate it, and create sentence-level training exports:

```bash
PYTHONPATH=src python3 -m trustctx.datagen --generator-version 2
PYTHONPATH=src python3 -m trustctx.datagen --output data/generated_v2 --validate-only
PYTHONPATH=src python3 -m trustctx.datagen --output data/generated_v2 --export-training
PYTHONPATH=src python3 -m trustctx.learning --dataset data/generated_v2
```

The original version 1 corpus (100 pairs, `data/generated/`) is kept pinned for reproducing earlier results; the commands without `--generator-version 2` still create it.

The seed, split manifest, checksums, and small validation/audit records are versioned in [data/generated](data/generated/README.md). Task JSON files and training exports are generated locally and ignored by Git. Generation checks the pinned manifest before creating the corpus. The generator uses no model calls. See the [generator guide](src/trustctx/datagen/README.md) for options and limitations.

Train the first learned evidence selector locally with
`pip install -e '.[learning]'` and `PYTHONPATH=src python3 -m trustctx.learning`.
Training verifies and deduplicates the training/validation exports, selects a
checkpoint using validation evidence retention, and leaves test content untouched.
See the [classifier guide](docs/CLASSIFIER_SETUP.md) for evaluation results,
checkpoint usage, and limitations. No model-service calls are needed to train it.
The optional `learned_cutoff` method uses the same checkpoint with a default
0.5 score floor; compare it separately with the original `learned` method.

Turn one or more harness output directories into report tables, paired method comparisons, sanity checks, and failure examples:

```bash
PYTHONPATH=src python3 -m trustctx.evaluation results/workstream_a --tasks data/handwritten
```

See the [evaluation guide](src/trustctx/evaluation/README.md).
