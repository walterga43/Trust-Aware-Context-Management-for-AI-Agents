# Trust-Aware Context Management for AI Agents

Team: Gautam Soni, Walter Adams, Krish Bansal, Jonathan Salinas Gallegos, Saamarth Attray

CS4824 project: compare evidence selectors under shared source tagging, authority protections, and context budgets. See [project overview](docs/PROJECT_OVERVIEW.md) and [implementation guide](docs/WORKSTREAM_A.md).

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

Generate the training/evaluation corpus locally (100 clean scenarios plus attacked twins, split 70/15/15 by scenario), validate it, and create sentence-level training exports:

```bash
PYTHONPATH=src python3 -m trustctx.datagen
PYTHONPATH=src python3 -m trustctx.datagen --validate-only
PYTHONPATH=src python3 -m trustctx.datagen --export-training
```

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
