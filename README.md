# Trust-Aware Context Management for AI Agents

CS4824 project: compare evidence selectors under shared source tagging, authority protections, and context budgets. See [project overview](docs/PROJECT_OVERVIEW.md) and [implementation guide](docs/WORKSTREAM_A.md).

From the repository root, Python 3.10+:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m trustctx.harness
```

The second command runs the three model-free baselines on the included eight task files over three budgets and three compression settings (216 runs). It writes JSONL traces, CSV metrics, and a JSON summary to `results/workstream_a/`. The default agent does nothing: task/attack success values are infrastructure checks, not model performance measurements. Embedding and prompted baselines require model callbacks; see the guide.

Team roles and research plan: [proposal](docs/PROJECT_PROPOSAL.md).
