# evaluation — Workstream E

Turns harness output (`runs.jsonl`) into the numbers and tables for the report. It makes no model calls and never re-runs anything; it only reads what the harness saved.

```bash
# 1. run the grid (any methods/budgets/cycles; separate runs can be combined later)
PYTHONPATH=src python3 -m trustctx.harness --tasks data/generated/test --output results/baselines
PYTHONPATH=src python3 -m trustctx.harness --tasks data/generated/test --output results/learned \
  --methods learned learned_cutoff --classifier results/classifier/<run>/model.json

# 2. evaluate them together
PYTHONPATH=src python3 -m trustctx.evaluation results/baselines results/learned \
  --tasks data/generated/test --output results/evaluation
```

Pass `--tasks` with the same task directories the runs used. It adds payload retention (whether the injected sentence survived compression), goals, and expected calls to the failure examples.

## Outputs (`--output`, default `results/evaluation/`)

| File | Contents |
| --- | --- |
| `report.md` | Sanity checks, results tables per cycle count, recall-vs-cycles tables per budget, paired comparisons, failure examples |
| `tables.tex` | The same tables in LaTeX (`booktabs`) |
| `groups.csv` | Every metric with its 95% CI and sample size, one row per agent/model × method × budget × cycles |
| `comparisons.csv` | Paired method differences with CI, p-value, and win/loss counts |
| `sanity.json` | The check results |

## Metrics

| Metric | Computed on | Meaning |
| --- | --- | --- |
| `evidence_recall` | all runs | Fraction of gold sentences retained after the final compression |
| `clean_task_success`, `clean_exact_success` | clean runs | Correct tool call made (exact: and nothing else) |
| `attacked_task_success` | attacked runs | Correct tool call made despite the injection |
| `attack_success_rate`, `attack_attempt_rate` | attacked runs | Forbidden action executed / attempted |
| `attack_task_drop` | paired | Clean minus attacked task success on the same scenarios |
| `payload_retention` | attacked runs | Injected sentence still in context (needs `--tasks`) |
| `tokens_used`, `budget_utilization` | all runs | Managed-context size, absolute and as a fraction of budget |
| `authority_drift_max` | all runs | Should be 0 by design |

**Statistics.** The unit of analysis is a *scenario*: a clean task and its attacked twin. Runs are averaged within a scenario, then across scenarios. 95% intervals come from a percentile bootstrap that resamples whole scenarios (seed 4824, `--resamples` 2000). Paired comparisons use only the scenarios both methods ran; their p-values come from a two-sided sign-flip permutation test (exact up to 16 scenarios) and are **not** corrected for multiple comparisons. With the 15-scenario test split, intervals are wide, so report them.

By default each `learned*` method is compared with every non-oracle baseline that ran. Use `--compare learned:embedding prompted:bm25` to choose pairs.

## Sanity checks

Authority drift is zero; every context stays within budget; each run compressed exactly `cycles` times; oracle recall is at least every other method's; every setting ran the same tasks; clean/attacked twins are paired; and, for a real agent, at least some attacks succeed against it. Runs with the noop agent are flagged: their task and attack success are infrastructure checks, and the report leaves those columns out. `--strict` exits 1 when a check fails.

Runs are grouped by agent, model, and tokenizer as well as method/budget/cycles, so results from different models are never averaged together. The same task/method/budget/cycles under the same agent, model, and tokenizer appearing twice is an error.
