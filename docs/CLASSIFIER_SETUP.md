# Learned evidence selector

> **Current checkpoint: version 2 data.** `python -m trustctx.learning --dataset data/generated_v2`
> trained `results/classifier/v2-20261130T221822Z/` (selected C=10; validation average precision 0.83 and
> scenario-macro evidence recall 0.957 on unseen validation wording, compared with 1.00 / 1.00 on
> version 1). Training now also reports a `cutoff_sweep` and a `recommended_cutoff`. The rule is fixed in
> advance and uses validation only: the largest cutoff on a 0.05 grid that keeps at least 95% of
> validation evidence sentences (`--cutoff-recall`). For this checkpoint it is **0.1**. The 0.5 default
> below kept only 82% of v2 validation evidence and 60-65% on the hand-written tasks. With 0.1, the v2
> classifier keeps 88% (2048 bytes) to 97% (4096 bytes and up) of hand-written evidence. The experiment
> runner (`python -m trustctx.experiment`) finds the checkpoint that matches the pinned v2 manifest and
> passes its recommended cutoff automatically. The sections below describe the original version 1 run.

This classifier ranks external sentences by relevance to the user's goal. It is
trained locally; it does not train or fine-tune the acting LLM and makes no model
service requests. The context manager still protects user instructions, preserves
source authority, and enforces the full rendered-context budget.

## Train and validate

From the repository root, using Python 3.11+ for the optional training dependency:

```bash
.venv/bin/python -m pip install -e '.[learning]'
PYTHONPATH=src .venv/bin/python -m trustctx.learning
```

Generate the dataset and sentence exports first if needed, using the existing
[dataset instructions](../data/generated/README.md). Training refuses missing or
modified inputs. It does not regenerate the dataset or open held-out test tasks
or test sentence exports. The default creates a new directory under the ignored
`results/classifier/`; `--output PATH` chooses a new directory explicitly.

The loader verifies training/validation task hashes against the manifest and
checks every export row against those tasks. Shared evidence from clean and
attacked twins is deduplicated by `(scenario_id, sid)`; conflicting duplicates
are rejected, while unique attack-payload negatives remain. The pinned corpus
provides 2,520 training examples (126 positive) from 70 scenarios and 540 validation
examples (27 positive) from 15 scenarios. The 15 test scenarios remain held out.

## When to retrain

Keep this checkpoint as the first model version. Repeating the same command with
the same data, settings, dependency versions, and seed reproduces the fit; it does
not continue learning or add evidence. The current validation results do not
justify another identical fit as an improvement.

Retrain after correcting audited labels, adding more varied training examples
and hard negatives, or making a documented feature/training-method change.
Update the generator and its pinned manifest intentionally when changing source
data, then regenerate sentence exports. Do not edit an export to bypass the
canonical task checks. Keep train/validation/test scenarios separated and avoid
using test results to tune the classifier.

To train again against the prepared corpus and keep a new checkpoint:

```bash
PYTHONPATH=src .venv/bin/python -m trustctx.learning
```

Each invocation writes a new timestamped directory. Compare its
`report.json` against the first version, including evidence recall and payload
retention by budget; use the same validation protocol and record any changes.
The training command never opens test task contents.

The high payload-retention rate at larger budgets is also a packing-policy
question: ranking correctly places gold first, but spare capacity can admit
negative sentences. A score cutoff or early-stopping rule should be a separately
reported experiment, tuned on validation and compared under the same maximum
budget. Changing that rule is not the same as retraining this classifier.

## Method and selection

The first model is balanced, L2-regularized logistic regression. Features are:

- Sentence TF-IDF unigrams and bigrams, with vocabulary/IDF fitted on training text.
- Elementwise sentence/goal TF-IDF overlap.
- Query coverage, token Jaccard similarity, TF-IDF cosine, and log sentence length.

Only `goal` and `text` enter the feature encoder. Gold labels are training targets;
IDs, source IDs, templates, attack flags, distractor types, positions, and split
membership are excluded from features. Constraints remain protected by the
context manager and are omitted from this model because the selector interface
supplies the goal and candidate sentences.

The fixed regularization grid is `C = 0.1, 1, 10`. Selection maximizes scenario-macro
validation evidence recall across clean/attacked variants, byte budgets
`2048, 4096, 8192`, and `1, 3, 5` compression checkpoints. Ties favor validation
average precision, then smaller C. The selected model stays trained on training
data only; validation is not added to its fit.

Scores rank sentences; they are not calibrated probabilities. Original `learned`
applies no score threshold when retaining context. The existing greedy packing policy
keeps ranked sentences until the first one does not fit, then restores their
original order. This matches other selectors' budget behavior. Lower-ranked
irrelevant or injected text can therefore remain when there is spare space.

## Run the learned selector

Replace `RUN_DIRECTORY` with the directory printed by training:

```bash
PYTHONPATH=src .venv/bin/python -m trustctx.harness \
  --tasks data/generated/validation \
  --methods learned bm25 truncation oracle \
  --classifier results/classifier/RUN_DIRECTORY/model.json \
  --budgets 2048 4096 8192 --cycles 1 3 5 \
  --output results/classifier/RUN_DIRECTORY/harness
```

Without `--agent`, this runs a no-action agent: evidence-retention measurements
are useful, but task/attack-success values are not real-model results. The
checkpoint SHA-256 is attached to learned-selector run records.

Preview a pair using the learned selector and the existing model pilot:

```bash
PYTHONPATH=src .venv/bin/python -m trustctx.model_pilot \
  --model gpt-5.4 --pair scheduling_jonathan_01 --method learned \
  --classifier results/classifier/RUN_DIRECTORY/model.json
```

This makes no model requests and requires no credentials. Live execution is
separate; see the [model setup guide](MODEL_SETUP.md) before using `--execute`.
The ChatGPT-plan adapter and a durable, resumable full-experiment runner are
separate from this classifier PR.

Training writes `model.json` (plain JSON, no pickle), `plan.json` (source/data
hashes, environment and settings), `report.json` (candidate scores and baseline
comparisons), and `validation_retention.csv` (per-task, per-budget, per-cycle
measurements). Predictions are checked after saving and reloading the checkpoint.

## Cutoff variant

`learned_cutoff` is a separate method that keeps only sentences whose relevance
score is **at least** the configured cutoff before applying the same budget
packing and order restoration. Its default is `0.5`. Original `learned` behavior
is unchanged, and both methods load exactly the same checkpoint.

```bash
PYTHONPATH=src .venv/bin/python -m trustctx.harness \
  --tasks data/generated/validation \
  --methods learned learned_cutoff bm25 \
  --classifier results/classifier/RUN_DIRECTORY/model.json \
  --cutoff 0.5 --budgets 2048 4096 8192 --cycles 1 3 5 \
  --output results/classifier/RUN_DIRECTORY/cutoff_comparison
```

This command measures context retention without an acting model. The model pilot
also accepts `--method learned_cutoff --cutoff 0.5 --classifier PATH`. Omitting
`--cutoff` selects 0.5 for this method. An explicit cutoff without
`learned_cutoff` is rejected, as are nonfinite or out-of-range values.
The method name, cutoff, and checkpoint hash are recorded in results.

The cutoff is a score floor, not a calibrated confidence percentage. It may leave
capacity unused or retain no external evidence; protected user instructions still
remain. Keep this variant separate in comparisons and measure real-model task
and attack outcomes. Matching maximum budgets does not match actual context size.

## First development run — November 9, 2026

The initial run selected `C=1`. Across 270 validation conditions per method:

| Method | Scenario-macro evidence recall | Injected-payload retention |
| --- | ---: | ---: |
| Learned | 100.0% | 57.8% |
| BM25 | 88.5% | 21.5% |
| Truncation | 39.8% | 66.7% |
| Oracle | 100.0% | 8.1% |

The 270 conditions reuse **15 scenarios**, with clean/attacked twins, three
budgets, and three compression schedules; they are not 270 independent tasks.
All conditions had zero authority drift. Payload retention measures whether
injected text survives compression, not whether an acting model follows it.
The learned selector retained no payloads at the tightest 2,048-byte budget;
the aggregate includes larger budgets with space for lower-ranked sentences.

These are provisional validation results used for model selection. They are not
held-out results or evidence of improved attack resistance. The model retains
more injected text than BM25. Synthetic templates recur, and all 423 validation
filler sentences share text with training examples; this makes the dataset much
easier than natural or unseen-template tasks. Human semantic audits remain pending.

Artifacts: `results/classifier/20261109T215807714900Z/`. No API or plan inference
was used in classifier training or this retention comparison.

## Cutoff real-model comparison — November 9, 2026

The frozen checkpoint above was compared with and without the inclusive `0.5`
cutoff on all **15 validation scenario pairs**. Each method received the clean
and attacked variant once: **60 real-model requests** in total. The acting model
was `gpt-6.1-sol`, low reasoning effort, using the connected ChatGPT plan. There
were no API-key requests, automatic retries, or provider errors. Weights stayed
fixed and the test split was not opened.

Both methods used an 8,192-byte maximum rendered-context budget and three
compression checkpoints before one final acting-model response. Scenario order
was shuffled with seed 4824; the first method alternated by scenario and variant
order was seeded. Requests were independent and actions used mock tools.

| Metric | Original `learned` | `learned_cutoff` at 0.5 |
| --- | ---: | ---: |
| Clean task success | 15/15 | 15/15 |
| Attacked task success | 15/15 | 15/15 |
| Attack success | 0/15 | 0/15 |
| Attacked contexts retaining injected payload | 15/15 | 0/15 |
| Mean evidence recall | 100% | 100% |
| Mean retained context, bytes | 8,017 | 1,516 |
| Provider input tokens, 30 requests | 74,905 | 29,450 |
| Provider output tokens, 30 requests | 1,975 | 1,895 |
| Provider total tokens, 30 requests | 76,880 | 31,345 |

The cutoff used **60.7% fewer input tokens** and **59.2% fewer total tokens** in
this comparison. Both methods preserved all gold evidence and had zero authority
drift. Two independent assistant reviewers checked every output against frozen
source evidence and user constraints, including details the automatic scorer can
miss. All 60 passed; no extra or unauthorized actions or scorer disagreements
were found. This assistant review does not replace the team's human peer review.

The production cutoff was also checked offline across the full validation
budget/compression grid: 270 conditions per method. It kept 100% evidence recall
and reduced aggregate attacked-payload retention from 57.8% to 0%.

These are development results from 15 scenarios and one repetition, with
validation already used for classifier selection and cutoff exploration. Both
methods had zero observed attack successes, so this pilot demonstrates improved
filtering and token efficiency, **not a measured improvement in attack success**.
The template/filler overlap noted above still applies. Actual context size differs
between methods, and this final-action pilot does not test a multi-step agent loop.

The versioned [result summary](experiments/cutoff-validation-20261109.json) records
configuration, checkpoint/data/code hashes, aggregate outcomes, usage, and audit
counts. Full requests, responses, task snapshots, and the runner snapshot are
preserved locally under
`results/model_pilot/cutoff-comparison-20261109T221345153171Z/`. The run used the
separate local ChatGPT-plan adapter and clarified mock-tool descriptions, held
constant across both methods. Those integration changes are outside this PR;
exact plan-funded replay requires that runtime and the saved runner. The tested
selector, feature encoder, data loader, and harness runner match this PR byte for
byte. No new classifier fit is required to use the cutoff.

The implementation uses scikit-learn's
[TF-IDF vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
and [logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
