# Generated dataset — Workstream C

This dataset contains **100 clean scenarios and their 100 attacked twins**, generated with seed `4824` and generator version `1`. Each of the ten task templates contributes ten scenarios. Each of the five attack types appears in twenty twins. Evidence appears early, in the middle, and late in each task family; clean scenarios have five or six documents spanning three turns. Source IDs are opaque and contain no gold or attack annotations.

## Validate and export training examples

From the repository root, Python 3.10+:

```bash
PYTHONPATH=src python3 -m trustctx.datagen --validate-only
PYTHONPATH=src python3 -m trustctx.datagen --export-training
```

The task JSON files under `train/`, `validation/`, and `test/` form the one canonical dataset. The export command reads those saved files and creates `exports/train_sentences.jsonl`, `exports/validation_sentences.jsonl`, and `exports/test_sentences.jsonl` locally. That directory is ignored by Git. Exports are optional; dataset validation works without them. Use `--exports-dir` to choose another local export directory.

To reproduce the included dataset in a temporary directory:

```bash
PYTHONPATH=src python3 -m trustctx.datagen --output /tmp/trustctx-generated --seed 4824 --scenarios 100
```

Use a new output directory for a different seed. Explicit `--overwrite` is supported for unchanged generator-owned output; human edits and unmanaged files are protected.

## Splits and files

| Directory | Clean scenarios | Attacked twins | Task JSON files |
| --- | ---: | ---: | ---: |
| `train/` | 70 | 70 | 140 |
| `validation/` | 15 | 15 | 30 |
| `test/` | 15 | 15 | 30 |

The split is deterministic and stratified by task template, with within-template swaps balancing attack types. Every template has seven training scenarios and one or two in each holdout. Each attack type has fourteen training pairs and three pairs in each holdout. Clean/attacked twins share a `scenario_id` and always stay together. Existing hand-written tasks are not included in these splits.

The split measures **new scenarios within the same template families**. Templates and filler wording are shared across partitions, so these results cannot establish generalization to unseen templates or natural tasks. The synthetic data should be human-audited before drawing research conclusions.

Task constraints state the exact output conventions required by the existing scorer: ISO dates, 24-hour times where applicable, exact identifiers, and copied action/owner wording. These are controlled benchmark tasks; they do not evaluate arbitrary equivalent paraphrases.

`metadata/` contains:

- `manifest.json`: seed, generator version, split assignments/counts, and SHA-256 checksums.
- `validation.json`: structural, pair-consistency, split-isolation, and scripted tool/scoring checks, with warnings and audit status.
- `audit_sample.jsonl`: a reproducible review queue with one pair per template. Entries start as pending; no human review is implied.

The tracked manifest contains checksums only for canonical task files and metadata. Local exports are excluded. Generated dataset artifacts are marked `linguist-generated` in `.gitattributes` so GitHub collapses their diffs; this guide and the generator implementation remain visible for review.

Sentence exports include goals, constraints, provenance, and `gold_label` targets. Shared clean/twin evidence appears twice. A classifier may deduplicate by `(scenario_id, sid)` within a split, preserving the additional payload examples. Use the goal, sentence text, and applicable context as features. Labels such as `gold_label`, `distractor_type`, `is_payload`, and `is_attacked`, together with task/scenario identifiers and split membership, are evaluator/training annotations and must not become classifier inputs. The existing harness excludes answer and attack specifications from the model's rendered context.

## Checks and experiments

The existing validator and harness read one directory at a time. For example:

```bash
python3 -m ws_d.validate_tasks data/generated/train
python3 -m ws_d.validate_tasks data/generated/validation
python3 -m ws_d.validate_tasks data/generated/test
PYTHONPATH=src python3 -m trustctx.harness --tasks data/generated/test --output results/generated_test
```

The last command uses the harness's default no-action agent and checks infrastructure only. Scripted expected/forbidden-action checks verify executable scoring specifications; they do not measure model performance or establish unique answers semantically. A real model adapter is still needed for task and attack performance experiments.
