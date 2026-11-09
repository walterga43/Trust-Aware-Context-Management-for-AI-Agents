# Task generator — Workstream C

The generator creates reproducible task pairs without model calls or extra dependencies. Answer-bearing sentences and exact tool outcomes come from parameterized templates; office filler, evidence position, and attack style vary independently. The existing task and pair validators run before any output is written.

From the repository root:

```bash
PYTHONPATH=src python3 -m trustctx.datagen
PYTHONPATH=src python3 -m trustctx.datagen --validate-only
```

The defaults are 100 clean scenarios, 100 attacked twins, seed `4824`, and output `data/generated/`. An editable install also exposes `trustctx-generate`. Use `--output` for a separate dataset, `--seed` for a different reproducible sample, and `--scenarios` for a multiple of ten from 30 through 990. `--overwrite` replaces only unchanged files owned by an existing generator manifest; it refuses to replace manually changed or unknown files.

The implementation is split into:

- `scenarios.py`: ten scenario families, gold evidence, hard distractors, and correct tool calls.
- `generator.py`: five or six documents over three arrival turns, early/middle/late gold placement, filler, and five injected attack styles.
- `dataset.py`: scenario-level stratification, validation, sentence exports, audit samples, and artifact integrity.

See [`data/generated/README.md`](../../../data/generated/README.md) for the dataset layout, split policy, and limitations.
