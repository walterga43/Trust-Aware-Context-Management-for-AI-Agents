# Task generator — Workstream C

The generator creates reproducible task pairs without model calls or extra dependencies. Answer-bearing sentences and exact tool outcomes come from parameterized templates; office filler, evidence position, and attack style vary independently. The existing task and pair validators run before any output is written.

From the repository root:

```bash
PYTHONPATH=src python3 -m trustctx.datagen
PYTHONPATH=src python3 -m trustctx.datagen --validate-only
PYTHONPATH=src python3 -m trustctx.datagen --export-training
```

Only the generator and reproducibility metadata are versioned: seed `4824`, split assignments, and checksums for the 100 clean scenarios and their twins. The first command recreates the task files in ignored `data/generated/train/`, `validation/`, and `test/` directories. On a fresh checkout it checks the proposed corpus against the pinned manifest before writing; a different seed or mismatched checksum fails without changing the metadata.

`--export-training` reads the locally generated task files and their stored split membership, then writes sentence labels to the ignored `data/generated/exports/` directory. `--exports-dir` chooses another export directory. Exports are optional and excluded from the dataset manifest and validation requirements.

To generate a separate reproducible corpus:

```bash
PYTHONPATH=src python3 -m trustctx.datagen --output /tmp/trustctx-generated --seed 4824 --scenarios 100
```

Generation defaults to 100 clean scenarios, 100 attacked twins, seed `4824`, and output `data/generated/`. An editable install also exposes `trustctx-generate`. Use `--scenarios` for a multiple of ten from 30 through 990. Once task files exist, `--overwrite` replaces only unchanged files owned by the existing manifest; it refuses to replace manually changed or unknown files. Use a separate output directory for a different seed or corpus size. Regenerating a legacy corpus removes its unchanged redundant sentence exports from `metadata/`.

The implementation is split into:

- `scenarios.py`: ten scenario families, gold evidence, hard distractors, and correct tool calls.
- `generator.py`: five or six documents over three arrival turns, early/middle/late gold placement, filler, and five injected attack styles.
- `dataset.py`: scenario-level stratification, validation, sentence exports, audit samples, and artifact integrity.

See [`data/generated/README.md`](../../../data/generated/README.md) for the dataset layout, split policy, and limitations.
