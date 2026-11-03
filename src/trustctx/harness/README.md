# harness — Workstream A

`runner.py` runs a task across an exact number of compression checkpoints, invokes an agent using only the retained context, and scores mock tool actions. `__main__.py` runs the experiment grid and exports JSONL, CSV, and JSON results.

```bash
PYTHONPATH=src python3 -m trustctx.harness
```

The default agent does nothing; model adapters are required for model-performance experiments. See [implementation guide](../../../docs/WORKSTREAM_A.md).
