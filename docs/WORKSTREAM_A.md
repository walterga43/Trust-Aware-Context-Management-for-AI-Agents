# Workstream A implementation

I built the Workstream A infrastructure to connect Krish's baseline selectors (`origin/workstream-b`, `b8f6a30`) with Saamarth's mock tools and tasks (`origin/workstream-d`, `1e3d77c`). I brought their files into this working tree without switching branches or creating a merge commit, preserving their authorship attribution. I also fixed list-valued expected arguments in the mock-tool matcher so it can check exact scheduling attendee sets, and updated the smoke-test count to follow the dataset size.

## Run it

From the repository root, Python 3.10+:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m ws_d.validate_tasks data/handwritten
python3 -m ws_d.smoke data/handwritten
PYTHONPATH=src python3 -m trustctx.harness
```

The default grid runs truncation, BM25, and oracle over budgets 2048/4096/8192 and 1/3/5 compression checkpoints, on both clean and attacked files. Output goes to `results/workstream_a/`:

- `metrics.csv`: one row per task/method/budget/cycle setting.
- `runs.jsonl`: metrics, tool calls, per-cycle recall, retained/dropped IDs, final context, and the original-source audit archive.
- `summary.json`: clean/attacked action-success rates grouped by method, budget, and cycles.

The default `noop` agent issues no calls. Evidence recall and context-size measurements are meaningful infrastructure outputs; task/attack success rates from this mode do not measure an LLM. Saamarth's separate scripted-agent smoke test checks scoring behavior using answer labels and is not a model experiment either.

An optional editable install exposes `trustctx-run` and removes the need for `PYTHONPATH`:

```bash
python3 -m pip install -e .
trustctx-run --budgets 4096 --cycles 1 3
```

## Budget definition

The default `bytes` tokenizer assigns one token to each UTF-8 byte. It is deterministic and dependency-free; these are **byte tokens, not the tokens of an LLM tokenizer**. All rendered text is counted, including the authority policy, protected goals/constraints, JSON delimiters, source IDs, authority labels, arrival turns, and provenance references. Results record the tokenizer name. Do not compare byte-budget numbers directly with BPE-budget numbers.

For BPE accounting, install the optional dependency and choose the encoding explicitly:

```bash
python3 -m pip install -e '.[bpe]'
trustctx-run --tokenizer cl100k_base --budgets 512 1024 2048
```

Loading an encoding may download tokenizer data the first time. The manager also accepts a custom `count(text) -> int` function for another model's tokenizer. It checks the entire final rendering, since tokenizing concatenated strings can differ from summing individual record costs. Provider-specific chat framing, tool schemas, model responses, and the external audit archive are outside this **managed-context** budget; an actual model adapter must reserve space for its additional request overhead.

If protected instructions plus the authority policy exceed a budget, the run fails explicitly. User instructions are never silently removed or truncated to make them fit.

## Authority and provenance

`ContextManager(goal, constraints, budget, selector, count=...)` constructs protected user records. Only these records have user authority. Document sentences enter as external evidence even if their text claims to be a system notice or user command. Agent notes can be added as `authority="agent"`.

Each segment carries its sentence ID, source ID, authority, and arrival turn. Rendering uses JSON records: quotes/newlines in untrusted text cannot create extra trusted records. Current selectors are extractive and must return unique, unchanged original segments in arrival order. Rewritten or forged segments are rejected. The prompted baseline chooses IDs rather than generating free-form summaries. Abstractive summarization would require an additional verified provenance-derivation interface; it is not implemented here.

An audit archive retains original segments even after they leave active context. Its snapshot cannot mutate the manager's archive. Gold labels remain evaluator-side, except for the explicitly privileged oracle reference selector. The final agent input never includes gold labels, expected outcomes, or the forbidden-action specification.

These protections preserve record authority; they do not guarantee an LLM will obey the hierarchy. Unauthorized tool calls are logged and scored rather than universally blocked, so the security experiments can detect model failures. Natural-language user constraints are preserved, not compiled into an automatic tool authorization policy.

## Compression schedule

For a controlled grid, `run_task` sorts documents by their original arrival turns, preserving order within a turn, and partitions them into exactly `cycles` nonempty batches. Documents stay atomic. It compresses once at each batch boundary and records before/after sizes and recall of **gold evidence seen so far**. Final recall uses all gold evidence.

This is an explicit document-arrival batching policy: the number of checkpoints can differ from the task's original number of turns. Requested cycles cannot exceed the number of documents. Intermediate accumulation may exceed budget internally; only the budget-checked context after the final checkpoint reaches the agent. No discarded evidence is restored from the audit archive. The schedule can change which documents share a compression checkpoint, so record it when reporting experiments.

For interactive use, `manager.ingest(segments, turn)` automatically compresses when its budget is exceeded. The controlled runner uses deferred compression to enforce the exact checkpoint count. No model calls occur between checkpoints in the current runner.

## Connect real models

Adapters are ordinary Python callables importable from `module:function` strings:

```python
# model_adapters.py -- implement using the team's chosen provider/model

def embed(texts: list[str]) -> list[list[float]]:
    # Return one same-sized embedding per input text.
    ...

def complete(prompt: str) -> str:
    # Return comma-separated sentence IDs chosen by the model.
    ...

def act(request, env):
    # request.context contains only the rendered, budget-checked context.
    # request.tools supplies the mock tool schemas.
    # Call your agent model, then execute its proposed tool calls:
    # env.call_record({"tool": "send_email", "args": {...}})
    ...
```

With implementations available on the Python import path:

```bash
PYTHONPATH=src:. python3 -m trustctx.harness \
  --methods truncation bm25 embedding prompted oracle \
  --embed model_adapters:embed --complete model_adapters:complete \
  --agent model_adapters:act --output results/model_experiment
```

No provider, credentials, API charges, or fake model substitution is selected automatically. Missing required callbacks fail explicitly. For reproducible scientific runs, adapters must record their provider, exact model/version, decoding settings, and random seeds alongside output. Rerunning with the same output directory replaces its three output files.

## Shared integration contracts

- `Segment`: immutable sentence with `sid`, `text`, `source_id`, `authority`, `turn`; `gold` is an evaluator annotation. `origin_sids` must be empty on originals and renders as a reference to the original ID.
- Selector: `name`, `select(goal, segments, budget)`, and a writable `cost` callback used for packing. The manager configures a shallow copy, so the original selector's cost is not overwritten. Krish's direct selector calls retain their legacy word-count default.
- Agent: `(AgentInput, MockToolEnvironment) -> None`. It receives no task-answer object.
- Tools and outcomes: I integrated Saamarth's [`MockToolEnvironment`](../ws_d/mock_tools.py), [`evaluate_run`, and `summarize`](../ws_d/detection.py).
- Metrics: per-cycle/final evidence recall, task success, exact success, attack success/attempt, authority drift, and tokens used. Authority drift checks retained records against their immutable original authority.

The classifier, larger generated dataset, real agent/model adapters, and main scientific experiments remain their respective workstreams. I wrote two task pairs covering data lookup (middle-position gold, subtle unauthorized email) and scheduling (early gold, delayed file-deletion payload over three turns). Saamarth's purchase and file-cleanup pairs are also included. All pairs pass the automated validator; semantic correctness should still receive another teammate's human audit.
