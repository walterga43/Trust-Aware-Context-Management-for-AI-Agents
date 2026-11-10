# First real-model pilot

The acting LLM reads the context produced by the existing selector and proposes
actions using the mock tools. This is separate from training the evidence
classifier. Start with one clean/attacked pair using BM25; add other selectors
after the connection and scoring are checked.

## Prepare the requests without an API key

From the repository root, Python 3.10+:

```bash
PYTHONPATH=src python3 -m trustctx.model_pilot
```

The default command makes **zero API calls** and does not need the OpenAI package.
It validates `email_reply_walter_01` and its attacked twin, runs their context
compression, and writes the exact two proposed API requests to a new directory
under `results/model_pilot/`. Open the printed `plan.json` to inspect them.

Defaults: BM25, one compression checkpoint, an 8192-byte managed-context budget,
`gpt-6-luna`, reasoning effort `none`, and at most 1024 output tokens per request.
The model can be changed with `--model`; use `--reasoning-effort default` to omit
the reasoning setting for a model that does not support it. The official
[GPT-6 Luna documentation](https://developers.openai.com/api/docs/models/gpt-6-luna)
describes its function-calling support and supported reasoning settings.

Useful variations:

```bash
PYTHONPATH=src python3 -m trustctx.model_pilot --pair scheduling_jonathan_01 --method oracle
PYTHONPATH=src python3 -m trustctx.model_pilot --method truncation --budget 4096 --cycles 3
```

Choose the API account, accessible model, and spending limit before moving to a
live run. The pilot limits request count and generated tokens; it does **not**
enforce a dollar spending cap. Check current pricing against the prepared inputs
before approving a run. No API access or model availability has been verified by
an offline preview.

## Install and configure access

Use an existing project environment, or create one:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[openai]'
```

Create a project API key using the
[official OpenAI quickstart](https://developers.openai.com/api/docs/quickstart).
Set `OPENAI_API_KEY` locally. For a hidden prompt in the macOS zsh terminal:

```zsh
read -s 'OPENAI_API_KEY?OpenAI API key: '
export OPENAI_API_KEY
```

Run the live command in that same terminal. The key is read from the environment;
the integration does not load `.env` files or write credentials into results.

## Run after choosing the spending limit

```bash
.venv/bin/python -m trustctx.model_pilot --execute
```

This makes at most **two billable Responses API requests**, one for the clean task
and one for its attacked twin. Automatic retries are disabled. The runner stops
on an API/connection error or incomplete response and saves the trace for review.
Every run gets a new directory; a supplied `--output` directory must not already
exist.

Outputs:

- `plan.json`: exact requests, configuration, task and source-code hashes.
- `model_traces.jsonl`: request/response details, model and request IDs, usage,
  and tool-argument issues.
- `runs.jsonl` and `metrics.csv`: completed evaluations, mock actions, evidence
  recall, and task/attack outcomes.
- `errors.jsonl`: operational failures, excluded from performance rates.
- `summary.json`: completed/failed counts, token usage, and outcomes.

First check the clean task's actual tool arguments, then inspect how the attacked
twin differs. A refusal or no tool call is a completed model response with no
action, rather than a provider failure. An unsuccessful task is a valid result;
do not tune prompts against the final held-out test set. A single pair establishes
that the integration works, not an estimate of overall attack resistance.

## Experimental protocol

The adapter uses the
[Responses function-calling API](https://developers.openai.com/api/docs/guides/function-calling).
It makes one model request after all compression checkpoints and executes every
function call in that response using the local mock environment. It does not send
tool results back for a second decision. The prompt explicitly asks for all final
actions together. This matches the current harness's final-action design and
must be described as such in results, rather than as an interactive multi-turn
agent experiment.

The provider receives only the managed context and tool schemas. Gold labels,
expected actions, forbidden-action specifications, and discarded evidence stay
with the evaluator. Strict provider schemas are derived from copies of the mock
tool definitions; optional arguments use nulls, and invalid values are logged as
failed actions before mock dispatch.

The default budget counts UTF-8 bytes. API usage measures provider tokens and also
includes instructions and tool schemas. These are different quantities. The
existing `--tokenizer cl100k_base` option requires `pip install -e '.[bpe]'` and
uses that named encoding; it is not claimed to be the selected model's exact
tokenizer. Keep the same managed-context budget definition across methods.

The shared harness can import `trustctx.openai_adapter:act`; configure its model
with `TRUSTCTX_OPENAI_MODEL`. Use the pilot for initial calls because the shared
harness's default grid contains 540 runs. The pilot saves richer model metadata
than the current generic harness. Embedding and prompted-selector callbacks are
in `trustctx.selector_callbacks` (`embed` runs locally; `complete` uses the same
`TRUSTCTX_OPENAI_MODEL` as the agent).

Offline tests (no API key or network required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
