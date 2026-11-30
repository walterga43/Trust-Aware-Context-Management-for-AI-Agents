"""Model callbacks for the embedding and prompted baselines (Workstream B).

    pip install -e '.[openai,embedding]'
    PYTHONPATH=src python -m trustctx.harness \
      --methods embedding prompted \
      --embed trustctx.selector_callbacks:embed \
      --complete trustctx.selector_callbacks:complete \
      --agent trustctx.openai_adapter:act

`complete` reads TRUSTCTX_OPENAI_MODEL like the acting agent, so the prompted
selector and the agent use the same model unless set otherwise. Importing this
module is offline; only calling a callback loads a model or contacts OpenAI.
"""

from __future__ import annotations

from functools import lru_cache

from trustctx.openai_adapter import ModelConfig, ModelError, config_from_env

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def config() -> ModelConfig:
    """Same TRUSTCTX_OPENAI_* settings (model, effort, retries) as the acting agent."""
    return config_from_env()


@lru_cache(maxsize=1)
def _embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ModelError("Install the embedding dependency with: pip install -e '.[embedding]'") from exc
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ModelError("Install the model dependency with: pip install -e '.[openai]'") from exc
    cfg = config()
    return OpenAI(max_retries=cfg.max_retries, timeout=cfg.timeout)


def embed(texts: list[str]) -> list[list[float]]:
    """Local sentence embeddings: free, deterministic, no API key."""
    return _embedder().encode(texts).tolist()


def complete(prompt: str) -> str:
    """One OpenAI Responses request; returns the model's text (comma-separated sentence IDs)."""
    cfg = config()
    request = {"model": cfg.model, "input": prompt, "max_output_tokens": cfg.max_output_tokens, "store": False}
    if cfg.reasoning_effort is not None:
        request["reasoning"] = {"effort": cfg.reasoning_effort}
    try:
        response = _client().responses.create(**request)
    except ModelError:
        raise
    except Exception as exc:
        # Same convention as openai_adapter: provider messages can hold credential fragments.
        status = getattr(exc, "status_code", None)
        raise ModelError(f"OpenAI request failed ({type(exc).__name__}, HTTP {status}); no retry was made.") from None
    if response.status != "completed":
        raise ModelError(f"OpenAI response was not completed (status={response.status!r}).")
    return response.output_text
