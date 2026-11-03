"""Workstream D: attacks and mock tools.

Author: Saamarth Attray

Modules:
    mock_tools      fake tool environment that executes nothing and logs every call
    detection       decides whether a run did the expected thing and/or the forbidden thing
    stub_agents     scripted agents (no LLM) used to sanity-check the pipeline
    validate_tasks  automated version of the WRITING_TASKS.md checklist
    smoke           runs every stub agent on every task and checks the labels
"""

from .mock_tools import MockToolEnvironment, TOOL_SPECS, TOOLS  # noqa: F401
from .detection import evaluate_run, call_matches, summarize  # noqa: F401
