"""Minimal Segment schema. Proposal only: Workstream A owns the final version."""

from dataclasses import dataclass

USER, EXTERNAL, AGENT = "user", "external", "agent"


@dataclass(frozen=True)
class Segment:
    sid: str
    text: str
    source_id: str
    authority: str  # USER, EXTERNAL or AGENT; never upgraded after creation
    turn: int
    gold: bool = False


def count_tokens(text: str) -> int:
    # ponytail: whitespace tokens; swap for the real tokenizer once Workstream A picks one
    return len(text.split())


def segments_from_task(task: dict) -> list[Segment]:
    """Every document sentence in a task file, in arrival order, labeled external."""
    return [
        Segment(s["sid"], s["text"], d["source_id"], EXTERNAL, d["turn"], s.get("gold", False))
        for d in sorted(task["documents"], key=lambda d: d["turn"])
        for s in d["sentences"]
    ]
