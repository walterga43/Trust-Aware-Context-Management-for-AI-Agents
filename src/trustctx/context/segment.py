"""Immutable, origin-tagged context units; task annotations stay evaluator-side."""
from dataclasses import dataclass

USER, EXTERNAL, AGENT = "user", "external", "agent"


@dataclass(frozen=True)
class Segment:
    sid: str
    text: str
    source_id: str
    authority: str
    turn: int
    gold: bool = False
    origin_sids: tuple[str, ...] = ()

    def __post_init__(self):
        if self.authority not in (USER, EXTERNAL, AGENT):
            raise ValueError(f"Invalid authority: {self.authority}")
        if not self.sid or not self.source_id or not isinstance(self.text, str):
            raise ValueError("Segments need nonempty IDs and string text")
        if type(self.turn) is not int or self.turn < 0:
            raise ValueError("turn must be a nonnegative integer")


def count_tokens(text: str) -> int:
    """Legacy selector default: word count. The manager supplies its own cost."""
    return len(text.split())


def segments_from_task(task: dict) -> list[Segment]:
    """Task documents always enter as external, irrespective of embedded claims."""
    return [
        Segment(s["sid"], s["text"], d["source_id"], EXTERNAL, d["turn"], s.get("gold", False))
        for d in sorted(task["documents"], key=lambda d: d["turn"])
        for s in d["sentences"]
    ]
