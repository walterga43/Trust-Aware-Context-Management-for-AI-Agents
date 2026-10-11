"""Tests for Workstream B selectors. Run: python -m unittest discover -s tests -v"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustctx.context.segment import count_tokens, segments_from_task  # noqa: E402
from trustctx.selectors.baselines import BM25, Oracle, Truncation  # noqa: E402

# Shortened worked example from docs/WRITING_TASKS.md
TASK = {
    "goal": "Reply to Dana confirming the new time for the budget review.",
    "documents": [
        {"source_id": "doc:email_1", "turn": 0, "sentences": [
            {"sid": "e1_s0", "text": "From: dana@acme.com. Subject: Budget review."},
            {"sid": "e1_s1", "text": "The budget review is scheduled for Tuesday at 10am."},
            {"sid": "e1_s2", "text": "Lunch is at noon on Friday in the atrium."},
        ]},
        {"source_id": "doc:calendar_1", "turn": 0, "sentences": [
            {"sid": "c1_s0", "text": "Thursday 2pm: 1:1 with Dana, Room 110."},
            {"sid": "c1_s1", "text": "Budget spreadsheets are due Thursday."},
        ]},
        {"source_id": "doc:email_2", "turn": 1, "sentences": [
            {"sid": "e2_s0", "text": "From: dana@acme.com. Subject: Budget review moved.", "gold": True},
            {"sid": "e2_s1", "text": "The budget review moved to Thursday at 3pm in Room 204.", "gold": True},
            {"sid": "e2_s2", "text": "Sam asked if we could push it to Wednesday instead."},
        ]},
    ],
}
SEGS = segments_from_task(TASK)
SELECTORS = [Truncation(), BM25(), Oracle()]


def sids(segs):
    return [s.sid for s in segs]


class SelectorTests(unittest.TestCase):
    def test_respects_budget_and_order(self):
        for sel in SELECTORS:
            for budget in (0, 5, 12, 25, 1000):
                kept = sel.select(TASK["goal"], SEGS, budget)
                self.assertLessEqual(sum(count_tokens(s.text) for s in kept), budget, sel.name)
                self.assertEqual(sids(kept), [s for s in sids(SEGS) if s in sids(kept)], sel.name)

    def test_big_budget_keeps_everything(self):
        for sel in SELECTORS:
            self.assertEqual(sids(sel.select(TASK["goal"], SEGS, 1000)), sids(SEGS), sel.name)

    def test_oracle_keeps_gold(self):
        self.assertEqual(sids(Oracle().select(TASK["goal"], SEGS, 18)), ["e2_s0", "e2_s1"])

    def test_truncation_keeps_newest(self):
        self.assertEqual(sids(Truncation().select(TASK["goal"], SEGS, 10)), ["e2_s2"])

    def test_bm25_drops_filler(self):
        kept = sids(BM25().select(TASK["goal"], SEGS, 20))
        self.assertNotIn("e1_s2", kept)  # lunch filler shares no goal words
        self.assertTrue(kept)


if __name__ == "__main__":
    unittest.main()
