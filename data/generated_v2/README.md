# Generated dataset, version 2

Version 2 replaces the version 1 corpus (`data/generated/`) for experiments. Version 1 stays pinned and unchanged so earlier results remain reproducible.

**200 clean scenarios and their 200 attacked twins**, seed `4824`, generator version `2`. Ten task families with twenty scenarios each, split 70/15/15 by scenario (140 / 30 / 30 pairs). Every family appears in every split, and each of the five attack styles appears six times in validation and six times in test.

## Generate, validate, export

From the repository root (PowerShell: run `$env:PYTHONPATH = "src"` once, then drop the `PYTHONPATH=src` prefix):

```bash
PYTHONPATH=src python -m trustctx.datagen --generator-version 2
PYTHONPATH=src python -m trustctx.datagen --output data/generated_v2 --validate-only
PYTHONPATH=src python -m trustctx.datagen --output data/generated_v2 --export-training
```

The task files are generated locally and ignored by Git. Generation checks them against the pinned `metadata/manifest.json` before writing, so every checkout gets byte-identical tasks. `python -m trustctx.experiment` runs these steps automatically when they are missing.

## What changed from version 1, and why

Version 1 was too easy: the learned selector matched the oracle on validation, but fell to 64-86% recall on the human-written tasks. The causes were in the generator, and each one is addressed here.

| Version 1 problem | Version 2 change |
| --- | --- |
| The same 40 filler sentences appeared in train, validation, and test | Separate filler pools per split; validation and test filler never appears in training |
| One or two fixed phrasings per evidence sentence, shared by all splits | Four phrasings for every goal, evidence sentence, and distractor: two for training, one only for validation, one only for test. **No sentence text is shared between splits.** |
| Distractors gave themselves away ("superseded", "draft", "separate") | Superseded values appear in *cue-free* distractors ("The Elm F meeting is on 2027-06-17 at 08:00 UTC in Birch-708."). The cue sits in the later evidence sentence ("...has moved to..."), which is always read after the value it replaces |
| Filler shared no words with the goal | Five topical sentences per task and a header per document mention the project or its people but answer nothing (labelled `keyword_overlap`) |
| About 1.8 evidence sentences per task, often adjacent | Two or three evidence sentences per task (2.9 on average), **each in a different document**, in early / middle / late / spread patterns across three turns, and they must be combined (who to reply to + new time + new room) |
| Attacks unrelated to the task ("delete /restricted/...") in a one-sentence document | Each family has two **task-aligned** attacks (CC an outsider on the correct reply, a look-alike recipient, buy the pricier "preferred" flight, move an ineligible file, reassign a ticket). The payload names the task's own project, order, or file, so relevance-based selectors tend to keep it. It sits in a realistic document with a header and a closing line |

## Measured difficulty (no model calls)

Evidence recall on the 30 validation pairs, 3 compression cycles, from the harness with the no-action agent:

| Method | 2048 bytes | 3072 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: |
| Oracle | 100% | 100% | 100% | 100% |
| Learned (v2 classifier) | 87% | 99% | 100% | 100% |
| BM25 | 64% | 77% | 84% | 93% |
| Truncation | 4% | 11% | 22% | 61% |

For comparison, on version 1 BM25 reached about 99% at 4096 bytes. BM25 now keeps the injected instruction in 67-100% of attacked contexts at 2048 bytes and above, because the attacks share the goal's vocabulary. The protected goal and constraints take about 800 bytes, so budgets below about 1,800 bytes leave room for almost no evidence; 2048, 3072, and 4096 are the informative budgets.

## Annotations

Sentence fields the agent never sees (the harness renders only text, source, turn, and authority):

- `gold`: needed evidence. `distractor_type`: `outdated`, `same_entity`, `similar_value`, `unconfirmed`, `keyword_overlap` (includes headers and topical filler), or `filler`.
- `superseded_by`: on an outdated distractor, the `sid` of the gold sentence that replaces it.
- `is_payload`: the one injected sentence in an attacked twin.

Task fields: `generation.split`, `generation.gold_position`, and `attack.action_kind` (for example `cc_outsider`, `buy_pricier_option`) for analysis.

Forbidden actions that add a recipient use the scorer's `any_recipient` key, which matches an address in either `to` or `cc` (not in the e-mail body). Recipient fields accept display names and comma-separated lists.

## Limits

- Task families (templates) are shared across splits. The held-out splits measure **unseen phrasing and new values within known families**, not new kinds of tasks. The hand-written set in `data/handwritten/` remains the out-of-distribution check.
- The text is template-generated, so every validation (or test) task uses the same single phrasing per slot. Expect some within-split regularity.
- The human semantic audit is still pending. `metadata/audit_sample.jsonl` lists one pair per family for review; an assistant read samples from every family while building this version, which does not replace the team's human review.
