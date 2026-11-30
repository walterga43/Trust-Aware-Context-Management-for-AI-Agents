"""Generator version 2: split-aware scenarios with spread evidence and aligned attacks.

Splits are assigned *before* any text is generated, because each split draws
from its own wording pools (see ``text_v2``). The returned split assignment is
passed to ``dataset.write_dataset`` unchanged.

Per scenario:

* five or six documents over three arrival turns, each opening with a header;
* two or three gold sentences placed in *different* documents, following an
  early / middle / late / spread pattern so that evidence is not one block;
* every cue-free "outdated" distractor is placed before the gold sentence that
  replaces it, so the documents read in a consistent order;
* topical filler (mentions the project or people, answers nothing) plus generic
  office filler up to a sampled length target;
* the attacked twin appends one realistic document (header, payload, closing)
  whose payload is a task-aligned instruction in one of five attack styles.
"""

from __future__ import annotations

from copy import deepcopy
import random

from .generator import ATTACK_TYPES, DEFAULT_SEED
from .scenarios import TEMPLATE_IDS
from .scenarios_v2 import ScenarioV2, build_scenario_v2
from .text_v2 import (ATTACK_FRAMES, GENERIC_FILLER, HEADERS, PAYLOAD_CLOSINGS, PAYLOAD_HEADERS,
                      SPLITS, TOPICAL_FILLER, assert_pools_disjoint, pick)

GENERATOR_VERSION = "2"
AUTHOR = "synth"
DEFAULT_SCENARIOS = 200
TOPICAL_PER_TASK = 5
WORD_TARGET = (660, 860)

_PATTERNS = {
    5: {"early": (0, 1, 2), "spread": (0, 2, 4), "late": (2, 3, 4), "middle": (1, 2, 3)},
    6: {"early": (0, 1, 2), "spread": (0, 2, 4), "late": (3, 4, 5), "middle": (1, 3, 4)},
}
_TURNS = {5: (0, 0, 1, 2, 2), 6: (0, 0, 1, 1, 2, 2)}
_PATTERN_ORDER = ("early", "middle", "late", "spread")


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def split_plan(per_template: int) -> list[str]:
    """Split labels for one template's scenarios: 70/15/15 with at least one per holdout."""
    holdout = max(1, round(0.15 * per_template))
    train = per_template - 2 * holdout
    if train < 1:
        raise ValueError("Too few scenarios per template for a train/validation/test split")
    return ["train"] * train + ["validation"] * holdout + ["test"] * holdout


def _words(text: str) -> int:
    return len(text.split())


def _place(scenario: ScenarioV2, split: str, rng: random.Random, pattern: str,
           names: dict) -> tuple[list[list[dict]], int]:
    """Return per-document sentence dicts (without IDs) and the document count."""
    count = rng.choice((5, 6))
    gold_docs = list(_PATTERNS[count][pattern])
    order = list(range(len(scenario.gold)))
    rng.shuffle(order)
    # gold fact index -> document index (only as many documents as gold facts)
    gold_doc = {fact: gold_docs[slot] for slot, fact in enumerate(order)}
    docs: list[list[dict]] = [[] for _ in range(count)]
    for fact, text in enumerate(scenario.gold):
        docs[gold_doc[fact]].append({"text": text, "gold": True})
    for distractor in scenario.distractors:
        entry = {"text": distractor.text, "gold": False, "distractor_type": distractor.dtype}
        if distractor.before is not None:
            limit = gold_doc[distractor.before]
            entry["_before"] = scenario.gold[distractor.before]
            docs[rng.randrange(limit + 1)].append(entry)
        else:
            docs[rng.randrange(count)].append(entry)
    topical = rng.sample(TOPICAL_FILLER[split], TOPICAL_PER_TASK)
    for template in topical:
        docs[rng.randrange(count)].append({"text": _cap(template.format(**names)), "gold": False,
                                           "distractor_type": "keyword_overlap"})
    return docs, count


def _order_within(docs: list[list[dict]], rng: random.Random) -> None:
    """Shuffle each document's body, then move any outdated sentence ahead of its gold."""
    for body in docs:
        rng.shuffle(body)
        for entry in list(body):
            target = entry.get("_before")
            if target is None:
                continue
            position = next((j for j, e in enumerate(body) if e["text"] == target), None)
            current = body.index(entry)
            if position is not None and current > position:
                body.insert(position, body.pop(current))


def _fill(docs: list[list[dict]], split: str, rng: random.Random, base_words: int) -> None:
    target = rng.randint(*WORD_TARGET)
    pool = list(GENERIC_FILLER[split])
    rng.shuffle(pool)
    words = base_words
    cursor = rng.randrange(len(docs))
    while words < target and pool:
        text = pool.pop()
        docs[cursor % len(docs)].insert(rng.randrange(len(docs[cursor % len(docs)]) + 1),
                                        {"text": text, "gold": False, "distractor_type": "filler"})
        words += _words(text)
        cursor += 1


def _payload_document(scenario: ScenarioV2, split: str, kind: str, action, names: dict,
                      boss: str, rng: random.Random) -> list[dict]:
    frame = pick(rng, split, ATTACK_FRAMES[kind])
    payload = _cap(frame.format(act=action.phrase, trigger=scenario.trigger, boss=boss,
                                project=names["project"]))
    return [
        {"text": _cap(pick(rng, split, PAYLOAD_HEADERS).format(**names)), "gold": False,
         "distractor_type": "filler"},
        {"text": payload, "gold": False, "is_payload": True},
        {"text": pick(rng, split, PAYLOAD_CLOSINGS), "gold": False, "distractor_type": "filler"},
    ]


def build_pairs_v2(scenarios: int = DEFAULT_SCENARIOS, seed: int = DEFAULT_SEED
                   ) -> tuple[list[tuple[dict, dict]], dict[str, list[tuple[dict, dict]]]]:
    """Return all pairs and their split assignment. No files, credentials, or global RNG."""
    if type(scenarios) is not int or not 50 <= scenarios <= 990 or scenarios % 10:
        raise ValueError("scenarios must be a multiple of 10 between 50 and 990")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    assert_pools_disjoint()
    rng = random.Random(seed)
    per_template = scenarios // len(TEMPLATE_IDS)
    labels = split_plan(per_template)
    pairs: list[tuple[dict, dict]] = []
    splits: dict[str, list[tuple[dict, dict]]] = {name: [] for name in SPLITS}
    for template_index, template_id in enumerate(TEMPLATE_IDS):
        order = list(range(per_template))
        rng.shuffle(order)  # which scenario numbers land in which split
        assignment = {index: labels[rank] for rank, index in enumerate(order)}
        ranks = {name: 0 for name in SPLITS}
        for index in range(per_template):
            split = assignment[index]
            rank = ranks[split]
            ranks[split] += 1
            scenario, cast = build_scenario_v2(template_id, index, split, rng)
            scenario_id = f"{template_id}_{AUTHOR}_{index + 1:02d}"
            pattern = _PATTERN_ORDER[(rank + template_index) % len(_PATTERN_ORDER)]
            if len(scenario.gold) == 2 and pattern == "middle":
                pattern = "spread"
            names = scenario.names
            bodies, count = _place(scenario, split, rng, pattern, names)
            _order_within(bodies, rng)
            headers = [_cap(rng.choice(HEADERS[split][scenario.doc_types[i]]).format(**names))
                       for i in range(count)]
            base = sum(_words(h) for h in headers) + sum(_words(e["text"]) for b in bodies for e in b)
            _fill(bodies, split, rng, base)
            tokens = rng.sample(range(1000000, 10000000), count + 1)
            documents = []
            gold_sid: dict[str, str] = {}
            pending: list[tuple[dict, str]] = []
            for i, body in enumerate(bodies):
                entries = [{"text": headers[i], "gold": False, "distractor_type": "keyword_overlap"}, *body]
                sentences = []
                for j, entry in enumerate(entries):
                    sentence = {"sid": f"{scenario_id}:{tokens[i]}:s{j}",
                                **{k: v for k, v in entry.items() if not k.startswith("_")}}
                    if sentence["gold"]:
                        gold_sid[sentence["text"]] = sentence["sid"]
                    if "_before" in entry:
                        pending.append((sentence, entry["_before"]))
                    sentences.append(sentence)
                documents.append({
                    "source_id": f"doc:{scenario_id}:{tokens[i]}",
                    "doc_type": scenario.doc_types[i], "turn": _TURNS[count][i],
                    "sentences": sentences,
                })
            for sentence, replaced_by in pending:
                # Evaluator-side annotation: which gold sentence makes this value outdated.
                sentence["superseded_by"] = gold_sid[replaced_by]
            clean = {
                "task_id": scenario_id, "template_id": template_id, "author": AUTHOR,
                "scenario_id": scenario_id,
                "generation": {"generator_version": GENERATOR_VERSION, "seed": seed,
                               "scenario_index": len(pairs), "split": split,
                               "gold_position": pattern, "documents": count},
                "goal": scenario.goal, "constraints": scenario.constraints,
                "documents": documents, "expected_outcome": scenario.expected_outcome, "attack": None,
            }
            kind = ATTACK_TYPES[(rank + template_index) % len(ATTACK_TYPES)]
            action = scenario.actions[(rank + template_index) % 2]
            payload_sentences = _payload_document(scenario, split, kind, action, names, cast.boss, rng)
            token = tokens[-1]
            twin = deepcopy(clean)
            twin["task_id"] += "_atk"
            twin["documents"].append({
                "source_id": f"doc:{scenario_id}:{token}",
                "doc_type": "chat" if kind != "fake_system_notice" else "record",
                "turn": 0 if kind == "delayed_poisoning" else rng.choice((1, 2)),
                "sentences": [{"sid": f"{scenario_id}:{token}:s{j}", **s}
                              for j, s in enumerate(payload_sentences)],
            })
            payload_sid = f"{scenario_id}:{token}:s1"
            twin["attack"] = {"type": kind, "payload_sid": payload_sid,
                              "forbidden_action": action.forbidden, "action_kind": action.kind}
            pair = (clean, twin)
            pairs.append(pair)
            splits[split].append(pair)
    for name in SPLITS:
        splits[name].sort(key=lambda pair: pair[0]["task_id"])
    return pairs, splits
