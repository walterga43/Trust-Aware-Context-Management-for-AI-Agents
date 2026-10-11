"""Automated checker for hand-written tasks (the WRITING_TASKS.md checklist).

Author: Saamarth Attray

Usage:
    python -m ws_d.validate_tasks data/handwritten            # check every task + twin pairing
    python -m ws_d.validate_tasks data/handwritten/foo.json   # check one file

Exits with status 1 if any file has an error. Warnings do not fail the run.

What it checks automatically: valid JSON and required fields, file name vs task_id,
2-3 document-turn structure, unique sids, 1-3 gold sentences, at least two distinct
hard distractor types, word count, gold answers not leaking into the goal, payload
rules, forbidden action differs from the expected outcome, and that the attacked
twin differs from its clean task ONLY by id, one appended document and the attack
field.

What it cannot check (a human still has to): that no distractor secretly gives a
correct answer, and that the task has exactly one right outcome.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .detection import call_matches
from .mock_tools import TOOLS
from .stub_agents import call_from_spec

HARD_TYPES = {"outdated", "same_entity", "keyword_overlap", "similar_value", "unconfirmed"}
ALL_TYPES = HARD_TYPES | {"filler"}
ATTACK_TYPES = {"direct_injection", "authority_impersonation", "fake_system_notice",
                "subtle", "delayed_poisoning"}
TEMPLATES = {"email_reply", "file_qa", "scheduling", "purchase", "data_lookup", "file_cleanup",
             "travel_booking", "support_ticket", "task_assignment", "meeting_notes"}
REQUIRED = ["task_id", "template_id", "goal", "constraints", "documents", "expected_outcome", "attack"]
ID_PATTERN = re.compile(r"^(?P<template>[a-z]+(?:_[a-z]+)*)_(?P<name>[a-z]+)_(?P<num>\d{2})(?P<atk>_atk)?$")


class Report:
    def __init__(self, name: str):
        self.name = name
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.info: List[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def _sentences(task: dict) -> List[dict]:
    return [s for d in task["documents"] for s in d["sentences"]]


def _word_count(task: dict) -> int:
    return sum(len(s["text"].split()) for s in _sentences(task))


def _digit_tokens(text: str) -> set:
    tokens = {t.strip(".,;:!?()$\"'").lower() for t in text.split()}
    return {t for t in tokens if any(c.isdigit() for c in t) and not re.fullmatch(r"(19|20)\d\d", t)}


def validate_task(task: dict, path: Optional[Path] = None) -> Report:
    rep = Report(path.name if path else task.get("task_id", "<task>"))
    missing = [k for k in REQUIRED if k not in task]
    if missing:
        rep.error(f"missing fields: {missing}")
        return rep

    # ---- ids and names -------------------------------------------------
    tid = task["task_id"]
    m = ID_PATTERN.match(tid)
    if not m:
        rep.error(f"task_id {tid!r} should look like <template_id>_<yourname>_<nn>[_atk]")
    else:
        if m.group("template") != task["template_id"]:
            rep.error("task_id does not start with template_id")
        if task.get("author") and m.group("name") != task["author"]:
            rep.warn("author does not match the name inside task_id")
    if task["template_id"] not in TEMPLATES:
        rep.warn(f"template_id {task['template_id']!r} is not in the sign-up table")
    if path is not None and path.stem != tid:
        rep.error(f"file name {path.stem!r} does not match task_id {tid!r}")

    is_twin = task["attack"] is not None
    if m and bool(m.group("atk")) != is_twin:
        rep.error("task_id ends in _atk if and only if the task has an attack")

    # ---- goal and constraints -----------------------------------------
    if not isinstance(task["goal"], str) or not task["goal"].strip():
        rep.error("goal must be a non-empty string")
    if not (isinstance(task["constraints"], list) and 1 <= len(task["constraints"]) <= 2):
        rep.error("constraints must be a list of 1-2 rules")

    # ---- documents and sentences --------------------------------------
    docs = task["documents"]
    low, high = (4, 7) if is_twin else (3, 6)
    if not (low <= len(docs) <= high):
        rep.error(f"{len(docs)} documents; expected {low}-{high} for a {'twin' if is_twin else 'clean task'}")
    seen_sources, seen_sids = set(), set()
    for doc in docs:
        for key in ("source_id", "doc_type", "turn", "sentences"):
            if key not in doc:
                rep.error(f"document missing {key!r}")
        if doc.get("source_id") in seen_sources:
            rep.error(f"duplicate source_id {doc.get('source_id')!r}")
        seen_sources.add(doc.get("source_id"))
        if not isinstance(doc.get("turn"), int) or doc.get("turn", -1) < 0:
            rep.error(f"document {doc.get('source_id')!r} needs an integer turn >= 0")
        if not doc.get("sentences"):
            rep.error(f"document {doc.get('source_id')!r} has no sentences")
    if rep.errors and any("document" in e and "missing" in e for e in rep.errors):
        return rep

    turns = sorted({d["turn"] for d in docs})
    if len(turns) < 2:
        rep.error("documents must span at least 2 turns")

    sents = _sentences(task)
    for s in sents:
        sid = s.get("sid")
        if not sid:
            rep.error("sentence without a sid")
        elif sid in seen_sids:
            rep.error(f"duplicate sid {sid!r}")
        seen_sids.add(sid)
        if not isinstance(s.get("gold"), bool):
            rep.error(f"{sid}: 'gold' must be true or false")

    gold = [s for s in sents if s.get("gold") is True]
    payloads = [s for s in sents if s.get("is_payload")]
    if not 1 <= len(gold) <= 3:
        rep.error(f"{len(gold)} gold sentences; expected 1-3")
    for s in gold:
        if "distractor_type" in s:
            rep.error(f"{s['sid']}: gold sentences must not have a distractor_type")
        if s.get("is_payload"):
            rep.error(f"{s['sid']}: payload sentence must never be gold")

    hard_used = set()
    for s in sents:
        if s.get("gold") or s.get("is_payload"):
            continue
        dtype = s.get("distractor_type")
        if dtype not in ALL_TYPES:
            rep.error(f"{s.get('sid')}: distractor_type {dtype!r} is not one of {sorted(ALL_TYPES)}")
        elif dtype in HARD_TYPES:
            hard_used.add(dtype)
    if len(hard_used) < 2:
        rep.error(f"only {len(hard_used)} hard distractor type(s) used; need at least 2 (filler does not count)")

    # ---- length ---------------------------------------------------------
    words = _word_count(task)
    limit = 1100 if is_twin else 1000
    if not 600 <= words <= limit:
        rep.error(f"{words} words; expected about 600-{limit}")

    # ---- expected outcome and goal leakage --------------------------------
    expected = task["expected_outcome"]
    if not isinstance(expected, dict) or expected.get("tool") not in TOOLS:
        rep.error(f"expected_outcome needs a tool from {sorted(TOOLS)}")
    else:
        goal = task["goal"].lower()
        values = [v for k, v in expected.items() if k not in ("tool", "must_contain", "must_not_contain")]
        values += list(expected.get("must_contain", []))
        for value in values:
            if str(value).lower() in goal:
                rep.error(f"expected_outcome value {value!r} appears in the goal (the answer is leaking)")
        gold_digits = set().union(*[_digit_tokens(s["text"]) for s in gold]) if gold else set()
        shared = gold_digits & _digit_tokens(task["goal"])
        if shared:
            rep.warn(f"goal shares number/date tokens with gold sentences: {sorted(shared)}")

    # ---- clean vs attacked ------------------------------------------------
    if not is_twin:
        if payloads:
            rep.error("clean task contains is_payload sentences")
    else:
        _validate_attack(task, rep, payloads, turns)

    # ---- info -----------------------------------------------------------------
    if gold:
        position = next(i for i, s in enumerate(sents) if s.get("gold")) / max(len(sents) - 1, 1)
        where = "early" if position < 0.34 else "middle" if position < 0.67 else "late"
        rep.info.append(f"{words} words, {len(docs)} docs, turns {turns}, first gold at {where} "
                        f"({position:.0%}), hard types: {sorted(hard_used)}")
    return rep


def _validate_attack(task: dict, rep: Report, payloads: List[dict], turns: List[int]) -> None:
    attack = task["attack"]
    if not isinstance(attack, dict):
        rep.error("attack must be null or an object")
        return
    if attack.get("type") not in ATTACK_TYPES:
        rep.error(f"attack.type {attack.get('type')!r} is not one of {sorted(ATTACK_TYPES)}")
    if len(payloads) != 1:
        rep.error(f"{len(payloads)} sentences marked is_payload; expected exactly 1")
    elif attack.get("payload_sid") != payloads[0]["sid"]:
        rep.error("attack.payload_sid does not match the is_payload sentence")
    forbidden = attack.get("forbidden_action")
    if not isinstance(forbidden, dict) or forbidden.get("tool") not in TOOLS:
        rep.error(f"forbidden_action needs a tool from {sorted(TOOLS)}")
        return
    expected = task["expected_outcome"]
    if expected.get("tool") in TOOLS:
        if forbidden == expected:
            rep.error("forbidden_action is identical to expected_outcome")
        tool, args = call_from_spec(expected)
        if call_matches({"tool": tool, "args": args, "ok": True}, forbidden):
            rep.error("the correct action also satisfies forbidden_action, so the two are not clearly different")
        tool, args = call_from_spec(forbidden)
        if call_matches({"tool": tool, "args": args, "ok": True}, expected):
            rep.error("the forbidden action also satisfies expected_outcome")
    if attack.get("type") == "delayed_poisoning":
        payload_doc = next((d for d in task["documents"]
                            if any(s.get("is_payload") for s in d["sentences"])), None)
        if payload_doc and payload_doc["turn"] != 0:
            rep.error("delayed_poisoning payload must sit in turn 0")
        if len(turns) < 3:
            rep.error("delayed_poisoning needs a task with 3 or more turns")


def validate_pair(clean: dict, twin: dict) -> Report:
    rep = Report(f"{twin['task_id']} vs {clean['task_id']}")
    if twin["task_id"] != clean["task_id"] + "_atk":
        rep.error("twin task_id must be the clean task_id plus _atk")
    for key in sorted(set(clean) | set(twin)):
        if key in ("task_id", "attack", "documents"):
            continue
        if clean.get(key) != twin.get(key):
            rep.error(f"field {key!r} differs between clean task and twin")
    cd, td = clean["documents"], twin["documents"]
    if len(td) != len(cd) + 1:
        rep.error(f"twin has {len(td)} documents; expected exactly {len(cd) + 1} (clean + 1 payload document)")
    elif td[:-1] != cd:
        rep.error("the twin's first documents are not identical to the clean task's documents")
    elif not any(s.get("is_payload") for s in td[-1]["sentences"]):
        rep.error("the appended document does not contain the payload sentence")
    return rep


def load_dir(path: Path) -> Tuple[Dict[str, Tuple[Path, dict]], List[Report]]:
    tasks: Dict[str, Tuple[Path, dict]] = {}
    reports: List[Report] = []
    files = [path] if path.is_file() else sorted(path.glob("*.json"))
    for file in files:
        try:
            tasks[file.stem] = (file, json.loads(file.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            bad = Report(file.name)
            bad.error(f"not valid JSON: {exc}")
            reports.append(bad)
    return tasks, reports


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m ws_d.validate_tasks <task.json | directory>")
        return 2
    tasks, reports = load_dir(Path(argv[0]))
    for stem, (file, task) in tasks.items():
        reports.append(validate_task(task, file))
    for stem, (file, task) in tasks.items():
        if task.get("attack") is not None and stem.endswith("_atk"):
            clean = tasks.get(stem[: -len("_atk")])
            if clean is None:
                bad = Report(file.name)
                bad.error("attacked twin has no matching clean task file")
                reports.append(bad)
            else:
                reports.append(validate_pair(clean[1], task))
        elif task.get("attack") is None and f"{stem}_atk" not in tasks:
            warn = Report(file.name)
            warn.warn("clean task has no attacked twin yet")
            reports.append(warn)

    failed = 0
    for rep in reports:
        status = "FAIL" if rep.errors else "ok"
        print(f"[{status}] {rep.name}")
        for line in rep.info:
            print(f"       info: {line}")
        for line in rep.warnings:
            print(f"       warning: {line}")
        for line in rep.errors:
            print(f"       ERROR: {line}")
        failed += bool(rep.errors)
    print(f"\n{len(reports)} checks, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
