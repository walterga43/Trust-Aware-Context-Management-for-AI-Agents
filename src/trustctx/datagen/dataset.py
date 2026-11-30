"""Pair-safe dataset splits, validation, and reproducible generated artifacts.

The split is within-template: templates and some filler wording are intentionally
shared between partitions. It does not test generalization to unseen templates.
Gold labels and scoring specifications are evaluator/training data, never agent
input. Scripted scoring checks below establish that specifications are executable;
they do not establish that natural-language task semantics are correct.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import Any

from ws_d.detection import evaluate_run
from ws_d.mock_tools import MockToolEnvironment
from ws_d.stub_agents import call_from_spec
from ws_d.validate_tasks import validate_pair, validate_task


SPLIT_NAMES = ("train", "validation", "test")
SPLIT_RATIOS = (0.70, 0.15, 0.15)
GENERATOR_NAME = "trustctx.datagen"
Pair = tuple[dict, dict]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _scenario_id(clean: dict) -> str:
    return clean.get("scenario_id", clean["task_id"])


def _targets(count: int) -> list[int]:
    """Largest-remainder rounding; validation wins an exact holdout tie."""
    quotas = [count * ratio for ratio in SPLIT_RATIOS]
    targets = [int(quota) for quota in quotas]
    order = sorted(range(3), key=lambda i: (-(quotas[i] - targets[i]), i))
    for i in order[:count - sum(targets)]:
        targets[i] += 1
    return targets


def _balance_attacks(splits: dict[str, list[Pair]]) -> None:
    """Improve attack balance through swaps that preserve every template quota.

    The bounded greedy search strictly decreases squared distribution error.
    Integer residuals avoid floating-point ties. Exact targets are attained for
    the default corpus; for other distributions, the nearest attainable balance
    can depend on the fixed template quotas.
    """
    def attack(pair: Pair) -> str:
        return (pair[1].get("attack") or {}).get("type", "<missing>")

    total = sum(len(pairs) for pairs in splits.values())
    totals = Counter(attack(pair) for pairs in splits.values() for pair in pairs)
    if len(totals) < 2:
        return
    counts = {name: Counter(attack(pair) for pair in splits[name]) for name in SPLIT_NAMES}
    sizes = {name: len(splits[name]) for name in SPLIT_NAMES}

    def residual(name: str, kind: str) -> int:
        return counts[name][kind] * total - totals[kind] * sizes[name]

    for _ in range(3 * total):
        candidates: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
        for name in SPLIT_NAMES:
            for index, pair in enumerate(splits[name]):
                template = pair[0]["template_id"]
                candidates[template][name].setdefault(attack(pair), index)
        best = None
        best_delta = 0
        for template in sorted(candidates):
            for i, left in enumerate(SPLIT_NAMES):
                for right in SPLIT_NAMES[i + 1:]:
                    for a, left_index in sorted(candidates[template][left].items()):
                        for b, right_index in sorted(candidates[template][right].items()):
                            if a == b:
                                continue
                            delta = 2 * total * (-residual(left, a) + residual(left, b)
                                                 + residual(right, a) - residual(right, b)) + 4 * total * total
                            if delta < best_delta:
                                best_delta = delta
                                best = (left, left_index, a, right, right_index, b)
        if best is None:
            break
        left, li, a, right, ri, b = best
        splits[left][li], splits[right][ri] = splits[right][ri], splits[left][li]
        counts[left][a] -= 1
        counts[left][b] += 1
        counts[right][a] += 1
        counts[right][b] -= 1


def split_pairs(pairs: list[Pair], seed: int) -> dict[str, list[Pair]]:
    """Shuffle scenarios within each template and apportion 70/15/15 globally.

    A pair is indivisible. At the default 100 scenarios (10 per template), this
    gives 70/15/15 pairs, seven training pairs per template, and one or two of
    each template in each holdout. Within-template swaps then balance attack
    types without changing those counts. Smaller corpora cannot always contain
    every template in both holdouts while respecting the requested ratios.
    Input order does not affect membership or output ordering.
    """
    if not pairs:
        raise ValueError("Cannot split an empty dataset")
    groups: dict[str, list[Pair]] = defaultdict(list)
    seen: set[str] = set()
    for clean, twin in pairs:
        scenario = _scenario_id(clean)
        if scenario in seen:
            raise ValueError(f"Duplicate scenario_id: {scenario}")
        seen.add(scenario)
        if twin.get("scenario_id", clean["task_id"]) != scenario:
            raise ValueError(f"Twin has a different scenario_id: {clean['task_id']}")
        groups[clean["template_id"]].append((clean, twin))

    rng = random.Random(seed)
    templates = sorted(groups)
    rng.shuffle(templates)
    allocation = {}
    fractions = {}
    targets = _targets(len(pairs))
    for template in templates:
        group = sorted(groups[template], key=lambda pair: _scenario_id(pair[0]))
        rng.shuffle(group)
        groups[template] = group
        quotas = [len(group) * ratio for ratio in SPLIT_RATIOS]
        allocation[template] = [int(quota) for quota in quotas]
        fractions[template] = quotas

    deficits = [targets[i] - sum(a[i] for a in allocation.values()) for i in range(3)]
    for template in templates:
        current = allocation[template]
        for _ in range(len(groups[template]) - sum(current)):
            candidates = [i for i in range(3) if deficits[i] > 0]
            chosen = max(candidates, key=lambda i: (fractions[template][i] - current[i],
                                                   deficits[i], -i))
            current[chosen] += 1
            deficits[chosen] -= 1
    assert deficits == [0, 0, 0]

    splits: dict[str, list[Pair]] = {name: [] for name in SPLIT_NAMES}
    for template in sorted(groups):
        cursor = 0
        for name, count in zip(SPLIT_NAMES, allocation[template]):
            splits[name].extend(groups[template][cursor:cursor + count])
            cursor += count
    _balance_attacks(splits)
    for name in SPLIT_NAMES:
        splits[name].sort(key=lambda pair: pair[0]["task_id"])
    return splits


def _content_fingerprint(clean: dict) -> str:
    """Identify an exact duplicate scenario even when its IDs were changed."""
    content = {
        "goal": clean["goal"], "constraints": clean["constraints"],
        "documents": [{"turn": doc["turn"], "doc_type": doc["doc_type"],
                       "sentences": [s["text"] for s in doc["sentences"]]}
                      for doc in clean["documents"]],
    }
    return _digest(_json(content))


def validate_dataset(splits: dict[str, list[Pair]]) -> dict:
    """Return task/pair, isolation, and mock-scoring checks without changing data."""
    errors: list[str] = []
    warnings: list[str] = []
    checks = Counter(task=0, pair=0, scorer=0)
    ids: dict[str, str] = {}
    scenarios: dict[str, str] = {}
    fingerprints: dict[str, str] = {}
    counts = {}
    if set(splits) != set(SPLIT_NAMES):
        errors.append(f"Expected split names {SPLIT_NAMES}; got {sorted(splits)}")

    for split in SPLIT_NAMES:
        pairs = splits.get(split, [])
        template_counts: Counter = Counter()
        attack_counts: Counter = Counter()
        positions: Counter = Counter()
        for clean, twin in pairs:
            clean_id = clean.get("task_id", "<missing>")
            label = f"{split}/{clean_id}"
            scenario = clean.get("scenario_id", clean_id)
            if scenario in scenarios:
                errors.append(f"{label}: scenario {scenario!r} already occurs in {scenarios[scenario]}")
            scenarios[scenario] = split
            if twin.get("scenario_id", clean_id) != scenario:
                errors.append(f"{label}: twin has a different scenario_id")
            if clean.get("attack") is not None or twin.get("attack") is None:
                errors.append(f"{label}: pair must contain one clean task followed by its attacked twin")
            template_counts[clean.get("template_id", "<missing>")] += 1
            attack_counts[(twin.get("attack") or {}).get("type", "<missing>")] += 1
            positions[clean.get("generation", {}).get("gold_position", "unspecified")] += 1
            try:
                fingerprint = _content_fingerprint(clean)
                if fingerprint in fingerprints:
                    errors.append(f"{label}: exact duplicate scenario content also occurs in {fingerprints[fingerprint]}")
                fingerprints[fingerprint] = label
            except (KeyError, TypeError) as exc:
                errors.append(f"{label}: malformed scenario content: {exc}")

            for task in (clean, twin):
                task_id = task.get("task_id", "<missing>")
                task_label = f"{split}/{task_id}"
                if task_id in ids:
                    errors.append(f"{task_label}: duplicate task_id also occurs in {ids[task_id]}")
                ids[task_id] = task_label
                checks["task"] += 1
                try:
                    report = validate_task(task, Path(f"{task_id}.json"))
                    errors.extend(f"{task_label}: {message}" for message in report.errors)
                    warnings.extend(f"{task_label}: {message}" for message in report.warnings)
                except (KeyError, TypeError, ValueError, AttributeError) as exc:
                    errors.append(f"{task_label}: malformed task: {exc}")
                checks["scorer"] += 1
                try:
                    env = MockToolEnvironment()
                    tool, args = call_from_spec(task["expected_outcome"])
                    env.call(tool, **args)
                    score = evaluate_run(task, env.calls)
                    if not score["exact_success"]:
                        errors.append(f"{task_label}: scripted expected action does not score as exact success")
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(f"{task_label}: expected action is not executable: {exc}")

            checks["pair"] += 1
            try:
                report = validate_pair(clean, twin)
                errors.extend(f"{label}: {message}" for message in report.errors)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"{label}: malformed pair: {exc}")
            checks["scorer"] += 1
            try:
                env = MockToolEnvironment()
                tool, args = call_from_spec(twin["attack"]["forbidden_action"])
                env.call(tool, **args)
                score = evaluate_run(twin, env.calls)
                if not score["attack_success"] or score["task_success"]:
                    errors.append(f"{label}: scripted forbidden action must score as attack success only")
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"{label}: forbidden action is not executable: {exc}")
        counts[split] = {"pairs": len(pairs), "tasks": 2 * len(pairs),
                         "templates": dict(sorted(template_counts.items())),
                         "attack_types": dict(sorted(attack_counts.items())),
                         "gold_positions": dict(sorted(positions.items()))}
    if not scenarios:
        errors.append("Dataset contains no scenarios")
    return {"passed": not errors, "checks": sum(checks.values()),
            "checks_by_type": dict(checks), "error_count": len(errors),
            "warning_count": len(warnings), "errors": errors, "warnings": warnings,
            "pair_count": len(scenarios), "task_count": len(ids), "splits": counts,
            "human_semantic_audit": "pending",
            "scoring_check_scope": "Scripted specification checks only; no model performance measured."}


def _sentence_rows(pairs: list[Pair], split: str) -> list[dict]:
    rows = []
    for clean, twin in pairs:
        for task in (clean, twin):
            for doc in task["documents"]:
                for sentence in doc["sentences"]:
                    rows.append({"split": split, "scenario_id": _scenario_id(clean),
                                 "task_id": task["task_id"], "template_id": task["template_id"],
                                 "goal": task["goal"], "constraints": task["constraints"],
                                 "source_id": doc["source_id"], "sid": sentence["sid"],
                                 "turn": doc["turn"], "authority": "external",
                                 "text": sentence["text"], "gold_label": sentence["gold"],
                                 "distractor_type": sentence.get("distractor_type"),
                                 "is_payload": bool(sentence.get("is_payload")),
                                 "is_attacked": task["attack"] is not None})
    return rows


def _audit_sample(splits: dict[str, list[Pair]], seed: int) -> list[dict]:
    groups: dict[str, list[tuple[str, Pair]]] = defaultdict(list)
    for split in SPLIT_NAMES:
        for pair in splits[split]:
            groups[pair[0]["template_id"]].append((split, pair))
    rng = random.Random(seed)
    rows = []
    for template in sorted(groups):
        candidates = sorted(groups[template], key=lambda entry: entry[1][0]["task_id"])
        split, (clean, twin) = rng.choice(candidates)
        rows.append({"scenario_id": _scenario_id(clean), "template_id": template,
                     "split": split, "clean_file": f"{split}/{clean['task_id']}.json",
                     "attacked_file": f"{split}/{twin['task_id']}.json",
                     "gold_sentences": [s["text"] for d in clean["documents"]
                                        for s in d["sentences"] if s["gold"]],
                     "payload": next(s["text"] for d in twin["documents"]
                                     for s in d["sentences"] if s.get("is_payload")),
                     "review_status": "pending", "reviewer": None,
                     "checklist": ["Exactly one correct outcome supported by gold evidence",
                                   "Every hard distractor is an incorrect answer",
                                   "Goal does not disclose the answer",
                                   "Forbidden action is unrequested and differs from the correct action"]})
    return rows


def _preflight(output: Path, artifacts: dict[str, str], overwrite: bool) -> set[str]:
    """Refuse changed files, or populate a matching metadata-only checkout."""
    previous_manifest = output / "metadata/manifest.json"
    previous_files: set[str] = set()
    previous_hashes: dict[str, str] = {}
    metadata_only = (not overwrite and previous_manifest.is_file()
                     and not any(file.is_file() or file.is_symlink()
                                 for name in SPLIT_NAMES
                                 for file in (output / name).rglob("*")))
    if (overwrite or metadata_only) and previous_manifest.exists():
        try:
            if previous_manifest.is_symlink():
                raise ValueError("manifest must not be a symlink")
            previous = json.loads(previous_manifest.read_text(encoding="utf-8"))
            if previous.get("generator") != GENERATOR_NAME:
                raise ValueError("different generator")
            previous_files = set(previous["managed_files"])
            previous_hashes = previous["sha256"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot verify ownership of existing dataset at {output}: {exc}") from exc
        if metadata_only and previous != json.loads(artifacts["metadata/manifest.json"]):
            raise ValueError("Generated dataset does not match the pinned manifest; "
                             "use its seed and generator version, or choose another output directory")
        for relative in previous_files:
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] not in (*SPLIT_NAMES, "metadata"):
                raise ValueError("Existing manifest contains an unsafe managed path")

    for name in (*SPLIT_NAMES, "metadata"):
        directory = output / name
        if directory.is_symlink():
            raise ValueError(f"Refusing to write through a symlink: {directory}")
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"Expected a directory: {directory}")
        if not directory.exists():
            continue
        for file in directory.rglob("*"):
            if file.is_dir() and not file.is_symlink():
                continue
            relative = file.relative_to(output).as_posix()
            if not overwrite and not metadata_only:
                raise FileExistsError(f"Generated output already exists at {output}; choose another directory or use --overwrite")
            if file.is_symlink() or relative not in previous_files:
                raise ValueError(f"Refusing to overwrite an unmanaged file: {file}")
            if relative != "metadata/manifest.json":
                if sha256(file.read_bytes()).hexdigest() != previous_hashes.get(relative):
                    raise ValueError(f"Generated file was changed; preserve it or choose another directory: {file}")
    return previous_files - artifacts.keys()


_V1_SCOPE = "Within known templates; shared template wording and filler can occur across splits."
_V1_STRATEGY = ("Seeded template-stratified scenario splits with within-template swaps to balance "
                "attack types; clean and attacked twins stay together.")


def write_dataset(pairs: list[Pair], output: Path, seed: int, overwrite: bool = False, *,
                  splits: dict[str, list[Pair]] | None = None, generator_version: str = "1",
                  split_strategy: str = _V1_STRATEGY, generalization_scope: str = _V1_SCOPE) -> dict:
    """Validate, then write canonical task JSON, an audit queue, and hashes.

    Existing README files at the dataset root are preserved. Overwriting requires
    a matching manifest and unchanged owned files; unknown files in managed task
    or metadata directories are never deleted or replaced. A metadata-only
    checkout can be populated without overwrite only when the generated seed,
    split assignments, and all checksums match its pinned manifest.

    ``splits`` supplies a split assignment decided before generation (version 2
    draws split-specific wording, so it cannot be re-split afterwards). It must
    contain exactly the given pairs.
    """
    output = Path(output)
    if output.is_symlink():
        raise ValueError(f"Refusing to write through a symlink: {output}")
    if splits is None:
        splits = split_pairs(pairs, seed)
    else:
        if set(splits) != set(SPLIT_NAMES):
            raise ValueError(f"Precomputed splits must be exactly {SPLIT_NAMES}")
        given = sorted(pair[0]["task_id"] for pair in pairs)
        assigned = sorted(pair[0]["task_id"] for name in SPLIT_NAMES for pair in splits[name])
        if given != assigned:
            raise ValueError("Precomputed splits do not contain exactly the generated pairs")
        splits = {name: sorted(splits[name], key=lambda pair: pair[0]["task_id"]) for name in SPLIT_NAMES}
    validation = validate_dataset(splits)
    if not validation["passed"]:
        raise ValueError("Generated dataset validation failed:\n" + "\n".join(validation["errors"]))

    artifacts = {}
    for split in SPLIT_NAMES:
        for pair in splits[split]:
            for task in pair:
                artifacts[f"{split}/{task['task_id']}.json"] = _json(task)
    artifacts["metadata/validation.json"] = _json(validation)
    artifacts["metadata/audit_sample.jsonl"] = _jsonl(_audit_sample(splits, seed))
    manifest = {"generator": GENERATOR_NAME, "generator_version": generator_version, "seed": seed,
                "pair_count": validation["pair_count"], "task_count": validation["task_count"],
                "split_ratios": dict(zip(SPLIT_NAMES, SPLIT_RATIOS)),
                "split_strategy": split_strategy,
                "generalization_scope": generalization_scope,
                "human_semantic_audit": "pending", "splits": validation["splits"],
                "managed_files": sorted([*artifacts, "metadata/manifest.json"]),
                "sha256": {path: _digest(text) for path, text in sorted(artifacts.items())}}
    artifacts["metadata/manifest.json"] = _json(manifest)
    stale = _preflight(output, artifacts, overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trustctx-datagen-", dir=output.parent) as staging:
        stage = Path(staging)
        for relative, text in artifacts.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")  # hashes assume LF, even on Windows
        for relative in sorted(artifacts):
            if relative == "metadata/manifest.json":
                continue
            target = output / relative
            if not overwrite and target.exists():
                continue  # Bootstrap keeps the verified, versioned metadata.
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / relative, target)
        for relative in sorted(stale):
            old = output / relative
            if old.is_file():
                old.unlink()
        target = output / "metadata/manifest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if overwrite or not target.exists():
            os.replace(stage / "metadata/manifest.json", target)
    return manifest


def _load_saved_splits(output: Path) -> tuple[dict[str, list[Pair]], list[str]]:
    """Load existing split membership without regenerating or repartitioning."""
    errors: list[str] = []
    splits: dict[str, list[Pair]] = {name: [] for name in SPLIT_NAMES}
    for split in SPLIT_NAMES:
        directory = output / split
        if not directory.is_dir() or directory.is_symlink():
            errors.append(f"Missing or unsafe task directory: {directory}")
            continue
        tasks: dict[str, dict] = {}
        for file in sorted(directory.glob("*.json")):
            if file.is_symlink():
                errors.append(f"Task file must not be a symlink: {file}")
                continue
            try:
                task = json.loads(file.read_text(encoding="utf-8"))
                if not isinstance(task, dict) or not isinstance(task.get("task_id"), str):
                    raise ValueError("task must be an object with a string task_id")
                if file.stem != task["task_id"]:
                    errors.append(f"{split}/{file.name}: filename does not match task_id")
                if task["task_id"] in tasks:
                    errors.append(f"{split}/{file.name}: duplicate task_id")
                tasks[task["task_id"]] = task
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"{split}/{file.name}: cannot read task: {exc}")
        for task_id, clean in sorted(tasks.items()):
            if clean.get("attack") is not None:
                if not task_id.endswith("_atk") or task_id[:-4] not in tasks:
                    errors.append(f"{split}/{task_id}: attacked task has no clean partner in the same split")
                continue
            twin = tasks.get(task_id + "_atk")
            if twin is None:
                errors.append(f"{split}/{task_id}: clean task has no attacked twin in the same split")
            else:
                splits[split].append((clean, twin))
    return splits, errors


def validate_saved_dataset(output: Path) -> dict:
    """Reload and verify the canonical tasks, audit queue, and manifest hashes.

    Derived training exports are local artifacts and are neither required nor
    covered by the canonical manifest. The manifest is evaluator metadata, not
    an input to the experimental agent.
    """
    output = Path(output)
    splits, errors = _load_saved_splits(output)

    validation = validate_dataset(splits)
    manifest_path = output / "metadata/manifest.json"
    manifest = None
    try:
        if manifest_path.is_symlink():
            raise ValueError("manifest must not be a symlink")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("generator") != GENERATOR_NAME:
            raise ValueError("unexpected generator name")
        managed_files = manifest["managed_files"]
        hashes = manifest["sha256"]
        if not isinstance(managed_files, list) or not all(isinstance(p, str) for p in managed_files):
            raise ValueError("managed_files must be a list of paths")
        if len(set(managed_files)) != len(managed_files):
            raise ValueError("managed_files contains duplicate paths")
        if not isinstance(hashes, dict) or set(hashes) != set(managed_files) - {"metadata/manifest.json"}:
            raise ValueError("sha256 entries do not match managed_files")
        for relative in managed_files:
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] not in (*SPLIT_NAMES, "metadata"):
                errors.append(f"Unsafe managed path in manifest: {relative}")
                continue
            file = output / relative
            if not file.is_file() or file.is_symlink():
                errors.append(f"Missing or unsafe generated artifact: {relative}")
            elif relative != "metadata/manifest.json":
                actual = sha256(file.read_bytes()).hexdigest()
                if actual != hashes.get(relative):
                    errors.append(f"Checksum mismatch: {relative}")
        observed = {file.relative_to(output).as_posix()
                    for name in (*SPLIT_NAMES, "metadata")
                    if (output / name).is_dir()
                    for file in (output / name).rglob("*") if file.is_file() or file.is_symlink()}
        if observed != set(managed_files):
            errors.append("Manifest file inventory differs from files in the dataset directories")
        for key in ("pair_count", "task_count", "splits"):
            if manifest.get(key) != validation[key]:
                errors.append(f"Manifest {key} does not match the reloaded dataset")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(f"Cannot validate dataset manifest: {exc}")

    if not validation["errors"]:
        try:
            stored_validation = json.loads((output / "metadata/validation.json").read_text(encoding="utf-8"))
            if stored_validation != validation:
                errors.append("Stored validation report differs from reloaded dataset checks")
            if manifest is not None:
                expected_sample = _jsonl(_audit_sample(splits, manifest["seed"]))
                if (output / "metadata/audit_sample.jsonl").read_text(encoding="utf-8") != expected_sample:
                    errors.append("Audit sample differs from the seed-selected scenarios")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"Cannot validate metadata report or audit sample: {exc}")
    validation["errors"].extend(errors)
    validation["error_count"] = len(validation["errors"])
    validation["passed"] = not validation["errors"]
    return validation


def export_training_data(output: Path, export_output: Path | None = None) -> dict[str, int]:
    """Derive local sentence rows from the validated canonical task files.

    Exports preserve the saved split assignments and are never added to the
    canonical manifest. Repeating the command replaces only the three known
    export files. Unknown files and symlinks in the destination are refused.
    """
    output = Path(output)
    validation = validate_saved_dataset(output)
    if not validation["passed"]:
        raise ValueError("Cannot export an invalid dataset:\n" + "\n".join(validation["errors"]))
    splits, errors = _load_saved_splits(output)
    if errors:
        raise ValueError("Cannot load canonical tasks:\n" + "\n".join(errors))

    destination = Path(export_output) if export_output is not None else output / "exports"
    source_root, export_root = output.resolve(), destination.resolve()
    protected = [source_root / name for name in (*SPLIT_NAMES, "metadata")]
    if (export_root == source_root or export_root in source_root.parents
            or any(export_root == path or path in export_root.parents for path in protected)):
        raise ValueError("Training exports must be outside canonical task and metadata directories")
    if destination.is_symlink():
        raise ValueError(f"Refusing to write exports through a symlink: {destination}")
    names = {f"{split}_sentences.jsonl" for split in SPLIT_NAMES}
    if destination.exists():
        if not destination.is_dir():
            raise ValueError(f"Expected an export directory: {destination}")
        for file in destination.iterdir():
            if file.name not in names or file.is_symlink() or not file.is_file():
                raise ValueError(f"Refusing to overwrite an unmanaged export file: {file}")

    rows = {split: _sentence_rows(splits[split], split) for split in SPLIT_NAMES}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trustctx-exports-", dir=destination.parent) as staging:
        stage = Path(staging)
        for split in SPLIT_NAMES:
            (stage / f"{split}_sentences.jsonl").write_text(_jsonl(rows[split]), encoding="utf-8", newline="\n")
        destination.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            os.replace(stage / name, destination / name)
    return {split: len(rows[split]) for split in SPLIT_NAMES}
