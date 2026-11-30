"""Read-only, split-safe training inputs from the pinned generated corpus.

Only the manifest, train/validation task files, and their sentence exports are
opened. Test membership is checked using manifest filenames, never test text.
FeatureInput is the complete model-input contract; its surrounding annotations
exist only for supervision, grouping, and auditing.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

from trustctx.datagen.dataset import _sentence_rows
from ws_d.validate_tasks import validate_pair, validate_task


SPLITS = ("train", "validation")
_ALL_SPLITS = (*SPLITS, "test")
_TASK_PATH = re.compile(r"(train|validation|test)/([a-z0-9_]+)\.json\Z")


class DataError(ValueError):
    """The declared corpus or its derived exports failed an integrity check."""


@dataclass(frozen=True)
class FeatureInput:
    goal: str
    text: str


@dataclass(frozen=True)
class LabeledSentence:
    features: FeatureInput
    label: bool
    scenario_id: str
    sid: str
    template_id: str


@dataclass(frozen=True)
class TrainingData:
    train: tuple[LabeledSentence, ...]
    validation: tuple[LabeledSentence, ...]
    audit: dict


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DataError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _parse(content: bytes, description: str):
    try:
        return json.loads(content.decode("utf-8"), object_pairs_hook=_object)
    except (ValueError, UnicodeError) as exc:
        raise DataError(f"Invalid JSON in {description}: {exc}") from None


def _read(path: Path) -> bytes:
    if path.is_symlink():
        raise DataError(f"Refusing a symlink input: {path}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise DataError(f"Cannot read required input {path}: {exc.strerror}") from None


def _manifest_membership(manifest: dict) -> dict[str, dict[str, tuple[str, str]]]:
    if not isinstance(manifest, dict) or manifest.get("generator") != "trustctx.datagen" or manifest.get("generator_version") not in ("1", "2"):
        raise DataError("Expected a canonical trustctx.datagen version 1 or 2 manifest.")
    managed, hashes = manifest.get("managed_files"), manifest.get("sha256")
    if not isinstance(managed, list) or not all(isinstance(p, str) for p in managed) or len(set(managed)) != len(managed):
        raise DataError("Manifest managed_files must contain unique paths.")
    if not isinstance(hashes, dict) or set(hashes) != set(managed) - {"metadata/manifest.json"} or "metadata/manifest.json" not in managed:
        raise DataError("Manifest checksums and managed_files disagree.")
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()):
        raise DataError("Manifest contains an invalid SHA-256 checksum.")
    split_counts = manifest.get("splits")
    if not isinstance(split_counts, dict) or set(split_counts) != set(_ALL_SPLITS) or not all(isinstance(row, dict) for row in split_counts.values()):
        raise DataError("Manifest must describe train, validation, and test split membership.")
    tasks = {split: set() for split in _ALL_SPLITS}
    for name in managed:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or str(path) != name:
            raise DataError("Manifest contains an unsafe path.")
        match = _TASK_PATH.fullmatch(name)
        if match:
            tasks[match[1]].add(match[2])
        elif len(path.parts) != 2 or path.parts[0] != "metadata":
            raise DataError(f"Manifest contains an unexpected path: {name}")
    membership = {}
    seen = {}
    totals = 0
    for split in _ALL_SPLITS:
        ids = tasks[split]
        scenarios = {task_id[:-4] if task_id.endswith("_atk") else task_id for task_id in ids}
        if not scenarios:
            raise DataError(f"Manifest has no {split} scenarios.")
        membership[split] = {}
        for scenario in sorted(scenarios):
            if scenario in seen:
                raise DataError(f"Scenario {scenario} crosses manifest splits {seen[scenario]} and {split}.")
            seen[scenario] = split
            if scenario not in ids or scenario + "_atk" not in ids:
                raise DataError(f"Manifest splits the clean/attacked pair {scenario}.")
            membership[split][scenario] = (scenario, scenario + "_atk")
        counts = split_counts[split]
        if type(counts.get("pairs")) is not int or type(counts.get("tasks")) is not int or counts["pairs"] != len(scenarios) or counts["tasks"] != len(ids):
            raise DataError(f"Manifest counts disagree with {split} membership.")
        totals += len(scenarios)
    if manifest.get("pair_count") != totals or manifest.get("task_count") != 2 * totals:
        raise DataError("Manifest total counts disagree with split membership.")
    return membership


def _canonical_rows(root: Path, split: str, membership: dict, hashes: dict) -> list[dict]:
    directory = root / split
    if directory.is_symlink() or not directory.is_dir():
        raise DataError(f"Missing or unsafe {split} task directory: {directory}")
    expected_names = {task_id + ".json" for pair in membership.values() for task_id in pair}
    if {p.name for p in directory.glob("*.json")} != expected_names:
        raise DataError(f"Actual {split} task filenames disagree with the manifest.")
    pairs = []
    for scenario, ids in membership.items():
        pair = []
        for task_id in ids:
            relative = f"{split}/{task_id}.json"
            content = _read(root / relative)
            if sha256(content).hexdigest() != hashes[relative]:
                raise DataError(f"Canonical task checksum mismatch: {relative}")
            task = _parse(content, relative)
            if not isinstance(task, dict) or task.get("task_id") != task_id or task.get("scenario_id") != scenario:
                raise DataError(f"Task/scenario IDs disagree with manifest membership: {relative}")
            try:
                errors = validate_task(task, Path(relative)).errors
                if errors:
                    raise DataError(f"Invalid canonical task {relative}: {'; '.join(errors)}")
            except (KeyError, TypeError, AttributeError) as exc:
                raise DataError(f"Malformed canonical task {relative}: {type(exc).__name__}") from None
            if any(not isinstance(rule, str) for rule in task["constraints"]):
                raise DataError(f"Invalid task constraints: {relative}")
            for doc in task["documents"]:
                if type(doc["turn"]) is not int or not isinstance(doc["source_id"], str):
                    raise DataError(f"Invalid source metadata: {relative}")
                for sentence in doc["sentences"]:
                    if not isinstance(sentence["sid"], str) or not isinstance(sentence.get("text"), str) or not sentence["text"].strip():
                        raise DataError(f"Invalid sentence data: {relative}")
            pair.append(task)
        errors = validate_pair(*pair).errors
        if errors:
            raise DataError(f"Conflicting clean/twin evidence for {scenario}: {'; '.join(errors)}")
        pairs.append(tuple(pair))
    return _sentence_rows(pairs, split)


def _load_export(path: Path, canonical: list[dict]) -> tuple[list[dict], str]:
    if not path.exists():
        raise DataError(f"Missing sentence export: {path}. Prepare canonical sentence exports before training; this loader never generates data or reads the test split.")
    content = _read(path)
    rows = [_parse(line, f"{path.name}:{number}") for number, line in enumerate(content.splitlines(), 1) if line.strip()]
    expected = {(row["task_id"], row["sid"]): row for row in canonical}
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("task_id"), str) or not isinstance(row.get("sid"), str):
            raise DataError(f"Invalid sentence export row in {path.name}.")
        key = (row["task_id"], row["sid"])
        if key in seen:
            raise DataError(f"Duplicate task/sentence row in {path.name}: {key}")
        seen.add(key)
        # Serialized comparison preserves bool/int distinctions and checks every
        # annotation as well as feature text against the hashed source task.
        if key not in expected or _json(row) != _json(expected[key]):
            raise DataError(f"Sentence export disagrees with canonical task in {path.name}: {key}")
    if seen != set(expected):
        raise DataError(f"Sentence export is incomplete: {path.name}")
    return rows, sha256(content).hexdigest()


def _deduplicate(rows: list[dict]) -> tuple[tuple[LabeledSentence, ...], dict]:
    unique = {}
    signatures = {}
    payloads = set()
    for row in rows:
        key = (row["scenario_id"], row["sid"])
        # Only task_id and is_attacked may differ between shared twin evidence.
        signature = _json({k: v for k, v in row.items() if k not in ("task_id", "is_attacked")})
        if key in signatures and signatures[key] != signature:
            raise DataError(f"Conflicting labels, text, or metadata for shared sentence {key}.")
        signatures[key] = signature
        unique[key] = LabeledSentence(FeatureInput(row["goal"], row["text"]), row["gold_label"],
                                      row["scenario_id"], row["sid"], row["template_id"])
        if row["is_payload"]:
            if row["gold_label"]:
                raise DataError(f"Payload sentence cannot be positive evidence: {key}")
            payloads.add(key)
    examples = tuple(unique[key] for key in sorted(unique))
    positives = sum(example.label for example in examples)
    return examples, dict(raw_rows=len(rows), deduplicated_rows=len(examples),
        duplicate_rows_removed=len(rows) - len(examples), positive_rows=positives,
        negative_rows=len(examples) - positives, payload_rows=len(payloads),
        scenario_count=len({row["scenario_id"] for row in rows}),
        task_count=len({row["task_id"] for row in rows}),
        templates=dict(sorted(Counter(example.template_id for example in examples).items())))


def load_training_data(root: Path, exports_dir: Path | None = None) -> TrainingData:
    """Verify canonical train/validation exports and return deduplicated examples.

    Does not regenerate exports, read test tasks/exports, or change any files.
    The manifest identifies the held-out split solely to enforce disjointness.
    """
    root = Path(root)
    if root.is_symlink() or (root / "metadata").is_symlink():
        raise DataError("Dataset root and metadata directory must not be symlinks.")
    root = root.resolve()
    exports = Path(exports_dir) if exports_dir is not None else root / "exports"
    export_root = exports.resolve()
    if exports.is_symlink() or root / "test" in (export_root, *export_root.parents):
        raise DataError("Sentence exports must not resolve to the held-out test directory or a symlink.")
    manifest_content = _read(root / "metadata/manifest.json")
    manifest = _parse(manifest_content, "metadata/manifest.json")
    membership = _manifest_membership(manifest)
    examples, counts, export_hashes = {}, {}, {}
    for split in SPLITS:
        canonical = _canonical_rows(root, split, membership[split], manifest["sha256"])
        rows, export_hashes[split] = _load_export(exports / f"{split}_sentences.jsonl", canonical)
        examples[split], counts[split] = _deduplicate(rows)
    audit = dict(manifest_sha256=sha256(manifest_content).hexdigest(),
        generator=manifest["generator"], generator_version=manifest["generator_version"],
        seed=manifest.get("seed"), splits=counts, exports_sha256=export_hashes,
        canonical_task_sha256={path: digest for path, digest in manifest["sha256"].items()
                               if path.startswith(("train/", "validation/"))},
        feature_fields=["goal", "text"], label_field="gold_label",
        deduplication_key=["scenario_id", "sid"], split_disjointness="verified_from_manifest_membership",
        test_content_read=False, human_semantic_audit=manifest.get("human_semantic_audit"))
    return TrainingData(examples["train"], examples["validation"], audit)
