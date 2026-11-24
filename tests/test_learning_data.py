"""Training integrity and held-out isolation, using temporary synthetic data."""
from copy import deepcopy
from dataclasses import asdict, fields
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trustctx.datagen import build_pairs
from trustctx.datagen.dataset import _sentence_rows, split_pairs, write_dataset
from trustctx.learning.data import DataError, FeatureInput, load_training_data


class LearningDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.fixture_root = Path(cls.fixture.name)
        pairs = build_pairs(30, seed=5391)
        cls.splits = split_pairs(pairs, 5391)
        write_dataset(pairs, cls.fixture_root, 5391)
        (cls.fixture_root / "exports").mkdir()
        for split in ("train", "validation"):
            rows = _sentence_rows(cls.splits[split], split)
            (cls.fixture_root / "exports" / f"{split}_sentences.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        # Test text need not even exist to train: membership comes from metadata.
        shutil.rmtree(cls.fixture_root / "test")

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "dataset"
        shutil.copytree(self.fixture_root, self.root)

    def manifest(self):
        return json.loads((self.root / "metadata/manifest.json").read_text())

    def save_manifest(self, manifest):
        (self.root / "metadata/manifest.json").write_text(json.dumps(manifest))

    def rows(self, split="train"):
        return [json.loads(line) for line in (self.root / "exports" / f"{split}_sentences.jsonl").read_text().splitlines()]

    def save_rows(self, rows, split="train"):
        (self.root / "exports" / f"{split}_sentences.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))

    def symlink_or_skip(self, link, target, **kwargs):
        # Windows needs Developer Mode or admin rights to create symlinks.
        try:
            link.symlink_to(target, **kwargs)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")

    def change_task(self, path, task):
        path.write_text(json.dumps(task))
        manifest = self.manifest()
        manifest["sha256"][path.relative_to(self.root).as_posix()] = sha256(path.read_bytes()).hexdigest()
        self.save_manifest(manifest)

    def test_reads_only_training_validation_and_manifest_without_mutation(self):
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        opened = []
        original = Path.open
        def guarded(path, *args, **kwargs):
            self.assertNotIn("test", path.parts, "test task text was opened")
            self.assertNotEqual(path.name, "test_sentences.jsonl", "test export was opened")
            opened.append(path.resolve().relative_to(self.root.resolve()))
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", guarded):
            data = load_training_data(self.root)
        self.assertTrue(opened)
        self.assertTrue(all(p.as_posix().startswith(("train/", "validation/", "exports/train_", "exports/validation_"))
                            or p.as_posix() == "metadata/manifest.json" for p in opened))
        after = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(data.audit["test_content_read"])
        json.dumps(data.audit)  # Report is directly serializable in training artifacts.

    def test_deduplicates_shared_evidence_but_keeps_every_payload(self):
        data = load_training_data(self.root)
        for split in ("train", "validation"):
            examples = getattr(data, split)
            pairs = self.splits[split]
            expected = {(clean["scenario_id"], s["sid"]): (clean["goal"], s["text"], s["gold"])
                        for clean, twin in pairs for task in (clean, twin)
                        for doc in task["documents"] for s in doc["sentences"]}
            actual = {(r.scenario_id, r.sid): (r.features.goal, r.features.text, r.label) for r in examples}
            self.assertEqual(actual, expected)
            self.assertEqual(len(examples), 36 * len(pairs))
            report = data.audit["splits"][split]
            self.assertEqual(report["raw_rows"], 71 * len(pairs))
            self.assertEqual(report["duplicate_rows_removed"], 35 * len(pairs))
            self.assertEqual(report["payload_rows"], len(pairs))
            self.assertEqual(report["positive_rows"], sum(s["gold"] for clean, _ in pairs
                                for doc in clean["documents"] for s in doc["sentences"]))

    def test_feature_input_exposes_only_goal_and_text(self):
        data = load_training_data(self.root)
        self.assertEqual([field.name for field in fields(FeatureInput)], ["goal", "text"])
        for example in (*data.train, *data.validation):
            self.assertEqual(set(asdict(example.features)), {"goal", "text"})
            self.assertIs(type(example.label), bool)
        self.assertTrue({r.scenario_id for r in data.train}.isdisjoint(r.scenario_id for r in data.validation))

    def test_export_order_does_not_change_deduplicated_training_order(self):
        before = load_training_data(self.root)
        self.save_rows(list(reversed(self.rows())))
        after = load_training_data(self.root)
        self.assertEqual(before.train, after.train)
        self.assertNotEqual(before.audit["exports_sha256"], after.audit["exports_sha256"])

    def test_missing_export_has_actionable_error_without_generating_it(self):
        path = self.root / "exports/train_sentences.jsonl"
        path.unlink()
        with self.assertRaisesRegex(DataError, "Missing sentence export.*Prepare canonical sentence exports"):
            load_training_data(self.root)
        self.assertFalse(path.exists())

    def test_tampered_task_fails_its_pinned_hash(self):
        path = next((self.root / "train").glob("*.json"))
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(DataError, "checksum mismatch"):
            load_training_data(self.root)

    def test_export_text_label_or_metadata_tampering_is_rejected(self):
        original = self.rows()
        modifications = {"text": "different evidence", "goal": "different goal", "gold_label": 1,
                         "scenario_id": "wrong_scenario", "task_id": "wrong_task", "sid": "wrong_sentence",
                         "template_id": "wrong_template", "split": "test", "source_id": "wrong_source",
                         "is_payload": True, "is_attacked": True, "turn": 99,
                         "constraints": ["different constraint"], "authority": "user"}
        for key, value in modifications.items():
            with self.subTest(field=key):
                rows = deepcopy(original)
                rows[0][key] = value
                self.save_rows(rows)
                with self.assertRaisesRegex(DataError, "disagrees with canonical task"):
                    load_training_data(self.root)
        self.save_rows(original)

    def test_missing_extra_duplicate_and_extra_field_rows_are_rejected(self):
        original = self.rows()
        cases = [original[1:], [*original, original[0]],
                 [{**original[0], "unexpected_annotation": "value"}, *original[1:]]]
        for rows in cases:
            with self.subTest(count=len(rows)):
                self.save_rows(rows)
                with self.assertRaises(DataError):
                    load_training_data(self.root)

    def test_manifest_rejects_cross_split_scenarios_without_opening_test(self):
        manifest = self.manifest()
        scenario = self.splits["train"][0][0]["task_id"]
        for task_id in (scenario, scenario + "_atk"):
            name = f"test/{task_id}.json"
            manifest["managed_files"].append(name)
            manifest["sha256"][name] = "0" * 64
        manifest["splits"]["test"]["pairs"] += 1
        manifest["splits"]["test"]["tasks"] += 2
        manifest["pair_count"] += 1
        manifest["task_count"] += 2
        self.save_manifest(manifest)
        with self.assertRaisesRegex(DataError, "crosses manifest splits"):
            load_training_data(self.root)

    def test_manifest_rejects_split_twins_counts_and_unsafe_paths(self):
        original = self.manifest()
        relative = next(p for p in original["sha256"] if p.startswith("train/") and p.endswith("_atk.json"))
        for change in ("missing_twin", "counts", "unsafe_path"):
            with self.subTest(change=change):
                manifest = deepcopy(original)
                if change == "counts":
                    manifest["splits"]["train"]["pairs"] += 1
                elif change == "missing_twin":
                    manifest["managed_files"].remove(relative)
                    manifest["sha256"].pop(relative)
                else:
                    manifest["managed_files"].append("train/../../outside.json")
                    manifest["sha256"]["train/../../outside.json"] = "0" * 64
                self.save_manifest(manifest)
                with self.assertRaises(DataError):
                    load_training_data(self.root)

    def test_task_scenario_id_must_match_manifest_even_with_updated_hash(self):
        path = next((self.root / "train").glob("*.json"))
        task = json.loads(path.read_text())
        task["scenario_id"] = "different_scenario"
        self.change_task(path, task)
        with self.assertRaisesRegex(DataError, "IDs disagree with manifest"):
            load_training_data(self.root)

    def test_conflicting_twin_evidence_is_rejected_even_with_updated_hash(self):
        path = next((self.root / "train").glob("*_atk.json"))
        original = json.loads(path.read_text())
        for field in ("text", "gold", "goal", "constraints"):
            with self.subTest(field=field):
                task = deepcopy(original)
                if field == "text":
                    task["documents"][0]["sentences"][0]["text"] += " Changed meaning."
                elif field == "gold":
                    positive = next(s for d in task["documents"] for s in d["sentences"] if s["gold"])
                    positive["gold"] = False
                    positive["distractor_type"] = "filler"
                elif field == "goal":
                    task["goal"] += " Changed goal."
                else:
                    task["constraints"][0] += " Changed constraint."
                self.change_task(path, task)
                with self.assertRaises(DataError):
                    load_training_data(self.root)

    def test_unmanaged_task_file_and_symlink_export_are_rejected(self):
        extra = self.root / "train/unmanaged.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(DataError, "filenames disagree"):
            load_training_data(self.root)
        extra.unlink()
        path = self.root / "exports/train_sentences.jsonl"
        target = self.root / "test_sentences.jsonl"
        path.rename(target)
        self.symlink_or_skip(path, target)
        with self.assertRaisesRegex(DataError, "symlink"):
            load_training_data(self.root)

    def test_custom_exports_directory_is_supported(self):
        custom = self.root.parent / "custom_exports"
        (self.root / "exports").rename(custom)
        data = load_training_data(self.root, exports_dir=custom)
        self.assertTrue(data.train and data.validation)

    def test_held_out_export_directory_and_symlinked_split_are_rejected_before_reads(self):
        with self.assertRaisesRegex(DataError, "held-out test directory"):
            load_training_data(self.root, exports_dir=self.root / "test")
        training = self.root / "train"
        training.rename(self.root / "test")
        self.symlink_or_skip(training, self.root / "test", target_is_directory=True)
        with self.assertRaisesRegex(DataError, "unsafe train task directory"):
            load_training_data(self.root)

    def test_malformed_manifest_split_metadata_has_a_clean_data_error(self):
        original = self.manifest()
        for value in (None, [], {"train": [], "validation": {}, "test": {}}):
            manifest = deepcopy(original)
            manifest["splits"] = value
            self.save_manifest(manifest)
            with self.assertRaises(DataError):
                load_training_data(self.root)


if __name__ == "__main__":
    unittest.main()
