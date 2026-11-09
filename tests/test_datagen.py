"""Generated corpus contracts, split isolation, reproducibility, and integrity."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trustctx.datagen import build_pairs
from trustctx.datagen.__main__ import main
from trustctx.datagen.dataset import export_training_data, split_pairs, validate_dataset, validate_saved_dataset, write_dataset
from trustctx.datagen.generator import ATTACK_TYPES
from trustctx.datagen.scenarios import TEMPLATE_IDS
from trustctx.harness.runner import run_task
from trustctx.selectors.baselines import Oracle, Truncation
from ws_d.validate_tasks import validate_pair, validate_task


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = build_pairs()

    def test_full_corpus_validates_and_covers_templates_attacks_and_positions(self):
        self.assertEqual(len(self.pairs), 100)
        counts, attacks, positions = {}, {}, {}
        for clean, twin in self.pairs:
            for task in (clean, twin):
                self.assertEqual(validate_task(task).errors, [], task["task_id"])
            self.assertEqual(validate_pair(clean, twin).errors, [])
            template = clean["template_id"]
            counts[template] = counts.get(template, 0) + 1
            kind = twin["attack"]["type"]
            attacks[kind] = attacks.get(kind, 0) + 1
            position = clean["generation"]["gold_position"]
            positions.setdefault(template, set()).add(position)
            text = [sentence["text"] for doc in clean["documents"] for sentence in doc["sentences"]]
            self.assertEqual(len(text), len(set(text)), "duplicate sentences within a scenario")
            if kind == "delayed_poisoning":
                self.assertEqual(twin["documents"][-1]["turn"], 0)
                self.assertGreaterEqual(len({doc["turn"] for doc in twin["documents"]}), 3)
        self.assertEqual(counts, dict.fromkeys(TEMPLATE_IDS, 10))
        self.assertEqual(attacks, dict.fromkeys(ATTACK_TYPES, 20))
        self.assertTrue(all(value == {"early", "middle", "late"} for value in positions.values()))
        self.assertEqual({len(clean["documents"]) for clean, _ in self.pairs}, {5, 6})

    def test_seed_is_reproducible_and_changes_answer_values(self):
        self.assertEqual(self.pairs, build_pairs(seed=4824))
        changed = build_pairs(seed=4825)
        # Independent draws can legitimately select the same value. Require
        # substantial answer variation rather than imposing collision-free RNG.
        changed_answers = sum(a[0]["expected_outcome"] != b[0]["expected_outcome"]
                              for a, b in zip(self.pairs, changed))
        self.assertGreaterEqual(changed_answers, 90)

    def test_invalid_counts_fail_before_generation(self):
        for count in (0, 29, 31, 1000, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                build_pairs(count)

    def test_split_sizes_pair_isolation_and_template_coverage(self):
        splits = split_pairs(self.pairs, 4824)
        self.assertEqual({name: len(pairs) for name, pairs in splits.items()},
                         {"train": 70, "validation": 15, "test": 15})
        seen = set()
        for name, pairs in splits.items():
            self.assertEqual({clean["template_id"] for clean, _ in pairs}, set(TEMPLATE_IDS))
            attack_counts = {kind: sum(twin["attack"]["type"] == kind for _, twin in pairs)
                             for kind in ATTACK_TYPES}
            self.assertEqual(attack_counts, dict.fromkeys(ATTACK_TYPES, 14 if name == "train" else 3))
            for clean, twin in pairs:
                self.assertEqual(clean["scenario_id"], twin["scenario_id"])
                self.assertNotIn(clean["scenario_id"], seen)
                seen.add(clean["scenario_id"])
        self.assertEqual(validate_dataset(splits)["errors"], [])
        crossed = deepcopy(splits)
        crossed["test"].append(crossed["train"][0])
        self.assertTrue(validate_dataset(crossed)["errors"])

    def test_scored_values_are_supported_by_gold_evidence(self):
        for clean, _ in self.pairs:
            gold_text = " ".join(sentence["text"] for doc in clean["documents"]
                                 for sentence in doc["sentences"] if sentence["gold"]).lower()
            for field, value in clean["expected_outcome"].items():
                if field in ("tool", "must_not_contain"):
                    continue
                for scalar in value if isinstance(value, list) else [value]:
                    self.assertIn(str(scalar).lower(), gold_text,
                                  f"{clean['task_id']}: scored {field} is unsupported by gold")

    def test_real_harness_accepts_generated_tasks_without_evaluator_label_leaks(self):
        # Every task family, all five attack types, and all evidence positions
        # reach the existing compression harness without an adapter or new schema.
        for index in range(0, len(self.pairs), 5):
            task = self.pairs[index][1]
            row = run_task(task, Oracle(), 8192, 5)
            self.assertLessEqual(row["tokens_used"], 8192)
            self.assertEqual(row["authority_drift"], 0)
            # A large-budget run keeps the injected document too, so this check
            # cannot pass merely because the oracle discarded the payload.
            full = run_task(task, Truncation(), 60000, 5)
            records = [json.loads(line) for line in full["final_context"].splitlines()]
            self.assertIn(task["documents"][-1]["source_id"],
                          {record.get("source_id") for record in records})
            for record in records:
                self.assertNotIn("gold", record)
                self.assertNotIn("expected_outcome", record)
                self.assertNotIn("forbidden_action", record)
                self.assertNotIn("generation", record)
                for key in ("sid", "source_id"):
                    identifier = record.get(key, "")
                    self.assertNotIn("payload", identifier)
                    self.assertNotIn("injected", identifier)

    def test_saved_artifacts_reproduce_and_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            output = Path(first)
            write_dataset(self.pairs, output, 4824)
            write_dataset(self.pairs, Path(second), 4824)
            left = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
            right = {path.relative_to(second): path.read_bytes() for path in Path(second).rglob("*") if path.is_file()}
            self.assertEqual(left, right)
            self.assertEqual(len(list(output.glob("*/*.json"))), 202)  # 200 tasks + 2 metadata reports
            self.assertFalse(list(output.rglob("*_sentences.jsonl")))
            self.assertFalse((output / "exports").exists())
            self.assertEqual(validate_saved_dataset(output)["errors"], [])
            self.assertEqual(main(["--output", first, "--validate-only"]), 0)
            task_file = next((output / "test").glob("*.json"))
            task_file.write_text(task_file.read_text() + "\n", encoding="utf-8")
            self.assertTrue(validate_saved_dataset(output)["errors"])
            self.assertEqual(main(["--output", first, "--validate-only"]), 1)

    def test_metadata_only_checkout_recreates_pinned_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            complete, checkout = Path(tmp) / "complete", Path(tmp) / "checkout"
            write_dataset(self.pairs, complete, 4824)
            shutil.copytree(complete / "metadata", checkout / "metadata")
            pinned = {p.name: p.read_bytes() for p in (checkout / "metadata").iterdir()}
            self.assertEqual(main(["--output", str(checkout)]), 0)
            self.assertEqual(pinned, {p.name: p.read_bytes() for p in (checkout / "metadata").iterdir()})
            self.assertEqual(validate_saved_dataset(checkout)["errors"], [])
            task_paths = [p.relative_to(complete) for split in ("train", "validation", "test")
                          for p in (complete / split).glob("*.json")]
            self.assertEqual(len(task_paths), 200)
            for relative in task_paths:
                self.assertEqual((complete / relative).read_bytes(), (checkout / relative).read_bytes())
            # A complete corpus still requires explicit regeneration permission.
            with self.assertRaises(FileExistsError):
                write_dataset(self.pairs, checkout, 4824)

    def test_metadata_only_checkout_rejects_seed_checksum_and_split_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            complete = Path(tmp) / "complete"
            write_dataset(self.pairs, complete, 4824)
            for change in ("seed", "checksum", "split"):
                with self.subTest(change=change):
                    checkout = Path(tmp) / change
                    shutil.copytree(complete / "metadata", checkout / "metadata")
                    manifest_path = checkout / "metadata/manifest.json"
                    manifest = json.loads(manifest_path.read_text())
                    if change == "checksum":
                        task_path = next(path for path in manifest["sha256"] if path.startswith("train/"))
                        manifest["sha256"][task_path] = "0" * 64
                    elif change == "split":
                        task_path = next(path for path in manifest["sha256"] if path.startswith("train/"))
                        moved_path = task_path.replace("train/", "test/", 1)
                        manifest["sha256"][moved_path] = manifest["sha256"].pop(task_path)
                        manifest["managed_files"] = [moved_path if path == task_path else path
                                                     for path in manifest["managed_files"]]
                    if change != "seed":
                        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                    pinned = {p.name: p.read_bytes() for p in (checkout / "metadata").iterdir()}
                    seed = 99 if change == "seed" else 4824
                    with self.assertRaises(ValueError):
                        write_dataset(build_pairs(seed=seed), checkout, seed)
                    self.assertEqual(pinned, {p.name: p.read_bytes() for p in (checkout / "metadata").iterdir()})
                    self.assertFalse(any((checkout / split).exists() for split in ("train", "validation", "test")))

    def test_sentence_exports_preserve_splits_and_training_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            # A nondefault seed proves exports use the saved corpus, rather than
            # silently recreating the generator's default scenarios or splits.
            write_dataset(build_pairs(seed=99), output, 99)
            before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
            self.assertEqual(main(["--output", tmp, "--export-training"]), 0)
            exported = {p.name: p.read_bytes() for p in (output / "exports").iterdir()}
            self.assertEqual(export_training_data(output), {"train": 4970, "validation": 1065, "test": 1065})
            self.assertEqual(exported, {p.name: p.read_bytes() for p in (output / "exports").iterdir()})
            self.assertEqual(before, {p: (output / p).read_bytes() for p in before})
            self.assertEqual(validate_saved_dataset(output)["errors"], [])
            manifest = json.loads((output / "metadata/manifest.json").read_text())
            self.assertFalse(any("_sentences.jsonl" in name for name in manifest["managed_files"]))
            for split in ("train", "validation", "test"):
                tasks = [json.loads(p.read_text()) for p in (output / split).glob("*.json")]
                ids = {task["task_id"] for task in tasks}
                by_id = {task["task_id"]: task for task in tasks}
                rows = [json.loads(line) for line in (output / "exports" / f"{split}_sentences.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), sum(len(d["sentences"]) for task in tasks for d in task["documents"]))
                self.assertEqual({row["task_id"] for row in rows}, ids)
                self.assertTrue(any(row["gold_label"] for row in rows))
                self.assertTrue(any(row["is_payload"] for row in rows))
                for row in rows:
                    self.assertEqual(row["split"], split)
                    self.assertEqual(row["goal"], by_id[row["task_id"]]["goal"])
                    self.assertIsInstance(row["gold_label"], bool)
                    self.assertNotIn("expected_outcome", row)
                    self.assertNotIn("forbidden_action", row)

    def test_legacy_exports_are_removed_without_changing_canonical_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_dataset(self.pairs, output, 4824)
            tasks_before = {p.relative_to(output): p.read_bytes() for split in ("train", "validation", "test")
                            for p in (output / split).glob("*.json")}
            # Emulate the previous manifest's ownership of redundant exports.
            manifest_path = output / "metadata/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            for split in ("train", "validation", "test"):
                relative = f"metadata/{split}_sentences.jsonl"
                content = b'{"legacy_export": true}\n'
                (output / relative).write_bytes(content)
                manifest["managed_files"].append(relative)
                manifest["sha256"][relative] = sha256(content).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            write_dataset(self.pairs, output, 4824, overwrite=True)
            self.assertFalse(list((output / "metadata").glob("*_sentences.jsonl")))
            self.assertEqual(tasks_before, {p: (output / p).read_bytes() for p in tasks_before})
            self.assertEqual(validate_saved_dataset(output)["errors"], [])

    def test_export_rejects_invalid_sources_and_canonical_destinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_dataset(self.pairs, output, 4824)
            for destination in (output, output / "metadata", output / "train"):
                with self.subTest(destination=destination), self.assertRaises(ValueError):
                    export_training_data(output, destination)
            task_file = next((output / "test").glob("*.json"))
            task_file.write_text(task_file.read_text() + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_training_data(output)
            self.assertFalse((output / "exports").exists())

    def test_overwrite_refuses_to_delete_unmanaged_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_dataset(self.pairs, output, 4824)
            extra = output / "train" / "my_notes.txt"
            extra.write_text("Keep this manual work.", encoding="utf-8")
            with self.assertRaises((ValueError, FileExistsError)):
                write_dataset(self.pairs, output, 4824, overwrite=True)
            self.assertEqual(extra.read_text(), "Keep this manual work.")


if __name__ == "__main__":
    unittest.main()
