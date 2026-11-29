import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from signsetu_ml.dataset import append_samples, csv_bytes, load_dataset, make_record, migrate_legacy, sha256
from signsetu_ml.schema import COLUMNS, FEATURE_COLUMNS, LEGACY_CLASSES, SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_HASH = "7831d10cde966422e1fe3032885f0697b779a3b9bed5f730addde324051e3215"


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def source(self, lines):
        path = self.folder / "legacy.csv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def row(self, label="hello", value="0.25"):
        return ",".join([value] * 42 + [label])

    def test_original_samples_preserved_exactly(self):
        source = ROOT / "sign_data.csv"
        before = source.read_bytes()
        clean, report, quarantine = migrate_legacy(source)
        self.assertEqual(sha256(before), ORIGINAL_HASH)
        self.assertEqual(source.read_bytes(), before)
        original = list(csv.reader(io.StringIO(before.decode())))
        records = list(csv.DictReader(io.StringIO(clean.decode())))
        valid = [r for r in original if len(r) == 43]
        self.assertEqual(len(records), 94)
        self.assertEqual([[r[c] for c in FEATURE_COLUMNS] + [r["label"]] for r in records], valid)
        summary = json.loads(report)
        self.assertEqual(summary["class_counts"], {"hello": 32, "namaste": 19, "ok": 6, "help": 13, "thankyou": 17, "fuck off": 7})
        self.assertEqual(set(summary["class_counts"]), LEGACY_CLASSES)
        self.assertEqual(summary["clean_sha256"], sha256(clean))
        self.assertEqual([r["source_row"] for r in summary["rows"]], list(range(1, 98)))
        self.assertEqual([r["source_row"] for r in json.loads(quarantine)], [8, 96, 97])
        for r in records:
            for field in ("participant_id", "session_id", "collected_at", "handedness", "camera_id", "collection_conditions"):
                self.assertEqual(r[field], "unknown")
        for marker in (b"<<<<<<<", b"=======", b">>>>>>>"):
            self.assertNotIn(marker, clean)

    def test_reproducible_bytes(self):
        self.assertEqual(migrate_legacy(ROOT / "sign_data.csv"), migrate_legacy(ROOT / "sign_data.csv"))

    def test_corrupt_rows_quarantined_with_original_text(self):
        lines = [self.row(), "<<<<<<< HEAD", "=======", ">>>>>>> branch", "1,2,bad", self.row(value="nan"), self.row(value="inf"), self.row(value="no"), self.row(label=" null "), ""]
        clean, report, quarantine = migrate_legacy(self.source(lines))
        summary, rejected = json.loads(report), json.loads(quarantine)
        self.assertEqual(summary["preserved_samples"], 1)
        self.assertEqual(summary["quarantined_rows"], 9)
        self.assertEqual(summary["total_original_rows"], 10)
        self.assertEqual([r["raw_text"] for r in rejected], [line + "\n" for line in lines[1:]])
        self.assertTrue(all(r["reasons"] for r in rejected))
        self.assertIn("nonfinite", str(rejected))
        self.assertIn("nonnumeric", str(rejected))

    def test_duplicates_are_reported_not_dropped(self):
        clean, report, _ = migrate_legacy(self.source([self.row(), self.row(), self.row(label="help")]))
        summary = json.loads(report)
        self.assertEqual(summary["preserved_samples"], 3)
        self.assertEqual(summary["duplicate_feature_rows_preserved"], 2)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(clean.decode())))), 3)

    def test_header_is_not_silently_swallowed(self):
        _, report, _ = migrate_legacy(self.source([",".join(FEATURE_COLUMNS) + ",label", self.row()]))
        self.assertEqual(json.loads(report)["preserved_samples"], 1)
        self.assertEqual(json.loads(report)["quarantined_rows"], 1)

    def test_canonical_rejects_headerless_input(self):
        with self.assertRaises(ValueError):
            load_dataset(self.source([self.row()]))

    def test_collector_and_trainer_roundtrip(self):
        path = self.folder / "samples.csv"
        a = make_record(["0.25"] * 42, "new sign", "a", participant_id="p01", session_id="s01", collected_at="2026-11-28T00:00:00+00:00", handedness="left", collection_conditions='{"lighting":"daylight"}')
        b = make_record(["0.5"] * 42, "help", "b")
        append_samples(path, [a])
        append_samples(path, [b])
        self.assertEqual(load_dataset(path), [a, b])
        self.assertEqual(path.read_text().count(",".join(COLUMNS)), 1)
        self.assertEqual(len(FEATURE_COLUMNS), 42)
        self.assertEqual(len(COLUMNS), 53)

    def test_append_rejects_bad_batch_without_changing_file(self):
        path = self.folder / "samples.csv"
        a = make_record(["0.25"] * 42, "hello", "a")
        append_samples(path, [a])
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            append_samples(path, [a])
        self.assertEqual(path.read_bytes(), before)
        b = {**a, "sample_id": "b", "lm_00_x": "NaN"}
        with self.assertRaises(ValueError):
            append_samples(path, [b])
        self.assertEqual(path.read_bytes(), before)

    def test_bad_labels_and_features(self):
        for label in ("", " hello", "nan", "NULL", "a\nb", "x<<<<<<<x"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                make_record([0] * 42, label, "a")
        for values in ([0] * 41, [0] * 43, [float("inf")] * 42, ["oops"] * 42):
            with self.subTest(values=values), self.assertRaises(ValueError):
                make_record(values, "hello", "a")

    def test_bad_metadata(self):
        for meta in ({"handedness": "both"}, {"collected_at": "2026-11-28"}, {"collection_conditions": "[]"}, {"collection_conditions": '{"x":NaN}'}, {"source_row": "0"}, {"source_sha256": "bad"}, {"schema_version": "v2"}):
            with self.subTest(meta=meta), self.assertRaises(ValueError):
                make_record([0] * 42, "hello", "a", **meta)

    def test_reader_rejects_blank_rows_and_duplicate_ids(self):
        path = self.folder / "samples.csv"
        a = make_record([0] * 42, "hello", "a")
        path.write_bytes(csv_bytes([a]) + b"\n")
        with self.assertRaises(ValueError):
            load_dataset(path)
        path.write_bytes(csv_bytes([a, a]))
        with self.assertRaises(ValueError):
            load_dataset(path)

    def test_cli_idempotent_and_no_overwrite(self):
        output = self.folder / "output"
        cmd = [sys.executable, "-B", str(ROOT / "validate_dataset.py"), "--output-dir", str(output)]
        a = subprocess.run(cmd, capture_output=True, check=True)
        original = {p.name: p.read_bytes() for p in output.iterdir()}
        b = subprocess.run(cmd, capture_output=True, check=True)
        self.assertEqual(a.stdout, b.stdout)
        self.assertEqual(original, {p.name: p.read_bytes() for p in output.iterdir()})
        (output / "samples.csv").write_text("protected\n")
        fail = subprocess.run(cmd, capture_output=True)
        self.assertNotEqual(fail.returncode, 0)
        self.assertEqual((output / "samples.csv").read_text(), "protected\n")

    def test_trainer_validation_only_and_missing_class_guard(self):
        path = self.folder / "samples.csv"
        path.write_bytes(migrate_legacy(ROOT / "sign_data.csv")[0])
        cmd = [sys.executable, "-B", str(ROOT / "train_sign_model.py"), "--dataset", str(path), "--validate-only"]
        result = subprocess.run(cmd, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)["samples"], 94)
        path.write_bytes(csv_bytes([make_record([0] * 42, "hello", "a")]))
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.assertFalse(any(self.folder.glob("*.pkl")))


if __name__ == "__main__":
    unittest.main()
