"""Synthetic fixtures test software contracts ONLY, never recognition accuracy."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from signsetu_ml.collection import CollectorSession
from signsetu_ml.dataset import load_dataset, migrate_legacy
from signsetu_ml.features import FeatureError, extract_features, features_from_record, prepare_training_input
from signsetu_ml.quality import quality_report

ROOT = Path(__file__).resolve().parents[1]


def landmarks(offset=0):
    return [{"x": .4 + i * .006 + offset, "y": .5 - (i % 5) * .025, "z": .001 * i} for i in range(21)]


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def session(self, **kwargs):
        return CollectorSession(self.root, kwargs.pop('participant', 'participant-A'), ['hello', 'new sign'],
            'test-camera-fixture', conditions='{"lighting":"test fixture only"}', **kwargs)

    def test_exact_order_and_determinism(self):
        points = landmarks()
        expected = tuple(p[c] - points[0][c] for p in points for c in ('x', 'y'))
        result = extract_features(points)
        self.assertEqual(len(result), 42)
        self.assertEqual(result, expected)
        self.assertEqual(result, extract_features(points))
        wrapped = SimpleNamespace(landmark=[SimpleNamespace(**p) for p in points])
        self.assertEqual(result, extract_features(wrapped))

    def test_missing_invalid_nonfinite_and_quality(self):
        bad = [None, [], landmarks()[:20], landmarks() + landmarks()[:1], [{}] * 21,
               [{'x': .5, 'y': .5}] * 21]
        for key, value in [('x', math.nan), ('y', math.inf), ('z', math.nan), ('x', '0.5'), ('x', True), ('y', 1.1)]:
            points = landmarks()
            points[5][key] = value
            bad.append(points)
        for points in bad:
            with self.subTest(points=points), self.assertRaises(FeatureError):
                extract_features(points)

    def test_roundtrip_shared_training_features_and_metadata(self):
        session = self.session()
        record = session.capture(landmarks(), 'hello', 'left', now=0)
        self.assertIsNotNone(record)
        stored = load_dataset(session.path / 'samples.csv')
        x, y = prepare_training_input(stored)
        self.assertEqual(x[0], extract_features(landmarks()))
        self.assertEqual(features_from_record(stored[0]), x[0])
        self.assertEqual(y, ['hello'])
        for field in ('participant_id', 'session_id', 'collected_at', 'handedness', 'camera_id', 'collection_conditions'):
            self.assertEqual(stored[0][field], record[field])
        self.assertEqual(stored[0]['source_sha256'], 'unknown')
        session.finish()
        events = [json.loads(x) for x in (session.path / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[0]['landmarks'], landmarks())
        self.assertEqual(events[-1]['status'], 'saved')

    def test_duplicates_near_duplicates_and_interval_are_reported(self):
        session = self.session()
        self.assertIsNotNone(session.capture(landmarks(), 'hello', 'right', now=0))
        self.assertIsNone(session.capture(landmarks(), 'hello', 'right', now=.1))
        self.assertEqual(session.last_status, 'SAMPLING_INTERVAL')
        self.assertIsNone(session.capture(landmarks(), 'hello', 'right', now=1))
        near = landmarks()
        near[10]['x'] += .001
        self.assertIsNone(session.capture(near, 'hello', 'right', now=2))
        self.assertIsNone(session.capture(landmarks(), 'new sign', 'right', now=3))
        events = (session.path / 'events.jsonl').read_text()
        self.assertIn('EXACT_DUPLICATE', events)
        self.assertIn('NEAR_DUPLICATE', events)
        self.assertEqual(len(load_dataset(session.path / 'samples.csv')), 1)

    def test_required_metadata_and_multiple_hands_rejected(self):
        session = self.session()
        for i, (points, hand, count) in enumerate([(None, 'unknown', 0), (landmarks(), 'left', 2), (landmarks(), 'unknown', 1)]):
            self.assertIsNone(session.capture(points, 'hello', hand, hand_count=count, now=i))
        self.assertFalse((session.path / 'samples.csv').exists())
        with self.assertRaises(ValueError):
            self.session(participant='unknown')

    def test_multiple_participants_sessions_and_new_labels(self):
        a, b, c = self.session(), self.session(participant='participant-B'), self.session()
        for session in (a, b, c):
            self.assertIsNotNone(session.capture(landmarks(), 'new sign', 'left', now=0))
        report = quality_report(a.records + b.records + c.records)
        self.assertEqual(report['known_participants'], 2)
        self.assertEqual(report['known_sessions'], 3)
        self.assertEqual(report['class_counts'], {'new sign': 3})
        self.assertEqual(report['samples_removed'], 0)
        self.assertTrue(report['class_targets']['hello']['below_target'])
        self.assertEqual(len(report['suspicious_samples']), 2)

    def test_reference_duplicates_do_not_change_reference(self):
        original = self.session()
        original.capture(landmarks(), 'hello', 'left', now=0)
        before = (original.path / 'samples.csv').read_bytes()
        other = self.session(references=original.records)
        self.assertIsNone(other.capture(landmarks(), 'hello', 'left', now=0))
        self.assertEqual((original.path / 'samples.csv').read_bytes(), before)

    def test_exclusive_session_and_output_protection(self):
        with patch('signsetu_ml.collection.uuid4', return_value=SimpleNamespace(hex='fixed')):
            a = self.session()
            before = (a.path / 'session.json').read_bytes()
            with self.assertRaises(FileExistsError):
                self.session()
            self.assertEqual((a.path / 'session.json').read_bytes(), before)
        for name in ('sign_data.csv', 'sign_model.pkl', 'label_encoder.pkl', 'samples.csv'):
            path = self.root / name
            path.write_bytes(b'protected-original')
            with self.assertRaises(OSError):
                CollectorSession(path, 'p1', ['hello'], 'fixture')
            self.assertEqual(path.read_bytes(), b'protected-original')
        a.finish()
        report = (a.path / 'quality_report.json').read_bytes()
        with self.assertRaises(FileExistsError):
            a.finish()
        self.assertEqual((a.path / 'quality_report.json').read_bytes(), report)

    def test_legacy_compatibility_no_reextraction(self):
        records = load_dataset(ROOT / 'data/clean/legacy-v1/samples.csv')
        x, y = prepare_training_input(records)
        self.assertEqual(len(x), 94)
        self.assertEqual(len(set(y)), 6)
        self.assertTrue(all(len(v) == 42 for v in x))
        clean, _, _ = migrate_legacy(ROOT / 'sign_data.csv')
        self.assertEqual(clean, (ROOT / 'data/clean/legacy-v1/samples.csv').read_bytes())
        report = quality_report(records)
        self.assertEqual(report['known_participants'], 0)
        self.assertEqual(report['samples_removed'], 0)

    def test_report_refuses_existing_artifact(self):
        path = self.root / 'sign_model.pkl'
        path.write_bytes(b'protected')
        cmd = [sys.executable, '-B', str(ROOT / 'validate_collection.py'), str(ROOT / 'data/clean/legacy-v1/samples.csv'), '--report', str(path)]
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.assertEqual(path.read_bytes(), b'protected')

    def test_import_and_help_do_not_open_camera(self):
        code = "import sys; import collect_data; assert 'cv2' not in sys.modules; assert 'mediapipe' not in sys.modules"
        subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, check=True)
        subprocess.run([sys.executable, '-B', str(ROOT / 'collect_data.py'), '--help'], check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
