"""Experimental pipeline tests. Real legacy rows for fitting, no invented data claims."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

from signsetu_ml.dataset import csv_bytes, json_bytes, sha256
from signsetu_ml.experiment import (build_groups, candidates, evaluate, load_bundle, make_split,
    paired_comparison, read_inputs, run_experiment, save_bundle, select_candidate, validate_pair)
from signsetu_ml.schema import FEATURE_COLUMNS, SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/clean/legacy-v1/samples.csv'


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.X, cls.y = read_inputs(DATA)
        cls.parts, cls.split = make_split(cls.records, cls.X, cls.y)
        cls.encoder = LabelEncoder().fit(cls.y[cls.parts['train']])
        cls.model = candidates()['rf_100'].fit(cls.X[cls.parts['train']], cls.encoder.transform(cls.y[cls.parts['train']]))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def test_feature_schema_compatibility(self):
        self.assertEqual(self.X.shape, (94,42))
        self.assertEqual(len(FEATURE_COLUMNS),42)
        self.assertTrue(np.all(self.X[:,:2] == 0))
        validate_pair(self.model,self.encoder,set(self.y))
        model = copy.deepcopy(self.model)
        model.n_features_in_ = 43
        with self.assertRaises(ValueError):
            validate_pair(model,self.encoder,set(self.y))

    def test_encoder_pair_compatibility(self):
        encoder = copy.deepcopy(self.encoder)
        encoder.classes_ = encoder.classes_[::-1]
        with self.assertRaises(ValueError):
            validate_pair(self.model,encoder,set(self.y))
        model = copy.deepcopy(self.model)
        model.classes_ = model.classes_[::-1]
        with self.assertRaises(ValueError):
            validate_pair(model,self.encoder,set(self.y))

    def test_reproducible_training(self):
        model = candidates()['rf_100'].fit(self.X[self.parts['train']], self.encoder.transform(self.y[self.parts['train']]))
        np.testing.assert_array_equal(model.predict_proba(self.X),self.model.predict_proba(self.X))

    def test_partition_separation_and_group_coverage(self):
        groups = build_groups(self.records,self.X)
        parts, manifest = make_split(self.records,self.X,self.y)
        self.assertEqual(manifest,self.split)
        for a,b in [('train','test'),('train','validation'),('validation','test')]:
            self.assertFalse(set(parts[a]) & set(parts[b]))
            self.assertFalse(set(groups[parts[a]]) & set(groups[parts[b]]))
        self.assertEqual(set(np.concatenate(list(parts.values()))),set(range(94)))
        for ix in parts.values():
            self.assertEqual(set(self.y[ix]),set(self.y))

    def test_identity_and_near_duplicates_grouped(self):
        records = copy.deepcopy(self.records)
        records[0]['participant_id'] = records[30]['participant_id'] = 'fixture-participant'
        records[2]['session_id'] = records[40]['session_id'] = 'fixture-session'
        X = self.X.copy()
        X[50] = X[60]
        groups = build_groups(records,X)
        self.assertEqual(groups[0],groups[30])
        self.assertEqual(groups[2],groups[40])
        self.assertEqual(groups[50],groups[60])

    def test_selection_never_uses_test_features_or_labels(self):
        winner, results = select_candidate(self.X,self.y,self.parts)
        changedX, changedY = self.X.copy(),self.y.astype(object).copy()
        changedX[self.parts['test']] = np.nan
        changedY[self.parts['test']] = 'test_only_poison'
        other, metrics = select_candidate(changedX,changedY,self.parts)
        self.assertEqual(winner,other)
        self.assertEqual(results,metrics)

    def test_save_load_and_integrity(self):
        path = self.folder/'models'
        save_bundle(path,self.model,self.encoder,{'labels':self.encoder.classes_.tolist()})
        model,encoder,manifest = load_bundle(path)
        np.testing.assert_array_equal(model.predict(self.X),self.model.predict(self.X))
        self.assertEqual(manifest['feature_schema']['schema_version'],SCHEMA_VERSION)
        with self.assertRaises(FileExistsError):
            save_bundle(path,self.model,self.encoder,{'labels':self.encoder.classes_.tolist()})
        file = path/'candidate_label_encoder.pkl'
        file.write_bytes(file.read_bytes()+b'tamper')
        with self.assertRaises(ValueError):
            load_bundle(path)

    def test_loader_rejects_changed_feature_order(self):
        path = self.folder/'models'
        save_bundle(path,self.model,self.encoder,{'labels':self.encoder.classes_.tolist()})
        feature = json.loads((path/'features.json').read_text())
        feature['feature_order'] = feature['feature_order'][::-1]
        (path/'features.json').write_bytes(json_bytes(feature))
        manifest = json.loads((path/'manifest.json').read_text())
        manifest['hashes']['features.json'] = sha256((path/'features.json').read_bytes())
        manifest['feature_schema'] = feature
        (path/'manifest.json').write_bytes(json_bytes(manifest))
        with self.assertRaises(ValueError):
            load_bundle(path)

    def test_metrics_and_paired_identity(self):
        ix = self.parts['test']
        metric = evaluate(self.model,self.encoder,self.X[ix],self.y[ix])
        pred = self.encoder.inverse_transform(self.model.predict(self.X[ix]))
        self.assertEqual(metric['accuracy'],accuracy_score(self.y[ix],pred))
        self.assertEqual(metric['macro_f1'],f1_score(self.y[ix],pred,average='macro'))
        self.assertEqual(np.sum(metric['confusion_matrix']),len(ix))
        self.assertEqual(sum(metric['prediction_distribution'].values()),len(ix))
        compared = paired_comparison(metric,metric)
        self.assertEqual(compared['candidate_minus_baseline_accuracy'],0)
        self.assertFalse(compared['promotion_justified'])
        bad = copy.deepcopy(metric)
        bad['predictions'][0]['sample_id'] = 'different'
        with self.assertRaises(ValueError):
            paired_comparison(metric,bad)

    def test_missing_invalid_data_and_class_loss(self):
        with self.assertRaises(FileNotFoundError):
            read_inputs(self.folder/'missing.csv')
        path = self.folder/'invalid.csv'
        path.write_text('bad,header\n')
        with self.assertRaises(ValueError):
            read_inputs(path)
        path.write_bytes(csv_bytes([r for r in self.records if r['label'] != 'ok']))
        with self.assertRaises(ValueError):
            read_inputs(path)
        records = copy.deepcopy(self.records)
        records[0]['lm_01_x'] = 'nan'
        with self.assertRaises(ValueError):
            csv_bytes(records)

    def test_production_and_existing_output_protection(self):
        paths=[ROOT/'sign_model.pkl',ROOT/'label_encoder.pkl',ROOT/'sign_data.csv',DATA]
        before={p:sha256(p.read_bytes()) for p in paths}
        for target in [ROOT,ROOT/'sign_model.pkl',ROOT/'data/clean/legacy-v1']:
            with self.assertRaises(FileExistsError):
                run_experiment(DATA,paths[0],paths[1],target)
        self.assertEqual(before,{p:sha256(p.read_bytes()) for p in paths})

    def test_full_experiment_reproduces_frozen_run(self):
        result = run_experiment(DATA,ROOT/'sign_model.pkl',ROOT/'label_encoder.pkl',self.folder/'reproduction')
        frozen = json.loads((ROOT/'experiments/stage-d-v1/reports/summary.json').read_text())
        self.assertEqual(result,frozen)
        self.assertEqual((self.folder/'reproduction/configs/splits.json').read_bytes(),(ROOT/'experiments/stage-d-v1/configs/splits.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
