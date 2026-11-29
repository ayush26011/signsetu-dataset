"""Stage D experimental evaluation. No production entrypoint imports this module."""
import json
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from .dataset import json_bytes, load_dataset, sha256
from .features import prepare_training_input
from .schema import FEATURE_COLUMNS, LEGACY_CLASSES, SCHEMA_VERSION

SEED = 42
DUPLICATE_RMS = 0.008
LIMITATIONS = [
    'Only 94 legacy samples in this run; unknown participant/session identity.',
    'Geometry-grouped stratified split is exploratory, NOT independent-user evaluation.',
    'Legacy model training membership is unknown: all legacy scores may include training overlap.',
    'Known near duplicates stay together, but unknown user/session correlation cannot be excluded.',
    'Test set is small; per-class precision/recall and significance are unstable.',
    'No unsupported gestures, no-hand frames, dynamic sequences or webcam tests evaluated.',
    'Probability estimates are not independently calibrated; 0.80 rejection is diagnostic only.',
]


def read_inputs(path):
    records = load_dataset(path)
    rows, labels = prepare_training_input(records)
    if set(labels) != LEGACY_CLASSES:
        raise ValueError('Stage D comparison requires exactly the six original classes; no labels silently removed')
    return records, np.asarray(rows, dtype=np.float64), np.asarray(labels)


def build_groups(records, X, threshold=DUPLICATE_RMS):
    """Connected components of known participant/session identity or close geometry."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Invalid grouping threshold')
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        parent[find(j)] = find(i)
    for i in range(len(records)):
        for j in range(i):
            same_identity = any(records[i][k] != 'unknown' and records[i][k] == records[j][k]
                                for k in ('participant_id', 'session_id'))
            if same_identity or np.sqrt(np.mean((X[i] - X[j]) ** 2)) <= threshold:
                union(j, i)
    groups = np.array([find(i) for i in range(len(records))])
    return groups


def make_split(records, X, y, seed=SEED):
    """Choose first label-covered split, using labels/groups only, never model scores."""
    groups = build_groups(records, X)
    classes = set(y)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for outer_fold, (development, test) in enumerate(outer.split(X, y, groups)):
        if set(y[test]) != classes or set(y[development]) != classes:
            continue
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
        for inner_fold, (tr, va) in enumerate(inner.split(X[development], y[development], groups[development])):
            train, validation = development[tr], development[va]
            if set(y[train]) == classes and set(y[validation]) == classes:
                parts = {'train': train, 'validation': validation, 'test': test}
                for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
                    assert not set(groups[parts[a]]) & set(groups[parts[b]])
                manifest = {'seed': seed, 'method': 'stratified_group_folds_first_label_covered',
                    'outer_fold': outer_fold, 'inner_fold': inner_fold,
                    'grouping_rms_threshold': DUPLICATE_RMS, 'group_count': len(set(groups.tolist())),
                    'independent_user_evaluation': False,
                    'partitions': {k: [{'sample_id': records[i]['sample_id'], 'label': str(y[i]), 'group': int(groups[i])} for i in ix] for k, ix in parts.items()},
                    'class_counts': {k: dict(sorted(Counter(y[ix]).items())) for k, ix in parts.items()}}
                return parts, manifest
    raise ValueError('Insufficient independent groups/class coverage for train/validation/test. Collect more data; no row fallback.')


def candidates(seed=SEED):
    return {
        'rf_100': RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        'rf_300_balanced': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=seed, n_jobs=1),
        'extra_200': ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=1),
        'extra_200_leaf2_balanced': ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced', random_state=seed, n_jobs=1),
        'svm_rbf_c1': SVC(C=1, kernel='rbf', gamma='scale', probability=True, random_state=seed),
        'svm_rbf_c10': SVC(C=10, kernel='rbf', gamma='scale', probability=True, random_state=seed),
    }


def validate_pair(model, encoder, expected_labels):
    if getattr(model, 'n_features_in_', None) != len(FEATURE_COLUMNS):
        raise ValueError('Model feature count incompatible')
    if list(encoder.classes_) != sorted(expected_labels):
        raise ValueError('Encoder labels/order incompatible')
    if not np.array_equal(model.classes_, np.arange(len(encoder.classes_))):
        raise ValueError('Model encoded classes incompatible with label encoder')


def evaluate(model, encoder, X, labels, sample_ids=None):
    validate_pair(model, encoder, encoder.classes_.tolist())
    predicted = encoder.inverse_transform(model.predict(X))
    classes = encoder.classes_.tolist()
    details = classification_report(labels, predicted, labels=classes, output_dict=True, zero_division=0)
    probabilities = model.predict_proba(X)
    confidence = probabilities.max(axis=1)
    accepted = confidence >= .80
    # For SVC, predict and argmax(predict_proba) can differ; disclose this explicitly.
    prob_labels = encoder.inverse_transform(np.asarray(model.classes_)[probabilities.argmax(axis=1)])
    return {'n': len(labels), 'accuracy': float(accuracy_score(labels, predicted)),
        'macro_precision': details['macro avg']['precision'], 'macro_recall': details['macro avg']['recall'],
        'macro_f1': details['macro avg']['f1-score'], 'per_class': {k: details[k] for k in classes},
        'labels': classes, 'confusion_matrix': confusion_matrix(labels, predicted, labels=classes).tolist(),
        'prediction_distribution': {k: int(np.sum(predicted == k)) for k in classes},
        'confidence_quantiles': np.quantile(confidence, [0, .25, .5, .75, 1]).tolist(),
        'diagnostic_threshold': .80, 'rejection_rate_at_080': float(np.mean(~accepted)),
        'accepted_accuracy_at_080': float(np.mean(predicted[accepted] == labels[accepted])) if accepted.any() else None,
        'probability_argmax_disagreements': int(np.sum(prob_labels != predicted)),
        'predictions': [{'sample_id': sample_ids[i] if sample_ids else str(i), 'truth': str(labels[i]),
                         'prediction': str(predicted[i]), 'confidence_max': float(confidence[i]),
                         'probabilities': probabilities[i].tolist()} for i in range(len(labels))]}


def select_candidate(X, y, split, seed=SEED):
    """Receives all rows but ONLY accesses train and validation partitions."""
    train, validation = split['train'], split['validation']
    encoder = LabelEncoder().fit(y[train])
    results = {}
    for name, model in candidates(seed).items():
        model.fit(X[train], encoder.transform(y[train]))
        results[name] = evaluate(model, encoder, X[validation], y[validation])
    # Prespecified ranking, fixed lexical tie-break; no test/legacy scores used.
    winner = sorted(results, key=lambda n: (-results[n]['macro_f1'], -results[n]['macro_recall'], -results[n]['accuracy'], n))[0]
    return winner, results


def paired_comparison(baseline, candidate, seed=SEED):
    b = np.array([r['truth'] == r['prediction'] for r in baseline['predictions']], dtype=int)
    c = np.array([r['truth'] == r['prediction'] for r in candidate['predictions']], dtype=int)
    n = len(b)
    if n != len(c) or n == 0:
        raise ValueError('Paired comparison requires equal nonempty samples')
    if [(r['sample_id'],r['truth']) for r in baseline['predictions']] != [(r['sample_id'],r['truth']) for r in candidate['predictions']]:
        raise ValueError('Comparison sample identities differ')
    rng = np.random.default_rng(seed)
    delta = c - b
    estimates = delta[rng.integers(0, n, size=(5000, n))].mean(axis=1)
    wins, losses = int(np.sum(delta == 1)), int(np.sum(delta == -1))
    p = float(binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.0
    return {'candidate_minus_baseline_accuracy': float(delta.mean()),
        'descriptive_paired_bootstrap_95_interval': np.quantile(estimates, [.025,.975]).tolist(),
        'candidate_only_correct': wins, 'baseline_only_correct': losses,
        'descriptive_exact_mcnemar_p': p, 'bootstrap_seed': seed, 'bootstrap_replicates': 5000,
        'conclusion': 'INCONCLUSIVE', 'promotion_justified': False,
        'reason': 'Legacy training overlap unknown; small correlated test set, no independent users or unknown gestures. Bootstrap independence assumptions may not hold.'}


def save_bundle(path, model, encoder, metadata):
    """Exclusive new bundle. Trusted local pickle only; hashes are integrity, not authentication."""
    path = Path(path)
    validate_pair(model, encoder, metadata['labels'])
    path.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, path / 'candidate_model.pkl')
    joblib.dump(encoder, path / 'candidate_label_encoder.pkl')
    feature = {'schema_version': SCHEMA_VERSION, 'feature_count': 42, 'feature_order': list(FEATURE_COLUMNS),
               'normalization': 'wrist subtraction only; stored features not normalized again'}
    (path / 'features.json').write_bytes(json_bytes(feature))
    manifest = {**metadata, 'feature_schema': feature,
        'dependencies': {k: version(k) for k in ['numpy','scikit-learn','scipy','joblib']},
        'python': platform.python_version(),
        'hashes': {n: sha256((path / n).read_bytes()) for n in ['candidate_model.pkl','candidate_label_encoder.pkl','features.json']}}
    (path / 'manifest.json').write_bytes(json_bytes(manifest))
    return manifest


def load_bundle(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    expected = {'candidate_model.pkl', 'candidate_label_encoder.pkl', 'features.json'}
    if set(manifest['hashes']) != expected:
        raise ValueError('Incomplete bundle')
    for name, digest in manifest['hashes'].items():
        if sha256((path / name).read_bytes()) != digest:
            raise ValueError('Bundle checksum mismatch: ' + name)
    feature = json.loads((path / 'features.json').read_text())
    if feature != manifest['feature_schema'] or feature['schema_version'] != SCHEMA_VERSION or feature['feature_order'] != list(FEATURE_COLUMNS) or feature['feature_count'] != 42:
        raise ValueError('Incompatible feature schema')
    for key in ['numpy','scikit-learn','joblib']:
        if manifest['dependencies'][key] != version(key):
            raise ValueError('Dependency version mismatch: ' + key)
    model = joblib.load(path / 'candidate_model.pkl')
    encoder = joblib.load(path / 'candidate_label_encoder.pkl')
    validate_pair(model, encoder, manifest['labels'])
    return model, encoder, manifest


def run_experiment(dataset, legacy_model, legacy_encoder, output, seed=SEED):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Experimental output must be a NEW directory')
    paths = [Path(dataset), Path(legacy_model), Path(legacy_encoder)]
    hashes = {str(p.resolve()): sha256(p.read_bytes()) for p in paths}
    records, X, y = read_inputs(dataset)
    baseline, baseline_encoder = joblib.load(legacy_model), joblib.load(legacy_encoder)
    validate_pair(baseline, baseline_encoder, set(y))
    split, split_manifest = make_split(records, X, y, seed)
    config = {'seed': seed, 'selection': 'validation macro F1, macro recall, accuracy, lexical name',
        'candidates': {name: model.get_params() for name, model in candidates(seed).items()},
        'dataset_sha256': hashes[str(Path(dataset).resolve())], 'feature_order': list(FEATURE_COLUMNS),
        'feature_schema': SCHEMA_VERSION, 'legacy_model_sha256': hashes[str(Path(legacy_model).resolve())],
        'legacy_encoder_sha256': hashes[str(Path(legacy_encoder).resolve())]}
    output.mkdir(parents=True, exist_ok=False)
    for directory in ['configs','metrics','plots','reports']:
        (output/directory).mkdir()
    (output/'configs/training.json').write_bytes(json_bytes(config))
    (output/'configs/splits.json').write_bytes(json_bytes(split_manifest))
    winner, validation = select_candidate(X, y, split, seed)
    # Selection is finalized before accessing final test observations for scoring.
    (output/'metrics/validation_selection.json').write_bytes(json_bytes({'winner':winner,'results':validation}))
    development = np.concatenate([split['train'],split['validation']])
    encoder = LabelEncoder().fit(y[development])
    candidate = candidates(seed)[winner]
    candidate.fit(X[development], encoder.transform(y[development]))
    test = split['test']
    ids = [r['sample_id'] for r in records]
    test_ids = [ids[i] for i in test]
    baseline_all = evaluate(baseline, baseline_encoder, X, y, ids)
    baseline_test = evaluate(baseline, baseline_encoder, X[test], y[test], test_ids)
    candidate_test = evaluate(candidate, encoder, X[test], y[test], test_ids)
    comparison = paired_comparison(baseline_test,candidate_test,seed)
    metrics = {'baseline_all_overlap_unknown':baseline_all, 'baseline_test_overlap_unknown':baseline_test,
               'candidate_test_held_out':candidate_test, 'comparison':comparison}
    for name,data in metrics.items():
        (output/'metrics'/f'{name}.json').write_bytes(json_bytes(data))
    metadata = {'model_version':output.name,'trained_at_utc':datetime.now(timezone.utc).isoformat(),
        'dataset_sha256':config['dataset_sha256'],'labels':encoder.classes_.tolist(),'selected_candidate':winner,
        'hyperparameters':candidate.get_params(), 'validation_metrics':{k:v for k,v in validation[winner].items() if k!='predictions'},
        'test_metrics':{k:v for k,v in candidate_test.items() if k!='predictions'},
        'split_sha256':sha256((output/'configs/splits.json').read_bytes()),
        'training_config_sha256':sha256((output/'configs/training.json').read_bytes()),'promotion_status':'NOT_PROMOTED'}
    save_bundle(output/'models',candidate,encoder,metadata)
    loaded, loaded_encoder, _ = load_bundle(output/'models')
    assert np.array_equal(loaded.predict(X[test]),candidate.predict(X[test]))
    for p in paths:
        assert sha256(p.read_bytes()) == hashes[str(p.resolve())], 'Input unexpectedly changed'
    (output/'reports/limitations.json').write_bytes(json_bytes(LIMITATIONS))
    return {'winner':winner, 'split_sizes':{k:len(v) for k,v in split.items()},'metrics':metrics,
            'validation_scores':{name: {k:r[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1']} for name,r in validation.items()}}
