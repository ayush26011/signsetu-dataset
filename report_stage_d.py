"""Render frozen Stage D metrics; never refit or select a model."""
import argparse
import csv
import io
import json
from pathlib import Path


def create_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    root = Path(root)
    result = json.loads((root/'reports/summary.json').read_text())
    split = json.loads((root/'configs/splits.json').read_text())
    manifest = json.loads((root/'models/manifest.json').read_text())
    metrics = result['metrics']
    names = ['baseline_all_overlap_unknown','baseline_test_overlap_unknown','candidate_test_held_out']
    destinations = [root/'plots/confusion_matrices.png',root/'plots/validation_macro_f1.png',root/'reports/STAGE_D_REPORT.md']
    destinations += [root/'metrics'/f'{name}_confusion.csv' for name in names]
    if any(path.exists() for path in destinations):
        raise FileExistsError('Reports/plots already exist; refusing overwrite')
    fig, axes = plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
    for ax,name,title in zip(axes,names,['Legacy: all 94 (overlap unknown)','Legacy: same 21 (overlap unknown)','Candidate: held-out 21']):
        m=metrics[name];matrix=np.array(m['confusion_matrix'])
        ax.imshow(matrix,cmap='Blues');ax.set_title(title);ax.set_xlabel('Predicted label');ax.set_ylabel('True label')
        ax.set_xticks(range(6),m['labels'],rotation=55,ha='right');ax.set_yticks(range(6),m['labels'])
        for i in range(6):
            for j in range(6):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
        with (root/'metrics'/f'{name}_confusion.csv').open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['true/predicted']+m['labels'])
            for label,row in zip(m['labels'],matrix):w.writerow([label]+row.tolist())
    fig.savefig(destinations[0],dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    scores=result['validation_scores'];ax.barh(list(scores),[v['macro_f1'] for v in scores.values()]);ax.set_xlim(0,1);ax.set_xlabel('Validation macro F1');ax.set_title('18 validation samples; test scores not used for selection')
    fig.savefig(destinations[1],dpi=160);plt.close(fig)
    lines=['# SignSetu Stage D — experimental training and evaluation','',
        '**Decision: INCONCLUSIVE; candidate NOT PROMOTED. Production remains unchanged.**','',
        '## Protocol and protection','',
        'Uses the canonical Stage C feature preparation: exactly 42 wrist-relative x/y features, no second normalization. Original six labels are unchanged. All pre-existing source/data/model files remain untouched; new code and experimental outputs are separate.',
        '',f"Dataset SHA-256: `{manifest['dataset_sha256']}`. Seed: 42. {split['group_count']} groups from 94 samples; known participants/sessions and connected near-duplicate geometry stay in one partition. RMS grouping threshold: 0.008 (inherited collection heuristic, not tuned on results).",
        '',f"Split: {result['split_sizes']}. First stratified group-fold combination covering all classes is selected using labels/group membership only. Candidate ranking is validation macro F1, then macro recall, accuracy, then lexical name. Winner is refitted on train+validation (73 rows), then evaluated on the untouched 21-row test partition. No test score selected hyperparameters.",
        '', 'This is an exploratory grouped row split, NOT an independent-user split. Unknown correlations remain. The legacy model may have seen any/all of these rows during its original training: neither its all-data nor subset score is an unbiased held-out estimate.',
        '', 'Class coverage is especially weak: `ok` has 1 train, 1 validation and 4 test samples. sklearn emitted: "The least populated class in y has only 2 members, which is less than n_splits=4." This warning is not suppressed. The split was not changed after seeing model results.',
        '', '## Split class counts','', '| Class | Train | Validation | Test |','|---|---:|---:|---:|']
    for label in manifest['labels']:lines.append('| '+label+' | '+' | '.join(str(split['class_counts'][p][label]) for p in ['train','validation','test'])+' |')
    lines += ['', '## Validation-only candidate comparison','', '| Candidate | Accuracy | Macro precision | Macro recall | Macro F1 |','|---|---:|---:|---:|---:|']
    for name,m in scores.items():lines.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} |")
    lines += ['',f"Selected: **{result['winner']}**. Configuration: `{json.dumps(manifest['hyperparameters'],sort_keys=True)}`.",
        '', 'SVM uses existing wrist-relative vectors directly, gamma=scale computed on training observations, no added scaler. Probability fitting is internal training-only libsvm calibration; with this tiny dataset probabilities are not independently validated.',
        '', '## Baseline and final candidate metrics','', '| Evaluation | N | Accuracy | Macro precision | Macro recall | Macro F1 |','|---|---:|---:|---:|---:|---:|']
    for name in names:
        m=metrics[name];lines.append(f"| {name} | {m['n']} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} |")
    for name in names:
        m=metrics[name]
        lines += ['',f'### {name} — per-class results','', '| Class | Support | Precision | Recall | F1 | Predicted count |','|---|---:|---:|---:|---:|---:|']
        for label,v in m['per_class'].items():lines.append(f"| {label} | {int(v['support'])} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1-score']:.4f} | {m['prediction_distribution'][label]} |")
        lines += ['', 'Confusion matrix: rows=true, columns=predicted; label order: '+', '.join(m['labels']), '', '```text']
        lines.extend(str(row) for row in m['confusion_matrix']);lines.append('```')
    cand=metrics['candidate_test_held_out'];baseline=metrics['baseline_test_overlap_unknown'];comparison=metrics['comparison']
    lines += ['', '## Errors, uncertainty and practical interpretation','',
        'Candidate misses: hello → help (source row 7), hello → namaste (row 39), help → hello (row 61). Candidate hello recall is 5/7 and help recall is 2/3. Legacy subset misses help → hello and thankyou → namaste. Correct outcomes on classes with only 2–4 test samples do not establish reliable recognition.',
        '', f"Candidate minus legacy subset accuracy: {comparison['candidate_minus_baseline_accuracy']*100:.2f} percentage points. Descriptive paired-bootstrap 95% interval: {[round(v*100,2) for v in comparison['descriptive_paired_bootstrap_95_interval']]} percentage points; exact McNemar p={comparison['descriptive_exact_mcnemar_p']:.3f}. Candidate-only correct: {comparison['candidate_only_correct']}; legacy-only correct: {comparison['baseline_only_correct']}. Candidate macro F1 differs by {cand['macro_f1']-baseline['macro_f1']:.4f}.",
        '', 'Neither statistically credible nor practically reliable improvement is established. Bootstrap/McNemar are descriptive only: small correlated observations and legacy training overlap invalidate strong generalization claims. No training-set score is offered as real-world accuracy.',
        '', '## Confidence and runtime incompatibility warning','',
        f"Legacy subset rejection at the existing diagnostic 0.80 gate: {baseline['rejection_rate_at_080']:.4f}; candidate rejection: {cand['rejection_rate_at_080']:.4f}. Zero candidate test observations meet that gate. Threshold was not tuned on the final test set.",
        '', f"SVC predict() and probability argmax disagree on {cand['probability_argmax_disagreements']} test observations. Metrics above use predict(). The current production Flask implementation uses probability argmax, so these SVM results are NOT a drop-in API behaviour guarantee. Bundle records classifier/hyperparameters; deployment would require an explicit decision rule and independent calibration. Existing production system has not been changed.",
        '', '## Artifacts and reproducibility','',
        '`models/`: candidate model, paired encoder, feature configuration, checksum manifest, dependency versions, training timestamp, validation/test metrics and dataset fingerprint. Load only trusted local bundles; hashes detect accidental mismatches, not malicious pickle payloads.',
        '', '`configs/`: all candidate hyperparameters and exact sample-ID/group splits. `metrics/`: validation results, baseline/all and paired subset metrics, candidate test metrics, confusion CSVs, per-sample predictions/probabilities and comparison uncertainty. `plots/`: confusion matrices and validation comparison.',
        '', 'Metrics/splits/predictions are reproducible with the same input hashes, seed and recorded dependencies. Training timestamp differs on a rerun. Existing experiment folders cannot be overwritten.',
        '', '```sh', 'python3 -B run_stage_d.py --run-name stage-d-reproduction-v1', 'python3 -B report_stage_d.py --run-name stage-d-reproduction-v1', 'python3 -B -m unittest discover -s tests -v', '```',
        '', 'A new run uses the same fixed held-out partition. Repeating it verifies reproducibility, not additional independent evidence. Future model development must reserve fresh test participants after this test has been inspected.',
        '', '## Files added and test evidence','',
        'Added code: `signsetu_ml/experiment.py`, `run_stage_d.py`, `report_stage_d.py`, `tests/test_experiment.py`. Added outputs: `experiments/stage-d-v1/` and `reports/stage-d-v1/verification.json`. No existing source file was modified in Stage D.',
        '', 'Exact executed regression/reproducibility test counts and protected before/after hashes are in `reports/stage-d-v1/verification.json`. Tests cover schema/encoder integrity, training determinism, split/group separation, test-data exclusion during selection, bundle checksum/schema rejection, metrics, invalid/missing data and existing-artifact protection.',
        '', '## Remaining work and promotion','',
        'More genuine participant-separated sessions and substantially more samples for rare classes are necessary. Add a separately reviewed unknown-gesture/no-hand evaluation corpus; verify static versus dynamic semantics. Do not fabricate metadata or sequences. No webcam data, live latency or recognition reliability was measured here. No independent-user accuracy exists for this experiment.',
        '', '**Promotion is not justified. The original model remains active. Stage E is not started.**','']
    with destinations[2].open('x') as f:f.write('\n'.join(lines))
    return destinations[2]


def main():
    import re
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name',default='stage-d-v1')
    args=parser.parse_args()
    if not re.fullmatch(r'stage-d-[a-zA-Z0-9_-]+',args.run_name):parser.error('Invalid run-name')
    print(create_report(Path(__file__).resolve().parent/'experiments'/args.run_name))


if __name__=='__main__':main()
