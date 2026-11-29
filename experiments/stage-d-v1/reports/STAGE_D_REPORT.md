# SignSetu Stage D — experimental training and evaluation

**Decision: INCONCLUSIVE; candidate NOT PROMOTED. Production remains unchanged.**

## Protocol and protection

Uses the canonical Stage C feature preparation: exactly 42 wrist-relative x/y features, no second normalization. Original six labels are unchanged. All pre-existing source/data/model files remain untouched; new code and experimental outputs are separate.

Dataset SHA-256: `f5e55f85375b8a1c1951eeb150678affa45665f52adc734be913b8075d580c3e`. Seed: 42. 91 groups from 94 samples; known participants/sessions and connected near-duplicate geometry stay in one partition. RMS grouping threshold: 0.008 (inherited collection heuristic, not tuned on results).

Split: {'test': 21, 'train': 55, 'validation': 18}. First stratified group-fold combination covering all classes is selected using labels/group membership only. Candidate ranking is validation macro F1, then macro recall, accuracy, then lexical name. Winner is refitted on train+validation (73 rows), then evaluated on the untouched 21-row test partition. No test score selected hyperparameters.

This is an exploratory grouped row split, NOT an independent-user split. Unknown correlations remain. The legacy model may have seen any/all of these rows during its original training: neither its all-data nor subset score is an unbiased held-out estimate.

Class coverage is especially weak: `ok` has 1 train, 1 validation and 4 test samples. sklearn emitted: "The least populated class in y has only 2 members, which is less than n_splits=4." This warning is not suppressed. The split was not changed after seeing model results.

## Split class counts

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| fuck off | 4 | 1 | 2 |
| hello | 20 | 5 | 7 |
| help | 7 | 3 | 3 |
| namaste | 12 | 4 | 3 |
| ok | 1 | 1 | 4 |
| thankyou | 11 | 4 | 2 |

## Validation-only candidate comparison

| Candidate | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| extra_200 | 0.7778 | 0.8444 | 0.8417 | 0.8397 |
| extra_200_leaf2_balanced | 0.7778 | 0.8833 | 0.8417 | 0.8444 |
| rf_100 | 0.7222 | 0.6667 | 0.6750 | 0.6472 |
| rf_300_balanced | 0.7778 | 0.8444 | 0.8417 | 0.8397 |
| svm_rbf_c1 | 0.6667 | 0.4417 | 0.5083 | 0.4706 |
| svm_rbf_c10 | 0.8333 | 0.9000 | 0.8833 | 0.8873 |

Selected: **svm_rbf_c10**. Configuration: `{"C": 10, "break_ties": false, "cache_size": 200, "class_weight": null, "coef0": 0.0, "decision_function_shape": "ovr", "degree": 3, "gamma": "scale", "kernel": "rbf", "max_iter": -1, "probability": true, "random_state": 42, "shrinking": true, "tol": 0.001, "verbose": false}`.

SVM uses existing wrist-relative vectors directly, gamma=scale computed on training observations, no added scaler. Probability fitting is internal training-only libsvm calibration; with this tiny dataset probabilities are not independently validated.

## Baseline and final candidate metrics

| Evaluation | N | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| baseline_all_overlap_unknown | 94 | 0.9468 | 0.9671 | 0.9320 | 0.9473 |
| baseline_test_overlap_unknown | 21 | 0.9048 | 0.9375 | 0.8611 | 0.8762 |
| candidate_test_held_out | 21 | 0.8571 | 0.8750 | 0.8968 | 0.8822 |

### baseline_all_overlap_unknown — per-class results

| Class | Support | Precision | Recall | F1 | Predicted count |
|---|---:|---:|---:|---:|---:|
| fuck off | 7 | 1.0000 | 0.8571 | 0.9231 | 6 |
| hello | 32 | 0.9143 | 1.0000 | 0.9552 | 35 |
| help | 13 | 1.0000 | 0.8462 | 0.9167 | 11 |
| namaste | 19 | 0.9474 | 0.9474 | 0.9474 | 19 |
| ok | 6 | 1.0000 | 1.0000 | 1.0000 | 6 |
| thankyou | 17 | 0.9412 | 0.9412 | 0.9412 | 17 |

Confusion matrix: rows=true, columns=predicted; label order: fuck off, hello, help, namaste, ok, thankyou

```text
[6, 0, 0, 0, 0, 1]
[0, 32, 0, 0, 0, 0]
[0, 2, 11, 0, 0, 0]
[0, 1, 0, 18, 0, 0]
[0, 0, 0, 0, 6, 0]
[0, 0, 0, 1, 0, 16]
```

### baseline_test_overlap_unknown — per-class results

| Class | Support | Precision | Recall | F1 | Predicted count |
|---|---:|---:|---:|---:|---:|
| fuck off | 2 | 1.0000 | 1.0000 | 1.0000 | 2 |
| hello | 7 | 0.8750 | 1.0000 | 0.9333 | 8 |
| help | 3 | 1.0000 | 0.6667 | 0.8000 | 2 |
| namaste | 3 | 0.7500 | 1.0000 | 0.8571 | 4 |
| ok | 4 | 1.0000 | 1.0000 | 1.0000 | 4 |
| thankyou | 2 | 1.0000 | 0.5000 | 0.6667 | 1 |

Confusion matrix: rows=true, columns=predicted; label order: fuck off, hello, help, namaste, ok, thankyou

```text
[2, 0, 0, 0, 0, 0]
[0, 7, 0, 0, 0, 0]
[0, 1, 2, 0, 0, 0]
[0, 0, 0, 3, 0, 0]
[0, 0, 0, 0, 4, 0]
[0, 0, 0, 1, 0, 1]
```

### candidate_test_held_out — per-class results

| Class | Support | Precision | Recall | F1 | Predicted count |
|---|---:|---:|---:|---:|---:|
| fuck off | 2 | 1.0000 | 1.0000 | 1.0000 | 2 |
| hello | 7 | 0.8333 | 0.7143 | 0.7692 | 6 |
| help | 3 | 0.6667 | 0.6667 | 0.6667 | 3 |
| namaste | 3 | 0.7500 | 1.0000 | 0.8571 | 4 |
| ok | 4 | 1.0000 | 1.0000 | 1.0000 | 4 |
| thankyou | 2 | 1.0000 | 1.0000 | 1.0000 | 2 |

Confusion matrix: rows=true, columns=predicted; label order: fuck off, hello, help, namaste, ok, thankyou

```text
[2, 0, 0, 0, 0, 0]
[0, 5, 1, 1, 0, 0]
[0, 1, 2, 0, 0, 0]
[0, 0, 0, 3, 0, 0]
[0, 0, 0, 0, 4, 0]
[0, 0, 0, 0, 0, 2]
```

## Errors, uncertainty and practical interpretation

Candidate misses: hello → help (source row 7), hello → namaste (row 39), help → hello (row 61). Candidate hello recall is 5/7 and help recall is 2/3. Legacy subset misses help → hello and thankyou → namaste. Correct outcomes on classes with only 2–4 test samples do not establish reliable recognition.

Candidate minus legacy subset accuracy: -4.76 percentage points. Descriptive paired-bootstrap 95% interval: [-23.81, 9.52] percentage points; exact McNemar p=1.000. Candidate-only correct: 1; legacy-only correct: 2. Candidate macro F1 differs by 0.0060.

Neither statistically credible nor practically reliable improvement is established. Bootstrap/McNemar are descriptive only: small correlated observations and legacy training overlap invalidate strong generalization claims. No training-set score is offered as real-world accuracy.

## Confidence and runtime incompatibility warning

Legacy subset rejection at the existing diagnostic 0.80 gate: 0.3333; candidate rejection: 1.0000. Zero candidate test observations meet that gate. Threshold was not tuned on the final test set.

SVC predict() and probability argmax disagree on 4 test observations. Metrics above use predict(). The current production Flask implementation uses probability argmax, so these SVM results are NOT a drop-in API behaviour guarantee. Bundle records classifier/hyperparameters; deployment would require an explicit decision rule and independent calibration. Existing production system has not been changed.

## Artifacts and reproducibility

`models/`: candidate model, paired encoder, feature configuration, checksum manifest, dependency versions, training timestamp, validation/test metrics and dataset fingerprint. Load only trusted local bundles; hashes detect accidental mismatches, not malicious pickle payloads.

`configs/`: all candidate hyperparameters and exact sample-ID/group splits. `metrics/`: validation results, baseline/all and paired subset metrics, candidate test metrics, confusion CSVs, per-sample predictions/probabilities and comparison uncertainty. `plots/`: confusion matrices and validation comparison.

Metrics/splits/predictions are reproducible with the same input hashes, seed and recorded dependencies. Training timestamp differs on a rerun. Existing experiment folders cannot be overwritten.

```sh
python3 -B run_stage_d.py --run-name stage-d-reproduction-v1
python3 -B report_stage_d.py --run-name stage-d-reproduction-v1
python3 -B -m unittest discover -s tests -v
```

A new run uses the same fixed held-out partition. Repeating it verifies reproducibility, not additional independent evidence. Future model development must reserve fresh test participants after this test has been inspected.

## Files added and test evidence

Added code: `signsetu_ml/experiment.py`, `run_stage_d.py`, `report_stage_d.py`, `tests/test_experiment.py`. Added outputs: `experiments/stage-d-v1/` and `reports/stage-d-v1/verification.json`. No existing source file was modified in Stage D.

Exact executed regression/reproducibility test counts and protected before/after hashes are in `reports/stage-d-v1/verification.json`. Tests cover schema/encoder integrity, training determinism, split/group separation, test-data exclusion during selection, bundle checksum/schema rejection, metrics, invalid/missing data and existing-artifact protection.

## Remaining work and promotion

More genuine participant-separated sessions and substantially more samples for rare classes are necessary. Add a separately reviewed unknown-gesture/no-hand evaluation corpus; verify static versus dynamic semantics. Do not fabricate metadata or sequences. No webcam data, live latency or recognition reliability was measured here. No independent-user accuracy exists for this experiment.

**Promotion is not justified. The original model remains active. Stage E is not started.**
