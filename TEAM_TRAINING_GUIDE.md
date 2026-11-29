# Central team training and evaluation

Use the isolated environment in TEAM_DATA_COLLECTION_GUIDE.md, from the active ML repository. Stop if `pip check` or software regression tests fail. Real team samples are NOT collected automatically. Do not use synthetic test fixtures as training contributions.

## Maintainer commands

After reviewed contribution PRs reach `development`:

```sh
python team_data.py combine --version team-v1
python team_data.py validate data/team-combined/team-v1
python team_data.py train --dataset data/team-combined/team-v1 --version candidate-v1 --seed 42
python team_data.py evaluate --dataset data/team-combined/team-v1 --version candidate-v1
python team_data.py versions
```

All version directories must be new. Re-run with `team-v2`/`candidate-v2` after changed inputs. `evaluate` reuses the original held-out sample IDs and verifies dataset/model/schema/encoder/split hashes. It never refits or picks another candidate. Only load locally trusted model bundles: pickle loading can execute code; hashes do not establish trust.

`combine` discovers `data/contributions/*/*/` directories in sorted order, verifies checksums, registry, schema, identities and records. A contribution failing integrity is quarantined logically (excluded from output, original retained). `validation.json` accounts for accepted/rejected logical records with source, row, sample ID and reason. Malformed quoting/encoding is a file-level rejection because reliable record boundaries cannot be inferred. Exact/near duplicates (RMS <= 0.008) keep the first accepted geometry; rejected records, including cross-label conflicts, stay in the report/source. Resolve cross-label ambiguity by human review, never automatic relabelling. Directories lacking a manifest are explicitly reported as rejected/incomplete contributions. Inspect the summary before training, including rejected sources and per-label/per-participant counts. Empty merged outputs cannot validate or train.

Combined CSV bytes, reports and manifests are deterministic for unchanged contribution paths/bytes/registry. Timestamps for real collection and trained model creation are actual timestamps; byte-identical model manifests are not claimed across runs. Sorted merge is quadratic in sample count for geometry comparisons, appropriate for the initial small team; profile before very large imports.

## Split and selection

At least five **real distinct participants**, with enough enabled-class coverage across groups, are required by the reused Stage D outer-five/inner-four grouped split. Five is only a technical minimum, not a guarantee of representative evaluation. Collect more people/sessions if a class-covered split cannot be formed. Never assign fake participant IDs or split one person's recordings among different identities to satisfy this check.

Stage D connected groups bind all samples of a participant and near-duplicate geometry. Session codes are namespaced by participant so two people's `day01` sessions do not become one identity accidentally. Training, validation and test groups are disjoint. Label coverage is checked before model selection; all enabled registry classes must be present. Missing participant metadata, including all legacy records marked unknown, is rejected rather than inferred. Original six-class data and model remain untouched. Candidate scope defaults to the four accepted labels; exclusions are explicitly recorded in candidate metadata.

Candidates reuse Stage D: RF100, balanced RF300, ExtraTrees200 variants and RBF SVM C1/C10, all seed 42 with exact canonical feature ordering and no second normalization. Validation macro-F1, recall, accuracy and fixed lexical tie-break select the winner. The selected configuration fits train+validation, then the final test is evaluated once. Do not repeatedly tune configurations after seeing the same test results. A new experiment should use a reviewed evaluation protocol and fresh independent holdout when iteration could leak information.

## Output

`experiments/team/candidate-v1/` contains:

- `config.json`: seed, selected parameters, dataset hashes, feature schema.
- `splits.json`: sample IDs, participant/session identities and partitions.
- `metrics.json`: selection metrics, per-class precision/recall/F1, accuracy, macro metrics, confusion matrices, probabilities/rejection diagnostics and baseline comparison.
- `models/candidate_model.pkl`, `candidate_label_encoder.pkl`, `features.json`, `manifest.json`: matched versioned bundle, dependencies, creation time, label mapping, dataset/configuration and evaluation metadata.

Reproducibility requires identical data/configuration/dependency versions. All six production labels remain in the production RF; source inspection found **300 trees**, not 400. Production remains at threshold 0.80.

The production model is evaluated on exactly the same held-out team samples. Comparison macro-F1 uses the union of actual/candidate/production labels to avoid different averaging denominators. Full candidate confusion matrix uses its registered labels; baseline matrix includes the union, so extra/out-of-scope predictions remain visible as errors. New labels are unsupported by the baseline and must be interpreted separately. Production training participant membership is unknown; a fair identical-input comparison is **not proof of independent-user generalization for the legacy model**. No statistical or practical superiority is claimed automatically. Candidate confidence diagnostics inherit Stage D's `predict` vs `predict_proba` distinction for SVM; no candidate is automatically compatible with live promotion.

## Promotion procedure

There is no promotion command. A maintainer must inspect class errors, source integrity, participant-held-out metrics, baseline overlap risk, unknown-gesture rejection, confidence calibration and live four-label behaviour. Require separately approved model+encoder+schema deployment as one atomic version with rollback. New classes require verified sign definitions and actual data. Stable text, speech, latency, camera reliability and participant consent still need separate real-world checks. A higher training score is not a promotion criterion.

## Software checks

```sh
python -B -m unittest discover -s tests -p test_dataset.py -v
python -B -m unittest discover -s tests -p test_collection.py -v
python -B -m unittest discover -s tests -p test_experiment.py -v
python -B -m unittest discover -s tests -p test_team.py -v
```

These tests use explicitly synthetic geometry only in temporary software fixtures; no accuracy scores from these fixtures should be reported as sign recognition performance. Backend API regression tests additionally require the original backend dependencies. Original model/encoder must be present locally from trusted project distribution for comparison/protection tests; they may be ignored by Git and are never automatically downloaded.
