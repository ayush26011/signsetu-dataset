# Stage I — Collaborative collection and model training

## Outcome
Software workflow implemented and verified. No actual team samples collected, no production model trained/replaced, no deployment or running-server restart. Physical collection in the new environment remains unverified; no candidate is declared production-ready.

## Inspection and architecture
Reused Stage C CollectorSession, canonical features, metadata validation, sampling, duplicate/quality checks and exclusive session storage. Added optional named sessions and per-label accepted-sample targets to the existing collector; old arguments/defaults remain supported. No duplicate webcam implementation. Reused Stage D candidate grid, group splitter, selection, evaluation and bundle loader/saver. Existing Flask, React, Stage D artifacts and original data are unchanged.

Actual saved production model is RF **300 trees**, not the request's 400; 42 features, original six-class encoder and threshold 0.80 are unchanged. Team registry starts with hello/namaste/help/ok; two excluded labels remain in the original production model but are not team-verified. New labels use reviewed `additional_labels` configuration. All enabled labels must be represented before training.

## Workflow
`team_data.py` supplies collect, inspect, export, validate, combine, train, evaluate and versions. Contribution directories preserve participant/session/timestamp/handedness/conditions/schema, features, per-record validation, quality reports, label registry and checksums. Immutable directory creation prevents overwrites. Exports refuse malformed records; merge reports every parsed row and rejected contribution, including missing manifests. Unparseable files get explicit file-level errors. Original contributions remain unchanged. Exact/near duplicate geometry is reported and excluded deterministically; cross-label cases require human review.

Combined datasets have deterministic CSV/report/manifest bytes. Training only accepts validated combined packages. At least five known real participants and full class coverage are required; no legacy unknown identities or random-row fallback. Connected near-geometry groups prevent duplicate leakage. Candidate selection uses validation only, then train+validation refit and untouched test evaluation. Comparison uses identical test IDs and a shared label union for macro-F1. Legacy training participant membership remains unknown, so independent baseline generalization and superiority remain inconclusive.

Versioned candidate artifacts live under `experiments/team/<version>/`, separate from production. They include model+encoder+feature manifest, dataset fingerprints, split identities, seed/hyperparameters, creation time, metrics and explicit NOT_PROMOTED status. Re-evaluation checks the frozen dataset and split and does not retrain. No promotion command exists; approval and live testing are required separately. Pickle artifacts must come from trusted maintainers.

## Files
Modified only `.gitignore`, `collect_data.py`, `signsetu_ml/collection.py` relative to the verified Stage I snapshot. Added `config/team_labels.json`, `signsetu_ml/team.py`, `team_data.py`, `tests/test_team.py`, `requirements-team.txt`, `TEAM_DATA_COLLECTION_GUIDE.md`, `TEAM_TRAINING_GUIDE.md`, and this report directory. Existing pre-stage user changes were preserved. `.gitignore` additions protect team environments/local captures/generated outputs; pre-existing conflict markers were not silently rewritten.

## Tests and setup
- 119 backend/pipeline tests passed, including Stage B/C/D/E/F/J regressions and 23 Stage I tests; zero failed/skipped.
- 29 frontend software regression tests passed; no frontend edits.
- Fresh isolated Python 3.9 environment installed requirements-team.txt and passed pip check; 23 team tests passed there too.
- Full CLI inspect/export/validate/combine/train/evaluate/versions workflow executed on temporary synthetic software fixtures; collector delegation mocked. Fixture training metrics are not real-world accuracy and are not retained as candidate results.
- Existing 94 legacy rows are all rejected for team training due to missing required metadata and/or excluded labels. No row relabelled, fabricated or changed. These remain valid legacy historical data, not known-participant team data.
- Python 3.11 venv creation failed because this machine's separate interpreter lacked encodings at runtime. Existing interpreter was not modified.
- Native MediaPipe in the fresh Python 3.9 environment initialized GL/TFLite but did not finish a blank-frame smoke test within approximately 80 seconds. Only that test process was terminated. This is unresolved, not a passed webcam check. No camera opened and no images saved.

The separate desktop dependency profile uses GUI opencv-contrib-python at the same 4.12.0.88 version, satisfying MediaPipe without installing multiple cv2 providers. Existing backend requirements/environment are unchanged. Fresh environment freeze and setup/test logs are included. Windows/Linux/other desktop installations and real camera controls still need machine-specific validation.

## Git and promotion readiness
Do not push directly to main or use git add .: existing Stage C/D/E modules and other earlier-stage artifacts are still untracked. A Stage I-only commit without its prerequisite modules would not be self-contained. Prepare a reviewed feature/integration branch, inspect earlier changes, and open a PR to development. Teammates should commit only their validated contribution directory on individual data branches. Guides document exact commands, storage/LFS policy, participant consent and explicit promotion review. No Git branches/commits/pushes were performed.

## Preservation and remaining work
Backup manifest and before/after hashes are in verification.json. All originals except the three explicitly modified files match the snapshot, including model, encoder, original/clean dataset and earlier experiments. Running Flask PID 61709 and Vite PID 27581 were untouched. Main remaining blockers are real participant data, fresh-environment native camera validation, authenticated/trusted provenance review and real candidate evaluation. No collection targets or software-fixture scores are represented as collected data or recognition accuracy.

Stage I stops here. Refer to TEAM_DATA_COLLECTION_GUIDE.md for collection/save/export/push instructions and TEAM_TRAINING_GUIDE.md for merge, retraining, evaluation and approval procedure.
