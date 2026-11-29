# SignSetu – Stage I.3: Safe Local Commit Execution Report

**Execution Timestamp**: 2026-11-29T11:53:30+05:30  
**Status**: **LOCAL COMMITS EXECUTED SUCCESSFULLY** (Zero Push Policy Enforced)

---

## 1. Executive Summary

In accordance with Stage I.2 recommendations and Stage I.3 safety requirements, safe local commits have been created on the `integration/stage-i1-prep` branch of both repositories.

1. **Frontend Repository (`signsetu-final`)**:
   - **Commit Hash**: `73c67778d5ad72c189b74eb8acfa4e610d4da30a` (short: `73c6777`)
   - **Commit Message**: `feat(frontend): integrate live webcam detection, speech, and deployment configuration`
   - **Files Committed**: 74 files (11,199 insertions, 96 deletions)
   - **Working Tree**: Clean.
2. **Machine Learning / Dataset Repository (`signsetu-dataset`)**:
   - **Commit Hash**: `f52cfade717f3ea76d13922956823a4adc82f691` (short: `f52cfad`)
   - **Commit Message**: `feat(ml): integrate dataset pipeline, modular inference, team collection, and production backend`
   - **Files Committed**: 85 files (17,642 insertions, 285 deletions)
   - **Working Tree**: `.gitignore` unstaged (blocker preserved), `.agent/` untracked.

Neither commit has been pushed to GitHub. Baseline branches (`main` and `master`) remain completely untouched.

---

## 2. Production Artifact Integrity

All production model, encoder, and dataset files were re-verified post-commit using SHA-256:

| Artifact | SHA-256 Hash | Post-Commit Status |
| :--- | :--- | :--- |
| `sign_model.pkl` | `3c4a52990ae8e981da5a1ddddacad32f76ae9b9b16d1c3347a9257121007874f` | **Verified Unchanged** |
| `label_encoder.pkl` | `e91cadad148ff2a9ded41e2586c2fadebdf90db6d53836a2261cfb2cc1257e9b` | **Verified Unchanged** |
| `sign_data.csv` | `7831d10cde966422e1fe3032885f0697b779a3b9bed5f730addde324051e3215` | **Verified Unchanged** |
| `data/clean/legacy-v1/samples.csv` | `f5e55f85375b8a1c1951eeb150678affa45665f52adc734be913b8075d580c3e` | **Verified Unchanged** |

---

## 3. Resolution of the `.gitignore` Blocker

- **Problem Identified**: The working tree copy of `/Users/ayushtiwari/signsetu_dataset/signsetu-dataset/.gitignore` contains raw Git merge conflict markers on lines 1–15 originating from upstream merge commit `ceee8e9`:
  ```
  <<<<<<< HEAD
  venv/
  __pycache__/
  *.pyc
  .DS_Store
  dataset/
  =======
  # ignore trained models
  *.pkl

  # python cache
  __pycache__/
  *.pyc

  # mac junk
  .DS_Store

  >>>>>>> 6133098d9a7bae93a82d5088ab7fd798e4528b22
  ```
- **Action Taken**: Under Step 2 instructions ("*If safe resolution is unclear, exclude .gitignore from this commit and report the blocker separately. Never stage a file with unresolved Git conflict markers.*"), `.gitignore` was **explicitly excluded from commit `f52cfad`**.
- **Result**: No raw conflict markers were introduced into git history. The file remains modified in the local working tree awaiting explicit user merge conflict resolution.

---

## 4. Exact Committed Files Breakdown

### A. Frontend Repository (`signsetu-final` — Commit `73c6777`)
- **Root Documentation & Config**:
  - `README.md`
  - `.env.example`
  - `backend/.env.example`
- **Deployment Templates**:
  - `deployment/README.md`
  - `deployment/nginx.conf.example`
- **Detection & Client Infrastructure**:
  - `src/detection/api.js`
  - `src/detection/controller.js`
  - `src/detection/useLiveDetection.js`
- **User Views Modified**:
  - `src/pages/LiveDetection.jsx`
  - `src/pages/Login.jsx`
- **Test Suites & Verification**:
  - `tests/backend-contract.test.mjs`
  - `tests/backend_contract.py`
  - `tests/browser-detection.mjs`
  - `tests/browser-stage-h-mocked.mjs`
  - `tests/capture-diagnostic-h1.mjs`
  - `tests/detection.test.mjs`
  - `tests/diagnose-frame-h1.py`
  - `tests/http-stage-h.py`
  - `tests/live-integration-g1.mjs`
  - `tests/live-stage-h.mjs`
  - `tests/pipeline-h1.py`
  - `tests/profile-stage-h.py`
  - `tests/speech-stage-h.mjs`
  - `tests/validation-stage-h.test.mjs`
  - `tests/warmup-g1.test.mjs`
  - `verify_stage_g.py`
  - `verify_stage_h.py`
- **Verification Reports**:
  - `reports/readme-v1/README_AUDIT_REPORT.md`
  - `reports/stage-g-v1/*` (12 files)
  - `reports/stage-g1-v1/*` (10 files)
  - `reports/stage-h-v1/*` (10 files)
  - `reports/stage-h1-v1/*` (5 files)
  - `reports/stage-j-v1/*` (7 files)
  - `reports/stage-i1-v1/*` (2 files)
  - `reports/stage-i2-v1/*` (2 files)

### B. ML & Dataset Repository (`signsetu-dataset` — Commit `f52cfad`)
- **Root Documentation & Config**:
  - `README.md`
  - `.env.example`
  - `COLLECTION_STAGE_C.md`
  - `DATASET_SCHEMA.md`
  - `TEAM_DATA_COLLECTION_GUIDE.md`
  - `TEAM_TRAINING_GUIDE.md`
  - `requirements-team.txt`
  - `config/team_labels.json`
- **Clean Baseline & Quarantined Data**:
  - `data/clean/legacy-v1/quarantine.json`
  - `data/clean/legacy-v1/samples.csv`
  - `data/clean/legacy-v1/validation_report.json`
- **Core ML Package (`signsetu_ml/`)**:
  - `signsetu_ml/__init__.py`
  - `signsetu_ml/api.py`
  - `signsetu_ml/collection.py`
  - `signsetu_ml/dataset.py`
  - `signsetu_ml/experiment.py`
  - `signsetu_ml/features.py`
  - `signsetu_ml/image_input.py`
  - `signsetu_ml/inference.py`
  - `signsetu_ml/quality.py`
  - `signsetu_ml/schema.py`
  - `signsetu_ml/sessions.py`
  - `signsetu_ml/stability.py`
  - `signsetu_ml/team.py`
- **Server & CLI Infrastructure**:
  - `app.py`
  - `collect_data.py`
  - `train_sign_model.py`
  - `team_data.py`
  - `production_wsgi.py`
  - `gunicorn.conf.py`
  - `run_stage_d.py`
  - `report_stage_d.py`
  - `validate_collection.py`
  - `validate_dataset.py`
  - `verify_stage_e.py`
  - `verify_stage_f.py`
- **Experiments (`experiments/stage-d-v1/`)**:
  - `configs/splits.json`, `configs/training.json`
  - `metrics/*.json`, `metrics/*.csv` (8 metric files)
  - `models/features.json`, `models/manifest.json` (Note: `*.pkl` binaries excluded)
  - `plots/confusion_matrices.png`, `plots/validation_macro_f1.png`
  - `reports/STAGE_D_REPORT.md`, `reports/limitations.json`, `reports/summary.json`
- **Test Suites (`tests/`)**:
  - `tests/test_collection.py`
  - `tests/test_dataset.py`
  - `tests/test_experiment.py`
  - `tests/test_inference.py`
  - `tests/test_production.py`
  - `tests/test_stability.py`
  - `tests/test_team.py`
- **Verification Reports**:
  - `reports/readme-v1/README_AUDIT_REPORT.md`
  - `reports/stage_b_verification.json`
  - `reports/stage-c-v1/*` (2 files)
  - `reports/stage-d-v1/*` (1 file)
  - `reports/stage-e-v1/*` (3 files)
  - `reports/stage-f-v1/*` (3 files)
  - `reports/stage-i-v1/*` (9 files)
  - `reports/stage-i1-v1/*` (2 files)
  - `reports/stage-i2-v1/*` (2 files)

---

## 5. Excluded Files & Rationale

1. **`signsetu-dataset/.gitignore`**: Excluded due to raw merge conflict markers on lines 1–15 from upstream commit `ceee8e9`. Must be resolved cleanly in a separate commit once the team confirms the desired rule resolution.
2. **`experiments/stage-d-v1/models/*.pkl`**: Candidate model weights excluded to prevent committing unpromoted experimental binary weights into git history.
3. **`node_modules/`, `dist/`, `.venv*/`, `__pycache__/`, `.pytest_cache/`**: Standard package dependencies and build/execution caches.
4. **`.agent/`**: Local developer IDE instructions and workflow files.
5. **`/data/collected/team/`, `/data/team-combined/`, `/experiments/team/`**: Local contributor capture working copies and candidate model output directories.

---

## 6. Baseline Verification

Both repository baseline branches were re-checked via `git rev-parse`:
- `signsetu-final` `main`: `64eb250135d3b68d236671098142986e9e5da341` (**Identical to origin/main**)
- `signsetu-dataset` `master`: `ceee8e9336b8b7a9e7951b46c0fd527c0fe9116c` (**Identical to origin/master**)

Neither baseline branch was touched, rebased, or checked out during commit creation.

---

## 7. Next Steps & Approval Gates

- **Local Commits Complete**: All changes are safely committed to local `integration/stage-i1-prep` branches.
- **GitHub Push**: **STOPPED**. Zero remote operations have been executed. Awaiting your explicit instruction or PR workflow preference.
