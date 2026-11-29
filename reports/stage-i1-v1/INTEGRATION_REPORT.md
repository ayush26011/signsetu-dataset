# SignSetu – Stage I.1: Complete Repository Integration Preparation Report

## 1. Overview & Status
- **Stage**: I.1 (Integration Preparation)
- **Status**: Self-contained integration branch created and verified on both project repositories.
- **Push / Merge Policy**: Strict zero-push restriction observed. No branches have been pushed to GitHub; no merge into `main` or `master` has occurred. Awaiting explicit user review and approval.
- **Safety Assessment**: **SAFE FOR REVIEW**. All production model hashes, datasets, and encoders remain unaltered. All unit and integration regressions pass (119 Python ML tests, 29 Node frontend tests, Vite production build successful).

---

## 2. Repository Worktree & Baseline State

### A. Frontend Repository (`signsetu-final`)
- **Location**: `/Users/ayushtiwari/signsetufrontend/signsetu-final`
- **Origin Remote**: `https://github.com/ayush26011/signsetu-final.git`
- **Baseline Branch**: `main` (commit `64eb250`)
- **Integration Branch Created**: `integration/stage-i1-prep`
- **Tracked User Modifications Preserved**:
  - `src/pages/LiveDetection.jsx`: Integrated with `useLiveDetection` hook, UI camera switch, speech, clear, status displays.
  - `src/pages/Login.jsx`: Configured with `AUTH_API_BASE` (`VITE_AUTH_API_URL` with fallback to `http://localhost:5001`).
- **Untracked Directories & Files**:
  - `src/detection/` (`api.js`, `controller.js`, `useLiveDetection.js`)
  - `deployment/` (`README.md`, `nginx.conf.example`)
  - `.env.example`, `backend/.env.example`
  - `tests/` (`detection.test.mjs`, `backend-contract.test.mjs`, etc.)
  - `verify_stage_g.py`, `verify_stage_h.py`
  - `reports/` (`stage-g-v1`, `stage-g1-v1`, `stage-h-v1`, `stage-h1-v1`, `stage-j-v1`, `stage-i1-v1`)

### B. Machine Learning & Backend Repository (`signsetu-dataset`)
- **Location**: `/Users/ayushtiwari/signsetu_dataset/signsetu-dataset`
- **Origin Remote**: `https://github.com/ayush26011/signsetu-dataset.git`
- **Baseline Branch**: `master` (commit `ceee8e9`)
- **Integration Branch Created**: `integration/stage-i1-prep`
- **Tracked User Modifications Preserved**:
  - `.gitignore`: Stage I/J ignore rules appended; pre-existing merge conflict markers preserved intact.
  - `app.py`: Production inference service and uploaded frame processor registered alongside legacy dev routes.
  - `collect_data.py`: CLI collection with quality validation, session manifests, and team target configurations.
  - `train_sign_model.py`: Strict schema ingestion with `--validate-only` and protected model paths.
- **Untracked Directories & Files**:
  - `signsetu_ml/` (Core ML package: `api.py`, `collection.py`, `dataset.py`, `experiment.py`, `features.py`, `image_input.py`, `inference.py`, `quality.py`, `schema.py`, `stability.py`, `team.py`)
  - `config/` (`team_labels.json`)
  - `data/clean/legacy-v1/` (`samples.csv`, `quarantine.json`, `validation_report.json`)
  - `experiments/stage-d-v1/` (`configs/`, `metrics/`, `plots/`, `reports/`, model manifests)
  - `team_data.py`, `run_stage_d.py`, `report_stage_d.py`, `validate_collection.py`, `validate_dataset.py`, `verify_stage_e.py`, `verify_stage_f.py`, `production_wsgi.py`, `gunicorn.conf.py`
  - `COLLECTION_STAGE_C.md`, `DATASET_SCHEMA.md`, `TEAM_DATA_COLLECTION_GUIDE.md`, `TEAM_TRAINING_GUIDE.md`
  - `requirements-team.txt`, `.env.example`
  - `tests/` (`test_dataset.py`, `test_collection.py`, `test_experiment.py`, `test_inference.py`, `test_stability.py`, `test_team.py`, `test_production.py`)
  - `reports/` (`stage_b_verification.json`, `stage-c-v1`, `stage-d-v1`, `stage-e-v1`, `stage-f-v1`, `stage-i-v1`, `stage-i1-v1`)

---

## 3. Dependency Mapping Between Modules

```mermaid
flowchart TD
    subgraph Frontend ["Frontend (signsetu-final)"]
        UI["LiveDetection.jsx / Login.jsx"] --> Hook["useLiveDetection.js"]
        Hook --> Ctrl["controller.js (Frame Bounding & Throttle)"]
        Ctrl --> APIClient["api.js (REST Client)"]
    end

    subgraph BackendGateway ["WSGI Gateway"]
        APIClient -->|HTTP multipart /predict| WSGI["production_wsgi.py (Gunicorn / CORS)"]
        WSGI --> AppRoutes["signsetu_ml/api.py"]
    end

    subgraph MLArchitecture ["signsetu_ml Architecture"]
        AppRoutes --> ImgProc["image_input.py (Base64/JPEG Decode & MediaPipe Hands)"]
        ImgProc --> Feat["features.py (Canonical 42 Wrist-Relative Landmarks)"]
        Feat --> Inf["inference.py (InferenceService)"]
        Inf --> ProdModel["sign_model.pkl (RF 300 trees, 42 feats, 0.80 thresh)"]
        Inf --> ProdEnc["label_encoder.pkl (6 classes)"]
        Inf --> Stab["stability.py (StabilityEngine - Latch & Cooldown)"]
    end

    subgraph TeamPipeline ["Team Workflow & Experiment Modules"]
        TeamData["team_data.py"] --> TeamPkg["signsetu_ml/team.py"]
        CollectData["collect_data.py"] --> CollPkg["signsetu_ml/collection.py"]
        CollPkg --> QualPkg["signsetu_ml/quality.py"]
        QualPkg --> Feat
        TrainPipe["train_sign_model.py / run_stage_d.py"] --> ExpPkg["signsetu_ml/experiment.py"]
        ExpPkg --> Feat
    end
```

### Module Verification
- **Frontend Live Camera**: `src/pages/LiveDetection.jsx` relies on `src/detection/useLiveDetection.js`, `controller.js`, `api.js`.
- **Backend Detection Contract**: Satisfied by `signsetu_ml.api`, `signsetu_ml.image_input`, `signsetu_ml.inference`, `signsetu_ml.stability`.
- **Collector & Quality Assurance**: Satisfied by `collect_data.py`, `validate_collection.py`, `signsetu_ml.collection`, `signsetu_ml.quality`.
- **Training & Experiment Pipeline**: Satisfied by `train_sign_model.py`, `run_stage_d.py`, `signsetu_ml.dataset`, `signsetu_ml.experiment`.
- **Collaborative Team Pipeline**: Satisfied by `team_data.py`, `config/team_labels.json`, `signsetu_ml.team`, `requirements-team.txt`.

All required files across Stages B through J are present; **no missing dependencies** were found.

---

## 4. Production Artifact Hashes & Specifications

| Artifact | Location | SHA-256 Hash | Status |
| :--- | :--- | :--- | :--- |
| **Model** | `sign_model.pkl` | `3c4a52990ae8e981da5a1ddddacad32f76ae9b9b16d1c3347a9257121007874f` | Verified Unchanged |
| **Encoder** | `label_encoder.pkl` | `e91cadad148ff2a9ded41e2586c2fadebdf90db6d53836a2261cfb2cc1257e9b` | Verified Unchanged |
| **Original Dataset** | `sign_data.csv` | `7831d10cde966422e1fe3032885f0697b779a3b9bed5f730addde324051e3215` | Verified Unchanged |
| **Clean Dataset** | `data/clean/legacy-v1/samples.csv` | `f5e55f85375b8a1c1951eeb150678affa45665f52adc734be913b8075d580c3e` | Verified Unchanged |

### Model Architecture Verification
- **Type**: `RandomForestClassifier` (300 estimators, random_state=42)
- **Features**: 42 coordinates (21 hand landmarks, x/y normalized relative to wrist `landmark[0]`, schema: `signsetu.landmarks.xy-wrist.v1`)
- **Confidence Gate**: $\ge 0.80$
- **Encoded Classes (6)**: `good morning`, `hello`, `help`, `namaste`, `ok`, `thank you`
- **Runtime Accepted Set (4)**: `hello`, `namaste`, `help`, `ok`

---

## 5. Review of `.gitignore` and Secret Scan

1. **Conflict Markers in ML `.gitignore`**:
   - The ML repository's `.gitignore` contains pre-existing conflict markers on lines 1-15 originating from upstream merge commit `ceee8e9` (`<<<<<<< HEAD ... >>>>>>> 6133098d...`).
   - As instructed, these lines were **not silently rewritten**.
   - Safety rules were cleanly appended to exclude `.env`, `.env.*`, `/.venv-team/`, `/data/collected/team/`, `/data/team-combined/`, `/experiments/team/`, `.pytest_cache/`, `*.tmp`.
2. **Secrets & Credentials**:
   - Zero `.env` or `.env.local` secret files are tracked or present in working directories.
   - Only `.env.example` placeholder files are present in the repos (`.env.example` in frontend, `backend/.env.example` in auth, `.env.example` in ML repo).
   - Zero SSL/TLS private keys (`*.key`, `*.pem`) or webcam video/image captures are committed or staged.
3. **Caches and Environments**:
   - `node_modules/`, `dist/`, `.venv/`, `.venv-team/`, `__pycache__/`, `.pytest_cache/` are all verified ignored.

---

## 6. Regression Test Results

1. **Python ML & Pipeline Tests**:
   - **Command**: `python3 -m unittest discover -s tests -p "test_*.py"` (in `signsetu-dataset`)
   - **Result**: **119 tests passed**, 0 failed, 0 skipped.
   - **Coverage**: Dataset validation (Stage B), collection & quality (Stage C), experiment reproducibility & selection (Stage D), inference & sessions API (Stage E), stability engine & latching (Stage F), team collaborative workflow (Stage I), production WSGI & CORS (Stage J).
2. **Frontend Node Tests**:
   - **Command**: `node --test tests/detection.test.mjs tests/backend-contract.test.mjs tests/warmup-g1.test.mjs tests/validation-stage-h.test.mjs`
   - **Result**: **29 tests passed**, 0 failed, 0 skipped.
   - **Coverage**: Real mock Flask contract validation, camera acquisition & teardown, stability speech deduplication, sentence clear/reset, timeout handling.
3. **Frontend Production Build**:
   - **Command**: `npm run build`
   - **Result**: **Passed** (`vite build` completed in 1.77s; all assets bundled cleanly into `dist/`).

---

## 7. Proposed Commit File List & Exclusions

### A. Frontend Repository Proposed Inclusions
- `.env.example`
- `backend/.env.example`
- `deployment/README.md`
- `deployment/nginx.conf.example`
- `src/detection/api.js`
- `src/detection/controller.js`
- `src/detection/useLiveDetection.js`
- `src/pages/LiveDetection.jsx`
- `src/pages/Login.jsx`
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
- `reports/stage-g-v1/*`
- `reports/stage-g1-v1/*`
- `reports/stage-h-v1/*`
- `reports/stage-h1-v1/*`
- `reports/stage-j-v1/*`
- `reports/stage-i1-v1/INTEGRATION_REPORT.md`
- `reports/stage-i1-v1/verification.json`

### B. Machine Learning Repository Proposed Inclusions
- `.gitignore`
- `.env.example`
- `COLLECTION_STAGE_C.md`
- `DATASET_SCHEMA.md`
- `TEAM_DATA_COLLECTION_GUIDE.md`
- `TEAM_TRAINING_GUIDE.md`
- `app.py`
- `collect_data.py`
- `config/team_labels.json`
- `data/clean/legacy-v1/quarantine.json`
- `data/clean/legacy-v1/samples.csv`
- `data/clean/legacy-v1/validation_report.json`
- `experiments/stage-d-v1/configs/splits.json`
- `experiments/stage-d-v1/configs/training.json`
- `experiments/stage-d-v1/metrics/baseline_all_overlap_unknown.json`
- `experiments/stage-d-v1/metrics/baseline_all_overlap_unknown_confusion.csv`
- `experiments/stage-d-v1/metrics/baseline_test_overlap_unknown.json`
- `experiments/stage-d-v1/metrics/baseline_test_overlap_unknown_confusion.csv`
- `experiments/stage-d-v1/metrics/candidate_test_held_out.json`
- `experiments/stage-d-v1/metrics/candidate_test_held_out_confusion.csv`
- `experiments/stage-d-v1/metrics/comparison.json`
- `experiments/stage-d-v1/metrics/validation_selection.json`
- `experiments/stage-d-v1/models/features.json`
- `experiments/stage-d-v1/models/manifest.json`
- `experiments/stage-d-v1/plots/confusion_matrices.png`
- `experiments/stage-d-v1/plots/validation_macro_f1.png`
- `experiments/stage-d-v1/reports/STAGE_D_REPORT.md`
- `experiments/stage-d-v1/reports/limitations.json`
- `experiments/stage-d-v1/reports/summary.json`
- `gunicorn.conf.py`
- `production_wsgi.py`
- `report_stage_d.py`
- `requirements-team.txt`
- `run_stage_d.py`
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
- `signsetu_ml/stability.py`
- `signsetu_ml/team.py`
- `team_data.py`
- `tests/test_collection.py`
- `tests/test_dataset.py`
- `tests/test_experiment.py`
- `tests/test_inference.py`
- `tests/test_production.py`
- `tests/test_stability.py`
- `tests/test_team.py`
- `train_sign_model.py`
- `validate_collection.py`
- `validate_dataset.py`
- `verify_stage_e.py`
- `verify_stage_f.py`
- `reports/stage_b_verification.json`
- `reports/stage-c-v1/*`
- `reports/stage-d-v1/*`
- `reports/stage-e-v1/*`
- `reports/stage-f-v1/*`
- `reports/stage-i-v1/*`
- `reports/stage-i1-v1/INTEGRATION_REPORT.md`
- `reports/stage-i1-v1/verification.json`

### Excluded Files and Rationale
1. `.agent/` in ML repo: Local developer IDE workflow files, excluded to prevent workspace pollutions.
2. `experiments/stage-d-v1/models/*.pkl`: Candidate model weights, excluded by `.gitignore` (`*.pkl`) to keep repository clean of unpromoted binaries.
3. `/data/collected/team/`, `/data/team-combined/`, `/experiments/team/`: Local team captures and generated experimental candidates, explicitly ignored by `.gitignore`.
4. `node_modules/`, `dist/`: Temporary and package build artifacts.
5. `.DS_Store`, `__pycache__/`, `.pytest_cache/`: Temporary OS and execution caches.

---

## 8. Conclusion
The integration branches `integration/stage-i1-prep` are prepared, completely self-contained, fully regression-tested, and safe for review. No git commits or pushes have been performed.
