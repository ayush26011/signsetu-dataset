# SignSetu – Dataset & Machine Learning Repository

Welcome to the **SignSetu Dataset and Machine Learning** repository. This repository houses the core computer vision, landmark extraction, machine learning classification, and collaborative team data collection pipelines for the **SignSetu** Indian Sign Language (ISL) recognition platform.

---

## Table of Contents
1. [Project Introduction](#project-introduction)
2. [Project Features](#project-features)
3. [System Architecture](#system-architecture)
4. [Machine Learning Details](#machine-learning-details)
5. [Supported Gesture Scope](#supported-gesture-scope)
6. [Repository Structure](#repository-structure)
7. [Installation and Setup](#installation-and-setup)
8. [Team Dataset Collection — Step by Step](#team-dataset-collection--step-by-step)
9. [Dataset Validation and Combination](#dataset-validation-and-combination)
10. [Candidate Model Training and Evaluation](#candidate-model-training-and-evaluation)
11. [Testing & Regression Suite](#testing--regression-suite)
12. [Development Stages](#development-stages)
13. [Important Safety & Data Integrity Rules](#important-safety--data-integrity-rules)
14. [Known Limitations and Pending Work](#known-limitations-and-pending-work)
15. [Troubleshooting](#troubleshooting)
16. [Future Improvements](#future-improvements)
17. [Credits and License](#credits-and-license)

---

## Project Introduction

### What is SignSetu?
**SignSetu** ("Bridge of Signs") is an assistive communication technology designed to bridge the gap between the Deaf and Hard-of-Hearing community and hearing individuals. 

### What problem does it solve?
Millions of people rely on sign language as their primary mode of communication. However, most hearing individuals cannot understand sign language. Traditional communication often requires human interpreters, who may not always be available or affordable. SignSetu provides an accessible, camera-based automated tool that translates sign gestures into written text and spoken words in real time.

### Why is this project useful?
- **Zero Specialized Hardware**: Functions using everyday standard webcams and laptop cameras.
- **Privacy-First**: Operates by extracting geometric hand landmark points rather than transmitting or storing raw video or biometric facial images.
- **Lightweight Inference**: Uses landmark geometry and scikit-learn models that run efficiently on standard consumer CPUs without requiring expensive cloud GPUs.

### How does sign-language recognition work?
1. A webcam frame captures the user's hand gesture.
2. Google MediaPipe Hands detects the hand and maps 21 key anatomical landmarks (joints, palm, and fingertips).
3. These landmarks are normalized relative to the wrist point, creating a translation-invariant 42-feature vector ($X, Y$ coordinates).
4. A machine learning model (Random Forest Classifier) evaluates the features and computes probabilities across known gesture classes.
5. If the prediction passes confidence filters and temporal stability checks, the gesture is accepted, appended to a sentence, and announced via speech synthesis.

---

## Project Features

This repository implements the following capabilities, structured into verified operational modules and ongoing experimental tools:

### Implemented & Tested
- **MediaPipe Landmark Extraction**: Real-time tracking of 21 3D hand landmarks using `mediapipe.solutions.hands`.
- **Wrist-Relative Normalization**: Transforms absolute screen coordinates into a 42-feature translation-invariant coordinate vector (`signsetu.landmarks.xy-wrist.v1`).
- **Production Inference Service**: Bounded REST image ingestion with single-handed landmark processing, probability scoring, and confidence gating ($\ge 0.80$).
- **Temporal Stability & Smoothing Engine**:
  - Requires repeated high-confidence agreement across frames before declaring stability.
  - Generates monotonically increasing, unique event IDs for accepted gestures.
  - Duplicate gesture prevention and configurable re-arm cooldown.
  - Sustained neutral-state requirement before repeating the same sign.
  - Per-session state isolation with automatic TTL expiration.
- **Team Dataset Collection CLI**: Strict interactive capture tool (`collect_data.py` and `team_data.py collect`) with sample target limits, audio/visual cues, exclusive session locking, and instant validation.
- **Contribution Validation & Packaging**: Generates immutable export packages with SHA-256 manifests, schema checks, and near-duplicate geometry detection.
- **Deterministic Dataset Merging**: Tooling to combine multiple verified contributor packages into reproducible combined packages without duplicate leakage.
- **Production WSGI Gateway**: Production entrypoint (`production_wsgi.py`) with explicit CORS allowlists, origin fail-closed security, and session management.

### Experimental / Offline
- **Candidate Grid Training & Model Selection**: K-fold grouped candidate exploration (`svm_rbf_c10`, Random Forest grid) under `run_stage_d.py` and `signsetu_ml/experiment.py`.
- **Paired Diagnostic Comparison**: McNemar tests and paired bootstrap distributions comparing candidate models against baseline predictions.
- **Experimental Artifact Manifests**: Candidate models, metrics, and plots saved under versioned `experiments/` paths with explicit `NOT_PROMOTED` status.

### Pending / Not Yet Executed
- **Real Team Physical Data Collection**: The collaborative workflow code is implemented and verified, but multi-participant physical collection has not yet been conducted.
- **Production Model Replacement**: Candidate models remain unpromoted; the production model remains the verified 300-tree Random Forest baseline.

---

## System Architecture

```mermaid
flowchart TD
    subgraph DataCollectionPipeline ["Collaborative Team Data Pipeline"]
        WebcamCollector["team_data.py collect"] --> LocalSessions["data/collected/team/<participant>/<session>/"]
        LocalSessions --> ExportPkg["team_data.py export -> Contribution Package"]
        ExportPkg --> ValidatePkg["team_data.py validate"]
        ValidatePkg --> CombinePkg["team_data.py combine -> data/team-combined/<version>/"]
        CombinePkg --> SplitTrain["team_data.py train (5+ Real Participants)"]
        SplitTrain --> VersionedCandidate["experiments/team/<version>/ (NOT_PROMOTED)"]
    end

    subgraph ProductionRuntimePipeline ["Production Runtime Pipeline"]
        CameraInput["Browser / Client Frame (JPEG)"] --> WSGIGateway["production_wsgi.py (Flask / Gunicorn)"]
        WSGIGateway --> APIEndpoint["signsetu_ml.api (/predict)"]
        APIEndpoint --> ImgProcessor["signsetu_ml.image_input (Decode & Mirror)"]
        ImgProcessor --> MediaPipeHands["MediaPipe Hands (21 Landmarks)"]
        MediaPipeHands --> FeatureExtractor["signsetu_ml.features (42-Wrist Relative)"]
        FeatureExtractor --> ProductionModel["sign_model.pkl (RF 300 Trees)"]
        ProductionModel --> ConfidenceCheck{"Confidence >= 0.80?"}
        ConfidenceCheck -- Yes --> StabilityEngine["signsetu_ml.stability (StabilityEngine)"]
        ConfidenceCheck -- No --> RejectState["REJECTED_CONFIDENCE / RESET"]
        StabilityEngine --> StateUpdate{"State Transition"}
        StateUpdate -- "Awaiting Stability" --> ObservingState["OBSERVING / STABLE"]
        StateUpdate -- "Stability Confirmed" --> AcceptedEvent["ACCEPTED (Event ID + Sentence)"]
        StateUpdate -- "Cooldown Active" --> CooldownState["COOLDOWN (Latch)"]
    end
```

---

## Machine Learning Details

### 1. MediaPipe Hands
- **Model**: Google MediaPipe Hands solution.
- **Landmarks**: 21 3D landmark points per hand (wrist, thumb joints, index, middle, ring, pinky joints).
- **Detection Configuration**: Single hand tracking (`max_num_hands=1`), `min_detection_confidence=0.75`, `min_tracking_confidence=0.75`.

### 2. Feature Schema: `signsetu.landmarks.xy-wrist.v1`
- **Total Features**: 42 numeric values ($21 \text{ landmarks} \times 2 \text{ coordinates } [x, y]$).
- **Coordinate Transformation**: Every landmark $(x_i, y_i)$ is normalized relative to the wrist landmark $(x_0, y_0)$:
  $$\Delta x_i = x_i - x_0, \quad \Delta y_i = y_i - y_0 \quad \text{for } i \in [0, 20]$$
- **Invariance**: This normalization ensures that hand position within the camera frame does not alter the feature vector, making the model invariant to translation.

### 3. Production Model & Label Encoder
The production model artifacts located in the repository root have been verified:
- **Classifier**: `RandomForestClassifier` (Scikit-Learn `1.6.1`).
- **Estimators**: 300 decision trees (`n_estimators=300`, `random_state=42`).
- **Feature Count**: Exactly 42 features (`n_features_in_=42`).
- **Label Encoder**: Maps string classes to integer labels.
- **Production Artifact Hashes**:
  - `sign_model.pkl`: `3c4a52990ae8e981da5a1ddddacad32f76ae9b9b16d1c3347a9257121007874f`
  - `label_encoder.pkl`: `e91cadad148ff2a9ded41e2586c2fadebdf90db6d53836a2261cfb2cc1257e9b`
- **Confidence Gate**: $\ge 0.80$. Predictions below $0.80$ maximum class probability are rejected.

---

## Supported Gesture Scope

### 1. Verified Active Acceptance Scope
The current client integration, stability engine, and user validation accept **four core gestures**:
1. `hello`
2. `namaste`
3. `help`
4. `ok`

### 2. Excluded Legacy Labels
The original legacy model encoder contains six classes:
`['fuck off', 'hello', 'help', 'namaste', 'ok', 'thankyou']`
- `thankyou`: Excluded from the current active team collection and stability acceptance registry because of high geometric correlation with other gestures in single-frame views without temporal motion tracking.
- `fuck off`: Excluded from production usage and active team registries.

> [!IMPORTANT]
> Merely adding a label to `config/team_labels.json` or collecting samples does not automatically make it production-ready. Production support requires team collection across at least 5 real participants, split-aware validation, peer review, and explicit deployment approval.

---

## Repository Structure

```
signsetu-dataset/
├── COLLECTION_STAGE_C.md         # Stage C data collection protocol & standards
├── DATASET_SCHEMA.md             # Canonical dataset schema documentation
├── README.md                     # This documentation
├── TEAM_DATA_COLLECTION_GUIDE.md # Detailed guide for team data contributors
├── TEAM_TRAINING_GUIDE.md        # Guide for data combination, training & evaluation
├── app.py                        # Development Flask server (inference + legacy camera)
├── collect_data.py               # Interactive CLI collection tool
├── gunicorn.conf.py              # Single-worker production Gunicorn configuration
├── label_encoder.pkl             # Production label encoder (6 classes)
├── live_camera_test.py           # Legacy diagnostic live camera script
├── production_wsgi.py            # Hardened production WSGI application factory
├── report_stage_d.py             # Script generating Stage D experimental analysis
├── requirements.txt              # Production/backend Python dependencies
├── requirements-team.txt         # Desktop GUI collection/training dependencies
├── run_stage_d.py                # Script executing Stage D candidate model exploration
├── runtime.txt                   # Baseline Python runtime (python-3.9.18)
├── sign_data.csv                 # Legacy production dataset (94 rows)
├── sign_model.pkl                # Production Random Forest model (300 trees)
├── team_data.py                  # Master Stage I collaborative CLI tool
├── validate_collection.py        # Validates Stage C collection session directories
├── validate_dataset.py           # Validates CSV dataset files against canonical schema
├── verify_stage_e.py             # Verification script for Stage E modular inference
├── verify_stage_f.py             # Verification script for Stage F stability engine
├── config/
│   └── team_labels.json          # Active team collection label registry
├── data/
│   ├── clean/legacy-v1/          # Validated and quarantined legacy records
│   │   ├── quarantine.json
│   │   ├── samples.csv
│   │   └── validation_report.json
│   └── model/                    # Internal model documentation
├── experiments/
│   └── stage-d-v1/               # Stage D experiment configurations, metrics & plots
├── reports/                      # Verification reports across all development stages
│   ├── stage-c-v1/
│   ├── stage-d-v1/
│   ├── stage-e-v1/
│   ├── stage-f-v1/
│   ├── stage-i-v1/
│   ├── stage-i1-v1/
│   └── readme-v1/
├── signsetu_ml/                  # Core Python ML package
│   ├── __init__.py
│   ├── api.py                    # REST API routes (/predict, /sessions, /sentence, /clear)
│   ├── collection.py             # Session collection writer and validator
│   ├── dataset.py                # Dataset loader and schema parsing
│   ├── experiment.py             # Training splits, model grid & evaluation
│   ├── features.py               # Feature preparation and wrist normalization
│   ├── image_input.py            # Image decoding, byte boundary checks & MediaPipe bridge
│   ├── inference.py              # Model loading and inference service
│   ├── quality.py                # Geometry duplicate detection and outlier checks
│   ├── schema.py                 # Canonical feature definitions and schema constants
│   ├── stability.py              # Temporal stability engine (latching, cooldown, events)
│   └── team.py                   # Stage I contribution export, validation, merge & train
└── tests/                        # Comprehensive unit and integration test suite
    ├── test_collection.py
    ├── test_dataset.py
    ├── test_experiment.py
    ├── test_inference.py
    ├── test_production.py
    ├── test_stability.py
    └── test_team.py
```

---

## Installation and Setup

### Python Runtime Requirements
- **Recommended Python Version**: **Python 3.9** (matches `runtime.txt`: `python-3.9.18`).
- **Supported Architecture**: macOS (Apple Silicon / Intel), Linux (x86_64), Windows.
- Python 3.11 requires verified pre-built MediaPipe and OpenCV binary wheels; use Python 3.9 if encountering runtime environment issues.

### Environment Separation
There are two distinct dependency profiles:
1. **Production / Backend Server (`requirements.txt`)**:
   Uses headless OpenCV (`opencv-python-headless`) for headless cloud deployment without GUI libraries.
2. **Desktop Collection & Training (`requirements-team.txt`)**:
   Uses GUI-capable OpenCV (`opencv-contrib-python`) for interactive window rendering (`cv2.imshow`) during data collection.

---

### Step 1: Clone the Repository
```bash
git clone https://github.com/ayush26011/signsetu-dataset.git
cd signsetu-dataset
```

### Step 2: Create a Virtual Environment

#### On macOS / Linux:
```bash
# Using Python 3.9
python3.9 -m venv .venv
source .venv/bin/activate
```

#### On Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

#### On Windows (Command Prompt):
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Step 3: Install Dependencies

For team data collection and desktop model training:
```bash
pip install --upgrade pip
pip install -r requirements-team.txt
```

For running only the REST backend server:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
# Verify no conflicting packages
pip check

# Verify critical imports
python3 -c "import mediapipe, cv2, numpy, sklearn, joblib; print('Core ML modules imported successfully!')"
```

---

## Team Dataset Collection — Step by Step

To train a robust model across different people, team members collect landmark data using the interactive CLI.

### Contribution Privacy Rules
- **Pseudonymous Participant IDs**: Use an anonymous identifier like `user-alpha`, `contributor-01`, or `p-alex`. **Do not use full real names, emails, or personal identifiers.**
- **No Video Storage**: The collector extracts and records numeric landmarks; no camera videos or photos are stored.

### Step-by-Step Collection Process

1. **Verify Allowed Labels**:
   Check active labels in `config/team_labels.json`:
   `hello`, `namaste`, `help`, `ok`.

2. **Execute Collection Command**:
   ```bash
   python3 team_data.py collect \
     --participant user-alpha \
     --session session-01 \
     --label hello \
     --samples 30 \
     --conditions "daylight-indoor"
   ```

3. **Operate Interactive Window**:
   - A window titled `SignSetu - genuine sample collection` opens.
   - **`SPACE`**: Toggle recording mode on or off.
   - **`S`**: Manually record a single accepted sample.
   - **`N` / `P`**: Switch to next or previous allowed label.
   - **`Q`**: Finish session and exit cleanly.

4. **Review Local Session**:
   Collected session records and quality logs are stored in:
   `data/collected/team/user-alpha/session-01/`

5. **Repeat for Diversity**:
   Perform multiple sessions under varied lighting or camera angles using incremented session names (`session-02`, `session-03`).

6. **Inspect Collected Samples**:
   ```bash
   python3 team_data.py inspect data/collected/team/user-alpha/session-01/samples.jsonl
   ```

7. **Export Contribution Package**:
   Package your collected data into an exportable archive:
   ```bash
   python3 team_data.py export data/collected/team/user-alpha/session-01/
   ```
   This generates a `.tar.gz` package with a cryptographic SHA-256 manifest.

8. **Validate the Export Package**:
   ```bash
   python3 team_data.py validate data/collected/team/user-alpha/session-01.tar.gz
   ```

---

## Dataset Validation and Combination

Before any new data is trained on, it must be validated and combined to prevent contamination or leakage.

```bash
# Combine all verified team contributions into a release candidate
python3 team_data.py combine --version team-v1
```

### Quality Assurance & Validation Checks
1. **Schema Integrity**: Every row must match the 42-feature schema `signsetu.landmarks.xy-wrist.v1`.
2. **Metadata Validation**: Participant ID, session ID, ISO timestamp, handedness, and conditions must be present and valid.
3. **Exact & Near-Duplicate Detection**: Hand landmarks within Euclidean distance threshold ($< 0.02$) are flagged. Duplicate geometry across different participants blocks splitting to prevent training/test leakage.
4. **Legacy Record Handling**: Legacy dataset records (`sign_data.csv`) lack known participant identities and session timestamps; they are safely quarantined in `data/clean/legacy-v1/quarantine.json` and excluded from team training to prevent data leakage.

---

## Candidate Model Training and Evaluation

Training produces versioned experimental candidates. It **never overwrites** the production model.

```bash
# Train candidate models on a combined dataset version
python3 team_data.py train \
  --dataset data/team-combined/team-v1/samples.csv \
  --version team-v1 \
  --seed 42
```

### Candidate Training Criteria
- **Participant-Separated Split**: Ensures all samples from a participant exist exclusively in train, validation, or test sets.
- **Minimum 5 Known Real Participants**: Training refuses to proceed if fewer than 5 distinct participant IDs exist.
- **Full Class Coverage**: Every verified class must be represented across participants.
- **Candidate Storage**: Artifacts are saved to `experiments/team/<version>/` with an explicit `NOT_PROMOTED` status flag.

### Re-Evaluating a Candidate
```bash
python3 team_data.py evaluate \
  --dataset data/team-combined/team-v1/samples.csv \
  --version team-v1
```

### Listing Experiment Versions
```bash
python3 team_data.py versions
```

---

## Testing & Regression Suite

Run the full automated test suite to verify code health:

### Run All Backend & ML Tests
```bash
python3 -m unittest discover -s tests -p "test_*.py"
```
*Current status*: **119 passing tests** (covering schema, collection, training, stability, inference, and production boundaries).

### Run Specific Test Modules
```bash
# Test dataset validation
python3 -m unittest tests/test_dataset.py

# Test collection and quality controls
python3 -m unittest tests/test_collection.py

# Test inference service and API routes
python3 -m unittest tests/test_inference.py

# Test temporal stability engine
python3 -m unittest tests/test_stability.py

# Test team collaborative workflows
python3 -m unittest tests/test_team.py

# Test production WSGI gateway
python3 -m unittest tests/test_production.py
```

---

## Development Stages

| Stage | Focus Area | Verified Deliverables |
| :--- | :--- | :--- |
| **Stage B** | Dataset Schema & Integrity | Canonical 42-wrist feature schema, legacy dataset cleaning (`data/clean/legacy-v1/`). |
| **Stage C** | Feature Extraction & Collection | Landmark normalization, `collect_data.py`, quality controls, near-duplicate detection. |
| **Stage D** | Model Exploration & Evaluation | Candidate grid, participant splitting, paired bootstrap & McNemar comparison metrics. |
| **Stage E** | Modular REST Inference Service | Bounded frame upload processing, `signsetu_ml.inference`, image decoding without camera dependency. |
| **Stage F** | Temporal Stability & Latching | Multi-frame stability agreement, monotonic event IDs, duplicate prevention, cooldown re-arming. |
| **Stage I** | Collaborative Team Data Workflow | `team_data.py`, participant export/validation/merge CLI, team documentation guides. |
| **Stage J** | Production WSGI & Hardening | `production_wsgi.py`, fail-closed CORS origins, single-worker Gunicorn config (`gunicorn.conf.py`). |
| **Stage I.1**| Integration Preparation | Complete cross-repo dependency mapping, regression suite validation, integration branch. |

---

## Important Safety & Data Integrity Rules

1. **Protect Production Artifacts**: Never directly overwrite `sign_model.pkl` or `label_encoder.pkl`. Candidate models must remain in versioned directories under `experiments/`.
2. **No Blind Staging**: Never run `git add .`. Only stage explicitly reviewed files.
3. **No Raw Media Commits**: Do not commit webcam video recordings (`*.mp4`, `*.mov`) or image files (`*.jpg`, `*.png`).
4. **No Secrets or Credentials**: Do not commit `.env` files or certificates.
5. **Protect Legacy Data**: Do not modify `sign_data.csv` or clean baseline samples.
6. **Explicit Promotion Required**: Candidate models require rigorous multi-participant live evaluation and explicit maintainer approval before promotion to production.

---

## Known Limitations and Pending Work

- **Real Team Data Collection**: The software tools for team collection are verified, but real data collection across 5+ independent participants has not yet been executed.
- **Physical Webcam Hardware Validation**: Automated tests mock camera frames. While software pipelines are thoroughly tested, physical camera compatibility depends on the host machine's hardware and permissions.
- **Single-Hand Single-Frame Scope**: Current model recognizes static, single-hand configurations. Dynamic gestures or two-handed signs are outside the current schema's scope.
- **Independent Generalization**: True generalization across diverse skin tones, lighting conditions, and hand sizes requires a larger and more varied dataset.

---

## Troubleshooting

### 1. Camera Fails to Open
- **Cause**: Camera is in use by another app or permissions are missing.
- **Fix**: Close other apps using the webcam. On macOS, ensure Terminal or VS Code has Camera access under *System Settings > Privacy & Security > Camera*.

### 2. MediaPipe Installation / Import Issues
- **Cause**: Incompatible Python version or architecture.
- **Fix**: Use Python 3.9 (`python3.9 -m venv .venv`). Ensure pip is up to date: `pip install --upgrade pip`.

### 3. OpenCV Multiple Provider Conflicts
- **Cause**: Both `opencv-python` and `opencv-contrib-python` installed simultaneously.
- **Fix**: Uninstall all OpenCV packages (`pip uninstall opencv-python opencv-python-headless opencv-contrib-python`) and reinstall only `opencv-contrib-python==4.12.0.88` (for collection) or `opencv-python-headless==4.12.0.88` (for headless server).

### 4. Samples Rejected During Collection
- **Cause**: Hand moving too quickly, out of frame, or near-duplicate hand position.
- **Fix**: Hold hand steady in good lighting. Ensure all 21 joints are visible. Move hand slightly between captures to avoid duplicate rejection.

---

## Future Improvements

- Continuous time-series recognition for dynamic sign language gestures using LSTM or Transformers.
- Two-hand landmark support (42 landmarks, 84 features).
- WebAssembly (Wasm) client-side inference to eliminate backend network roundtrips.
- Expanded vocabulary supporting full conversational Indian Sign Language phrases.

---

## Credits and License

- **Developed for**: SignSetu Project
- **Computer Vision Framework**: [Google MediaPipe](https://github.com/google/mediapipe)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/)
- **License**: Private / Proprietary (refer to repository owner for licensing terms).
