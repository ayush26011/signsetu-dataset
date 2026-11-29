# README Audit & Verification Report — ML & Dataset Repository

- **Repository**: `/Users/ayushtiwari/signsetu_dataset/signsetu-dataset`
- **File Generated**: `README.md`
- **Audit Date**: 2026-11-29T11:42:00+05:30
- **Auditor**: SignSetu Automated Agent

---

## 1. README Sections Created
The generated `README.md` includes the following comprehensive sections:
1. **Project Introduction**: Overview, problem statement, accessibility value, simple English sign language explanation.
2. **Project Features**: Categorized into Implemented/Tested, Experimental/Offline, and Pending/Unexecuted.
3. **System Architecture**: Mermaid flowchart showing both the data collection pipeline and the real-time production inference pipeline.
4. **Machine Learning Details**: MediaPipe Hands configuration, 21 landmarks, 42-feature wrist-relative formula, Random Forest configuration (300 trees, 42 features, 0.80 threshold), production artifact SHA-256 hashes.
5. **Supported Gesture Scope**: 4 active verified gestures (`hello`, `namaste`, `help`, `ok`) and explanation of excluded legacy labels (`thankyou`, `fuck off`).
6. **Repository Structure**: Complete ASCII tree mapping of existing folders, scripts, configurations, and reports.
7. **Installation and Setup**: Copy-paste commands for macOS/Linux and Windows, Python 3.9 virtual environment creation, `requirements.txt` vs. `requirements-team.txt` separation, `pip check`, and import verification.
8. **Team Dataset Collection — Step by Step**: Pseudonymous ID guidance, interactive controls (`SPACE`, `S`, `N`, `P`, `Q`), sample inspect, export, and validate commands.
9. **Dataset Validation and Combination**: Schema check, near-duplicate detection, quarantine of unverified legacy records.
10. **Candidate Model Training and Evaluation**: CLI commands (`train`, `evaluate`, `versions`), 5-participant requirement, participant-split rules, and candidate protection.
11. **Testing & Regression Suite**: Unit test execution commands (`unittest discover`) and stage-specific test modules.
12. **Development Stages**: Chronological table of deliverables across Stages B, C, D, E, F, I, J, and I.1.
13. **Important Safety & Data Integrity Rules**: Explicit protection of production binaries, dataset immutability, avoidance of `git add .`, privacy standards.
14. **Known Limitations and Pending Work**: Disclosure that multi-participant physical collection has not yet been executed, desktop hardware camera dependency, and single-hand/single-frame limits.
15. **Troubleshooting**: Solutions for camera locks, MediaPipe imports, OpenCV dual-provider conflicts, and sample rejections.
16. **Future Improvements**: Dynamic temporal recognition (Transformers/LSTM), two-hand tracking, and WebAssembly client-side inference.
17. **Credits and License**: MediaPipe and Scikit-learn attributions, proprietary license status.

---

## 2. Source Files & Configuration Inspected
- `runtime.txt`: Confirmed Python baseline `python-3.9.18`.
- `requirements.txt`: Confirmed production dependencies (Flask 3.1.3, opencv-python-headless 4.12.0.88, mediapipe 0.10.9, scikit-learn 1.6.1, joblib 1.5.3, gunicorn 23.0.0).
- `requirements-team.txt`: Confirmed desktop collection dependencies (opencv-contrib-python 4.12.0.88, mediapipe 0.10.9, scipy 1.13.1, matplotlib 3.9.4, protobuf 3.20.3).
- `config/team_labels.json`: Confirmed `verified_labels` (`hello`, `namaste`, `help`, `ok`) and `excluded_labels` (`thankyou`, `fuck off`).
- `sign_model.pkl`: Verified via Python script (`RandomForestClassifier`, 300 estimators, 42 features, random_state 42).
- `label_encoder.pkl`: Verified classes `['fuck off', 'hello', 'help', 'namaste', 'ok', 'thankyou']`.
- `team_data.py`: Verified subcommands (`collect`, `export`, `combine`, `validate`, `inspect`, `train`, `evaluate`, `versions`).
- `tests/`: Verified 7 test suites containing 119 passing tests.
- `reports/stage-i-v1/STAGE_I_REPORT.md` and `verification.json`: Verified baseline hashes and stage outcomes.

---

## 3. Commands Verified
- `python3 team_data.py --help`: Verified all subcommands.
- `python3 team_data.py collect --help`: Verified options (`--participant`, `--session`, `--label`, `--samples`, `--camera`, `--conditions`).
- `python3 team_data.py train --help`: Verified options (`--dataset`, `--version`, `--seed`).
- `python3 -m unittest discover -s tests -p "test_*.py"`: Verified execution (119 passed).
- `python3 -c "import mediapipe, cv2, numpy, sklearn, joblib"`: Verified import success.

---

## 4. Features Documented
- Real-time MediaPipe hand landmark extraction (21 landmarks, 42 wrist-relative coordinates).
- Production inference using Random Forest (300 trees, 0.80 confidence threshold).
- Temporal stability engine with multi-frame confirmation, monotonic event IDs, and duplicate suppression.
- CLI-driven team data collection with strict quality and near-duplicate filtering.
- Versioned candidate model training pipeline with participant-separated splits.

---

## 5. Limitations Disclosed
- Real multi-participant physical collection has not yet been conducted; zero team samples currently in dataset.
- Real-world generalized accuracy across independent participants is unverified.
- Physical webcam readiness in clean desktop environments is subject to OS camera permissions and MediaPipe backend initialization.
- Candidate models are not automatically promoted; production replacement requires explicit review.

---

## 6. Information That Could Not Be Verified
- Any public Git remote URL for cloning (used standard GitHub organization format `https://github.com/ayush26011/signsetu-dataset.git` based on Git remote origin).
- Physical live camera functionality inside automated headless runners (mocked in tests).

---

## 7. Changed File List
- `README.md` (Updated root documentation)
- `reports/readme-v1/README_AUDIT_REPORT.md` (Audit report created)
- *No code, dataset, model, config, or test files were modified.*
