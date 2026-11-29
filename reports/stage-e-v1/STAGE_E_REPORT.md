# Stage E — Production inference integration

Stage E integrates the existing production Random Forest into a reusable backend inference service. It does not promote the experimental SVM, train a model, collect data, or implement the Stage F temporal state machine. The running servers have not been restarted: the changes are verified in isolated Flask clients and are not yet loaded into the running Flask process.

## Inspection and original architecture

The designated backend is `signsetu_dataset/signsetu-dataset/app.py`, port 5002. Its original implementation opened server camera 0 and initialized MediaPipe at import, loaded the RF/encoder using working-directory paths, and duplicated landmark extraction in `/video` and `/predict`. `/video` updates a process-global sentence through the existing 12-accepted-prediction/20-frame cooldown policy. `/predict` does not update that sentence. Locking and yielding outside the camera lock were existing user changes and remain intact.

The second implementation, `signsetudataset/signsetu-dataset-final/app.py`, has a different contract: prediction updates a global sentence, a different cooldown/sentence capacity, and no MJPEG `/video`. It remains untouched; it must not be substituted for the designated backend.

React `LiveDetection.jsx` currently displays `/video` as an image and polls `/sentence`; it does not capture browser webcam frames. Vite proxies the existing detection paths to port 5002. The new backend supports browser uploads, but React getUserMedia, frame scheduling, cancellation and speech improvements are deferred. The frontend is unchanged.

Stage B retains 94 legitimate samples with six labels. Stage C defines `signsetu.landmarks.xy-wrist.v1`: 21 landmarks, x/y interleaved, wrist-relative, 42 features. Legacy stored features are already relative. Stage D's SVM and all reports/artifacts remain experimental and unchanged. Original labels are `fuck off`, `hello`, `help`, `namaste`, `ok`, `thankyou`; none is renamed.

## Files and responsibilities

Only one pre-existing file is changed in this stage:

- `app.py`: delegates RF inference, lazily initializes the legacy camera/tracker, handles camera/encoding failures, registers the upload/session API, preserves the existing temporal policy and legacy endpoints.

New files:

- `signsetu_ml/inference.py`: checksum-verified production pair loading, encoder/class/feature compatibility, canonical feature extraction, finite probability checks, confidence gate and structured responses. Models load once per process, not per request.
- `signsetu_ml/image_input.py`: bounded JPEG/PNG decoding and reusable, serialized static-image MediaPipe processing for uploaded frames. Static mode avoids tracking history crossing upload sessions.
- `signsetu_ml/sessions.py`: bounded process-local session creation, identification, expiry and deletion. No temporal recognizer is introduced.
- `signsetu_ml/api.py`: HTTP validation, legacy response compatibility and optional session routing.
- `tests/test_inference.py`: software-only inference/API/session/integrity tests; no fitting or webcam capture.
- `verify_stage_e.py`: non-training regression runner, real MediaPipe blank-image integration check, backup and protected-file verification.
- `reports/stage-e-v1/STAGE_E_REPORT.md`, `tests.txt`, `verification.json`: readable report, executed test log and machine-readable verification.

`collect_data.py` and `train_sign_model.py` were already modified before Stage E; their contents are preserved. Frontend and second backend pre-existing modifications are also preserved. Full before/after Git statuses and every changed pre-existing file are in verification.json.

## Inference architecture

Multipart `image` upload → byte/MIME/dimension validation → in-memory OpenCV decode → horizontal mirror exactly once → RGB → reusable MediaPipe Hands → canonical Stage C `extract_features` → existing RF `predict_proba` → unchanged 0.80 gate → JSON.

The canonical extractor validates 21 complete finite landmarks, x/y image bounds, hand extent and exact 42-feature ordering. It subtracts the wrist once from absolute MediaPipe coordinates. Stored relative CSV features are not fed through this extraction path. No scale, rotation or handedness normalization is added. The Stage C minimum span of 0.05 is a quality heuristic, not a newly calibrated recognition threshold; it may reject distant hands and requires later real-world validation.

The service validates SHA-256 of both production artifacts before pickle deserialization and requires RF/LabelEncoder types, 42 features, six original labels and matching encoded classes. A mismatch fails closed; there is no fallback to an experimental artifact. Only trusted local artifact bytes matching the recorded pair are deserialized. Future authorized model promotion must explicitly update the verified pair policy.

Legacy `/video` retains its existing tracking graph and camera. Upload processing uses an independent static-image graph, not another webcam capture. Both graphs initialize lazily, each is serialized, and both delegate classification to the same model service. Upload requests do not read the server camera or persist frames. The model lock serializes RF access.

## API contract

| Endpoint | Behaviour |
| --- | --- |
| `GET /` | Existing template retained. |
| `GET /video` | Existing multipart MJPEG retained. Startup camera/model/frame failure returns structured JSON 503; a later stream failure closes the stream and is logged/reported through camera health. |
| `POST /predict` | Existing multipart field `image`; JPEG/PNG only. Original `prediction` and `confidence` keys retained, with additive fields described below. Does not append sentence, matching this backend's original contract. |
| `GET /sentence` | Original `{ "sentence": "..." }`; no session header reads legacy global sentence. Valid explicit session reads its isolated, currently empty sentence. |
| `GET /clear`, `POST /clear` | Original `{ "status": "cleared" }`; GET preserved, POST added. Clears only the selected session, or all original legacy temporal variables when no header is supplied. |
| `GET /health` | Model readiness, pair hashes, schema, 42 features, 0.80 gate and legacy camera status. 503 for unavailable model. Does not initialize camera. |
| `POST /sessions` | 201 with `session_id` and `expires_in_seconds`. |
| `GET /sessions/current` | Requires `X-SignSetu-Session`; returns current session ID and reserved sentence list. |
| `DELETE /sessions/current` | Requires header; deletes session. |

`/health` and `/sessions` are new and are not in the unchanged Vite proxy configuration; access them directly at the backend base URL until frontend integration is authorized.

Example recognized payload:

```json
{"prediction":"hello","confidence":0.86,"label":"hello","status":"RECOGNIZED","error":null,"error_code":null}
```

This is a contract illustration, not a detection measurement. `label` is the raw top class; `prediction` is `Uncertain` below threshold. Confidence is the model probability, not a fixed display value. At exactly 0.80 the prediction passes the existing gate.

Statuses: `RECOGNIZED`, `REJECTED_CONFIDENCE`, `REJECTED_QUALITY`, `NO_HAND`, `INVALID_LANDMARKS`, `INVALID_INPUT`, `UNAVAILABLE`, `ERROR`. No hand returns the existing `No Hand`/0.0 convention; that 0.0 is not a model confidence estimate. Quality/invalid/server errors have null confidence when no prediction exists. Invalid landmarks return 422; malformed image/missing field 400; unsupported type 415; size limit 413; unavailable model 503; inference/MediaPipe failure 500. Rejected valid predictions are HTTP 200 and distinguished by status. Error strings remain in `error`, with machine-readable `error_code` added.

Images: maximum 2 MiB compressed image, 4,000,000 pixels and 4096 pixels per dimension; full multipart body limit is 2 MiB + 64 KiB. Header dimensions are checked before decoder allocation. Empty/truncated/invalid images and MIME/content disagreement are rejected. Only the raw, unmirrored browser canvas frame should be uploaded; CSS-mirroring the preview does not change canvas pixels. EXIF rotation is ignored for deterministic dimensions. No image file is written.

Sessions: header is opt-in to preserve consumers. Unknown/deleted/expired tokens return 404; malformed/required missing identifiers return 400; capacity exhaustion returns 503. Invalid explicit sessions never fall back to legacy state. Tokens are random, cap 128, idle TTL 1800 seconds, expired entries removed lazily on session operations. These are process-local lifecycle primitives, not authentication. Shared multiworker storage is future work. No sentence accumulation is introduced for session uploads until temporal recognition is designed.

## Verification and limitations

Final executed results: **45/45 passed** (13 Stage B, 11 Stage C, 21 Stage E), zero failures/errors. Test duration: **16.27 seconds** excluding initial interpreter imports. Real blank-frame integration returned HTTP 200 / `NO_HAND` three times: **402.27 ms cold**, **88.40 ms** and **66.78 ms warm**. All backed-up artifacts were verified; only active-backend `app.py` differs among pre-existing files. `git diff --check` also passed.

See `tests.txt` for each executed test and `verification.json` for counts, timings, artifact hashes, repository statuses, backup audit and process IDs. Stage B/C tests run without modification. Stage D's 12 existing tests require training in their setup or experiment execution; they are deliberately not rerun under the explicit Stage E prohibition on model training. Instead, all frozen Stage D experimental artifacts and protected dataset/model artifacts are checked against their recorded hashes. This is an explicit regression-coverage limitation, not a claim that the entire original suite was rerun.

A real MediaPipe + production-service + Flask test-client smoke test processes three in-memory blank JPEG fixtures and checks `NO_HAND`. Its timings include cold graph initialization on the first call. These are software integration measurements, not hand recognition accuracy, browser/network latency, effective live FPS or sign acceptance latency. No physical camera, permission prompt, real sign, lighting/user variation or browser capture test has been executed in this stage. Recognition quality remains limited by the original small dataset; unknown-gesture rejection is only the existing confidence gate and landmark-quality checks, not validated open-set recognition.

The old 12-frame buffer/cooldown and process-global legacy camera sentence remain intentionally unchanged until Stage F. The legacy camera still stays open after stream disconnect until failure or process exit, preserving the current lifecycle; browser-owned camera stop/restart belongs to future frontend integration. Concurrent upload requests are serialized within the process but transport queue/backpressure and production gateway request limits are not implemented here. Requests are synchronous; do not interpret this stage as production load or deployment certification.

## Backup, deployment and rollback

Verified pre-edit backup: `/Users/ayushtiwari/signsetu-stage-e-backups/20261128T184523Z/manifest.json`. Its `0`, `1`, `2` directories correspond to frontend, active ML backend, second ML backend. Verification checks every backed-up file against its recorded SHA-256 and checks all original source/artifact files for unintended changes. The only permitted difference is active-backend `app.py`; its complete pre-existing user-modified version is in `1/app.py`.

No dependency versions changed. Production model, encoder, original CSV and Stage B/C/D outputs are unchanged. To roll back Stage E, restore only `1/app.py` from this backup after checking for any later user changes; the new modules may remain unused. Do not restore an entire repository or overwrite subsequent work. No model rollback is needed.

The existing Python PID 25295 on port 5002 and Vite PID 27581 on port 5175 were not restarted. They retain the implementation already loaded in memory. A future approved restart is needed to activate this code. Stage E verification imports the module in a separate process without opening a camera or touching live sentence state. Run `python3 verify_stage_e.py` from the active ML repository to reproduce non-training checks on this machine; the verification script intentionally references this audit's backup and server IDs.

Stage F has not been started.
