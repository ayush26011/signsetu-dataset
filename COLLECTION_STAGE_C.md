# Stage C: real sample collection and shared features

Stage C does not train/promote a model, change the running Flask APIs or React,
or establish improved accuracy. Original dataset/model/encoder and Stage B clean
artifacts remain unchanged. No webcam collection was performed during implementation.

## Canonical feature contract

`signsetu_ml.features.extract_features` is the sole new landmark-to-feature
implementation. Collection calls it directly. `prepare_training_input` reads the
already-extracted CSV values through `features_from_record` and the same feature
validator; it never treats relative coordinates as absolute landmarks or subtracts
the wrist twice. The existing trainer uses this preparation even in validate-only
mode. Future inference must import this module; neither existing Flask backend
has been migrated in Stage C.

Version stays `signsetu.landmarks.xy-wrist.v1`: 21 landmarks in MediaPipe order,
`x0-xw,y0-yw,...,x20-xw,y20-yw`, exactly 42 features. Input comes from a frame
mirrored horizontally ONCE before MediaPipe. No scale, rotation, left/right
canonicalization or z feature is introduced. Optional z is checked for finiteness
and retained in collection provenance, but never enters the 42-feature vector.

Reject missing hands, non-21 point sets, missing/nonnumeric/nonfinite x/y (or supplied
z), off-image x/y, and collapsed/tiny hand extent. Default minimum bounding extent
is 0.05 normalized image units, configurable. These conservative collection checks
may reject partially occluded/off-frame valid gestures. They do not prove correct
signing, absence of blur or good lighting. They are not model confidence thresholds.

## Before opening a camera

Do not run this collector while the legacy Flask server owns the same camera.
The implementation did not stop that server. Arrange a separate collection time
or an explicitly different available camera; the collector does not kill processes.

Desktop capture requires OpenCV with GUI support plus MediaPipe compatible with
the existing environment. Current requirements specify headless OpenCV, which
cannot display this desktop interface. No pins/packages were changed in Stage C.
Use an isolated collection environment with a GUI-capable matching OpenCV build;
do not install both OpenCV variants into the production environment. The available
machine's GUI functionality and permissions were not hardware-tested in Stage C.

## Collect genuine observations

Run from the canonical dataset repository; use a participant-assigned pseudonym,
not their name/email. Keep the SAME code for the same person across sessions to
enable future participant-grouped evaluation. Generated session UUIDs identify
technical recording sessions, not invented people.

```sh
python3 -B collect_data.py --participant p01 \
  --labels hello namaste thankyou help ok "fuck off" \
  --camera 0 --conditions '{"lighting":"daylight","background":"plain"}'
```

Only supply observed conditions. Omit `--conditions` to record `unknown`.
Choose labels based on actual agreed demonstrations, not guessed meanings.
New labels can be added to `--labels` without changing the feature schema.

Controls: SPACE toggles recording/pause; S requests one capture; N/P selects
next/previous label and pauses; Q ends the session. Preview shows skeletons,
selected label, recording state, detected hand count, inferred handedness,
last decision and accepted counts per selected label. Startup defaults to paused.

An attempt occurs no faster than `--interval` seconds (default 0.75, minimum 0.1).
Slower actual capture is possible. One-frame requests also obey this limit.
No-hand/ambiguous two-hand observations are rejected. MediaPipe detects up to TWO
hands solely to reject ambiguity; it extracts features only when exactly one is
visible. This is NOT two-hand sign support. Low-confidence handedness stays unknown
and is rejected for new samples. Handedness is MediaPipe's inference on mirrored
input, not independently verified ground truth.

The same participant may sign with left and right hands in separate genuine samples.
Never automatically mirror, augment or relabel samples to increase counts.

## Safe versioned output and metadata

Each run creates a NEW exclusive directory under:

`data/collected/stage-c-v1/session-<uuid>/`

- `session.json`: real start time, supplied participant/labels, observed camera
  index/backend/resolution/reported FPS, conditions, sampling parameters and schema.
- `samples.csv`: Stage B strict headered schema, only accepted real observations.
- `events.jsonl`: rejected sampled attempts with reasons, candidate raw landmark
  observations linked by sample ID, and successful-save events. Sampling-interval
  skips are not data attempts and are not logged per display frame.
- `quality_report.json`: class targets, known participants/sessions, duplicate and
  metadata warnings, plus hashes of session artifacts.

No samples.csv is created if nothing is accepted. New records require actual
participant code, session ID, collection timestamp, inferred handedness and camera
metadata. Source-file SHA/row remain unknown for live acquisition (there is no
source CSV); sample IDs link to raw landmarks and session provenance instead.

Records are validated and flushed via Stage B CSV utilities. Candidate provenance
is written before CSV append, saved event after it. On IO failure, the error is
visible; candidate-only events may exist and are not claimed to be saved samples.
The log/CSV are not one atomic database transaction. Camera read/processing errors
release resources in finally; already saved samples remain. Q/exception finalizes
the report. Force-kill/power loss may omit the final report; use the quality CLI.
One collector writer per session; resume/merge is intentionally not automatic.

## Diversity and reporting

Every attempted sample is compared with previously accepted session samples by
RMS distance across all 42 wrist-relative coordinates. Exact/near duplicates at
`--duplicate-rms` (default 0.008) are rejected with a recorded matching sample ID,
label and distance. A duplicate across labels is also rejected as ambiguous.
Optional `--reference /path/to/prior/samples.csv` (repeatable) adds existing
canonical records to comparison without modifying them. Without references,
cross-session duplicates are detected later by the quality CLI, not silently removed.

Translation alone cannot create diversity because features are wrist-relative.
Scale/angle changes may pass the heuristic but are not proof of independent
observations. Thresholds are engineering collection heuristics awaiting evaluation;
there is no claimed optimum. Report-only analysis never deletes existing samples.

```sh
python3 -B validate_collection.py data/clean/legacy-v1/samples.csv \
  --report reports/stage-c-v1/my-new-quality-report.json
```

Pass multiple datasets to assess cross-session duplicates and coverage. Output
must be a new file; existing artifacts are never overwritten. Structurally invalid
CSV aborts with an explicit error; use Stage B migration for original corrupt CSV.
Legacy unknown metadata is reported as legacy, never retroactively invented.
The default target of 50 per class and max/min ratio are descriptive collection
warnings, not evidence of balance, accuracy or adequate statistical power.

## Recommended real collection protocol (targets, not completed work)

Start with all six registered classes. First verify each demonstration with a
qualified signer: record sign language/variant, whether one/two hands are needed,
and whether movement is essential. Keep labels unchanged until a reviewed semantic
decision. Current classes remain unverified single-frame demonstrations.

Initial target: 8–12 actual participants, 3 sessions on different occasions per
participant, approximately 15–25 distinct usable observations per verified static
class per session. These are planning targets, not guaranteed sufficiency or a
claim that data was collected. Stop/reposition between bursts; avoid filling quotas
with consecutive held frames. Report missing classes rather than manufacturing data.

Within feasible, comfortable ranges vary: natural/dim/indoor lighting, simple and
cluttered backgrounds, camera distances with the full hand visible, camera position,
hand orientation and left/right signing. Record observed conditions and camera
settings; do not assume captured diversity from a high sample count. Counterbalance
label order to reduce session/order confounds. Review samples and cross-label
duplicate flags with the signer; quarantine questionable data for review, do not
silently relabel it. Obtain consent and keep identities pseudonymous.

Reserve entire participants for final testing before training/model selection.
Collect independent unsupported gestures and no-hand observations for a separately
specified rejection evaluation; do not invent a new class or fold these into the
six classes without a reviewed protocol.

## Dynamic gestures remain unsupported

The collector stores individual frames, even when recording continuously. Never
construct sequences by grouping legacy rows. A future temporal schema needs a
distinct version, genuine sequence ID, participant/session, monotonic per-frame
timestamps, frame order, start/end annotations, complete motion, hand visibility
and any required two-hand/body landmarks. No temporal schema data/model was created
or evaluated here. Do not collect a motion-dependent sign as a claimed complete
static sign merely because its endpoint fits the current extractor.

## Tests (no training)

```sh
python3 -B -m unittest discover -s tests -v
python3 -B train_sign_model.py --validate-only
```

Automated landmark fixtures exercise software only, in temporary directories. They
are never real collection evidence, never added to project datasets, and never used
to claim accuracy. Stage B compatibility tests run unchanged. Live permissions,
camera disconnect and real signing require later actual hardware evaluation.
