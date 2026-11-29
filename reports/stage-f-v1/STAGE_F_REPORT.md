# Stage F — Recognition stability engine

Stage F implements per-session smoothing of the existing production classifier's outputs. It does not train a temporal model, improve measured classifier accuracy, identify dynamic signs, change the 0.80 confidence threshold, or deploy new code. Only explicit session uploads use the new engine. React and the legacy MJPEG/global sentence path remain unchanged for compatibility; Stage G has not begun.

## Inspection and protection

Inspected the Stage C extractor, Stage D experiment results, Stage E inference/image/session/API modules, active Flask app, existing tests, three repositories' Git statuses and server listeners. Stage C still uses `signsetu.landmarks.xy-wrist.v1`: 21 x/y landmarks, 42 wrist-relative features. Stage E loads the checksum-verified production Random Forest and matching encoder. Its confidence gate remains exactly 0.80. Stage D's SVM remains experimental; its comparison was inconclusive and supplied no validated temporal dataset. No Stage D test result was used to tune this engine.

All six original labels remain supported unchanged: `fuck off`, `hello`, `help`, `namaste`, `ok`, `thankyou`. Their strings do not establish whether the actual demonstrated signs are static or dynamic. This engine only smooths existing single-frame classifications and makes no language-translation or motion-recognition claim.

Before edits, all tracked/nonignored files and experimental artifacts from all three repositories were copied into a new verified backup. The backup manifest records exact pre-edit content hashes and Git statuses, including existing user modifications. No existing source file was deleted.

Backup: `/Users/ayushtiwari/signsetu-stage-f-backups/20261128T185704Z/manifest.json`. Subdirectories `0`, `1`, `2` correspond to frontend, active backend, second backend. Verification checks both backup bytes and current original files. Only the two explicitly listed source files below may differ. Original CSV, clean data, model/encoder, Stage B/C/D outputs, Stage E reports/tests, frontend, active `app.py`, and second backend remain unchanged.

## Architecture

Explicit `X-SignSetu-Session` → reserve ordered request ticket → existing image validation/MediaPipe/RF inference → session engine update under lock → additive `recognition` response → append only accepted events to that session's sentence.

Each session owns a `RecognitionEngine`, bounded recent history, confidence values, state, candidate dwell timing, last accepted label, held-label latch, cooldown timing, event counter and sentence. Engine updates are short and serialized by the existing session-store RLock. The expensive image/model processing occurs outside that lock. Session deletion/expiry removes the entire entry and engine, including temporary recognition state.

The core engine accepts structured predictions and an injected monotonic clock. Its API is independent of React, camera capture and model fitting. Synthetic test sequences exist solely to verify software behavior.

## Configuration and reasoning

| Setting | Default | Purpose |
| --- | --- | --- |
| Production confidence threshold | 0.80, unchanged | Only valid `RECOGNIZED` outputs with finite confidence in [0.80, 1] and registered labels count. |
| Window size | 5 | Bounded recent evidence; no unbounded queue. |
| Minimum matching votes | 3 | An isolated high-confidence frame cannot accept a sign. |
| Minimum consecutive matching predictions | 3 | A majority of scattered predictions is insufficient. |
| Minimum agreement | 0.80 | Current label must dominate the retained window. |
| Stable dwell | 0.10 s | After stability is first established, a later consistent frame must confirm it. |
| Acceptance cooldown | 0.35 s | Minimum time between any two accepted events. |
| Neutral observation | At least 2 no-hand frames spanning 0.25 s | A one-frame hand dropout does not rearm a held sign. |
| Maximum inter-frame gap | 0.75 s | Long gaps clear candidate and neutral evidence; they do not count as observed neutral. |
| History age limit | 0.75 s | Old votes cannot accumulate indefinitely. |
| Session limits | 128 sessions, 1800 s idle TTL | Existing Stage E bounded lifecycle retained. |
| Sentence length | Last 6 accepted sign tokens | Bounded per-session output; multiword labels stay intact as tokens. |

Configuration is a validated immutable `StabilityConfig`. Construct `RecognitionEngine(config=...)` or `SessionStore(stability_config=...)`; Flask integration reads `app.config['SIGNSETU_STABILITY_CONFIG']` before `register_api`. Changing settings is a deliberate backend configuration decision; there is no client endpoint to change thresholds. All counts/times/agreement are checked for valid finite ranges. The model threshold is imported from Stage E, not exposed as a tunable smoothing field.

Defaults are conservative engineering heuristics verified by deterministic fixtures, not settings selected using real temporal recordings. With clean simulated 10 Hz predictions, the first two observations are OBSERVING, the third establishes STABLE, and the fourth accepts (0.30 s from the first observation). Actual performance depends on frame rate, inference, network, label variation and scheduling; no live latency guarantee is made.

## State machine

| Condition | Result/state |
| --- | --- |
| New session or explicit clear | IDLE; evidence, latch and cooldown cleared. Event IDs remain monotonic within the session after clear. |
| Valid high-confidence frame, insufficient agreement/count/consecutive support | OBSERVING. |
| Required evidence first achieved | STABLE, awaiting dwell and another qualifying frame. |
| Continued stable evidence, dwell elapsed, cooldown elapsed, label not held | ACCEPTED once; increment event ID, latch label, append one sign token. |
| Stable held label | COOLDOWN with `HELD_GESTURE`; never repeat solely because a timer expires. |
| Stable different label before minimum interval | COOLDOWN with `TIME_COOLDOWN`; accept only on a later qualifying frame after the interval. |
| Different label becomes stable after the interval | ACCEPTED independently; it becomes the held label. Returning to the earlier label requires fresh stable evidence. |
| Invalid/uncertain/low-quality/error frame | IDLE; clear recent and neutral evidence, preserve duplicate latch. |
| No hand, insufficient neutral duration | IDLE/`AWAITING_NEUTRAL`; clear prediction evidence but preserve latch. |
| Sustained observed no hand | IDLE/`NEUTRAL_RESET`; release held-label latch. Next sign needs fresh evidence and remaining cooldown. |
| Long input gap | Clear evidence and neutral timing; preserve held-label latch. |
| Equal/backwards clock value | Ignore observation with `NON_INCREASING_TIME`; do not accumulate evidence. |

`ACCEPTED` is an event from one update, not a continuously emitted word. A subsequent snapshot or poll has `accepted_label: null`. `last_accepted_label` is historical information, never a new event. State remains the most recent observation's state until another update; elapsed time alone does not manufacture a frame or acceptance.

## Duplicate and stale-response prevention

A held `hello` can produce any number of raw `hello` predictions but only one accepted event. Low-confidence, invalid, or failed frames do not prove neutral and therefore cannot rearm it. Sustained no-hand observation, explicit clear, or acceptance of a different stable sign permits intentional repetition.

Requests receive monotonically increasing tickets before decoding/inference. Only a newer completion in the current clear epoch may update recognition. Replayed/older completions return `STALE_FRAME` without an acceptance. A skipped in-flight ticket breaks continuity, requiring fresh evidence. Clear increments the epoch, making all already-issued responses obsolete. If a session is deleted or expires during inference, its response reports `SESSION_ENDED` and never recreates state.

These tickets establish server arrival order, not camera capture order. Stage G should use one in-flight upload, discard obsolete camera frames, track accepted event IDs and cancel requests when stopping. There is no unbounded temporal history here, but transport-level queue control remains frontend/deployment work.

## API compatibility and integration boundary

- `POST /predict` without a session header retains the existing Stage E raw response and does not update a shared stability engine.
- With a valid session header, the same raw `prediction`, `label`, `confidence`, `status` and error fields are retained. Additive `recognition` contains state, reason, one-shot `accepted_label`, monotonic event ID, last accepted label, stable label, remaining cooldown and bounded history of labels/confidences/server monotonic times.
- `GET /sentence` with that session now returns only its accepted tokens, joined as before. No uncertain or merely stable prediction is appended.
- `GET /sessions/current` returns the existing session ID/sentence plus a recognition snapshot.
- `GET` or `POST /clear` with a session clears its sentence and recognition state and invalidates in-flight frames. Other sessions are unaffected.
- Invalid images and returned inference failures retain their original HTTP error/status information while clearing the identified session's pending evidence.
- Unknown session IDs never fall back to a legacy/global session. No-header endpoints and legacy React remain unchanged.

The existing `/video` implementation still uses its previous process-global 12-frame/20-frame policy. It is intentionally not wired to an implicit shared session: that would mix participants and silently change the current frontend's behavior. Stage F supplies the modular session API that Stage G can connect to browser capture. This is a documented integration boundary, not a claim that the currently displayed website already uses the engine.

## Files created and modified

Modified:

- `signsetu_ml/sessions.py`: one engine per session, copied snapshots, acceptance-only sentence updates, reset epochs, ordered tickets, cleanup integration.
- `signsetu_ml/api.py`: optional smoothing configuration, session-aware inference/error updates and additive recognition responses.

Created:

- `signsetu_ml/stability.py`: validated configuration and recognition state machine.
- `tests/test_stability.py`: deterministic engine, session, ordering and API fixtures.
- `verify_stage_f.py`: non-training regressions, full backup/protection audit and synthetic timing benchmark.
- `reports/stage-f-v1/STAGE_F_REPORT.md`, `tests.txt`, `verification.json`.

No dependency changes; no edits to `app.py`, inference/extractor, original models/data, earlier tests/reports or frontend.

## Testing and known limitations

Final result: **75/75 executed tests passed**, zero failures/errors: 13 Stage B, 11 Stage C, 21 Stage E and 30 Stage F. Execution took **7.98 seconds** excluding initial interpreter imports. A 10,000-update synthetic held-sign benchmark produced **one accepted event**, averaging **0.0138 ms per engine update**. This is isolated software overhead, not webcam/network latency or recognition accuracy.

Per-test results are in `tests.txt`; exact counts, timings, original-file hashes, configuration, Git statuses and listeners are in `verification.json`. Tests cover transitions, alternating labels, isolated high confidence, threshold boundaries, invalid probabilities, configurable requirements, held duplicates, gesture changes, neutral duration, stale gaps, cooldown, repeated timestamps, reset event IDs, session isolation/cleanup, ticket concurrency/replay, pending clear/deletion, invalid upload and inference failures. Existing Stage B/C/E regressions execute unchanged.

As in Stage E, the 12 Stage D tests invoke fitting in setup or experiment execution and are not executed under the no-training restriction. Frozen Stage D artifacts are hash-verified by the unchanged Stage E regression instead. No claim is made that those training-dependent tests were rerun.

No real-user sign sequence, physical webcam, lighting condition, dynamic gesture, browser capture pipeline or live deployment was tested. Smoothing can stabilize a consistently wrong model prediction; it cannot correct missing training diversity or establish semantic gesture accuracy. Neutral reset and timing defaults need future real-world evaluation. Process-local sessions are not authentication and need sticky routing or shared state for multiple workers. Explicit sessions remain unauthenticated bearer identifiers under the existing Stage E CORS/application model.

## Server state, activation and rollback

Flask PID 25295 remains on port 5002 and Vite PID 27581 on port 5175, with original start times. No restart, automatic deployment or live `/predict` request was performed. The Flask process still runs previously loaded code; Stage E and F code on disk must not be mistaken for active behavior.

**Live integration testing requires a later controlled restart of the appropriate active backend.** That restart and Stage G frontend wiring require separate review/authorization and were not performed here.

To reproduce the non-training audit on this machine, run `python3 verify_stage_f.py` from the active ML repository. The audit intentionally references this backup and the observed server PIDs. To run portable software checks, use `python3 -m unittest discover -s tests -p test_stability.py -v`; run the B/C/E patterns separately to avoid Stage D model-fitting tests.

For rollback, compare current source against the manifest and restore only `1/signsetu_ml/api.py` and `1/signsetu_ml/sessions.py` from the Stage F backup, preserving any later user edits. New files can remain unused; no model/data rollback is needed. Do not restore an entire repository over existing work.

Stage F stops here. Stage G has not started.
