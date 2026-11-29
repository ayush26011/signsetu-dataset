# SignSetu dataset schema v1 — Stage B

Schema identifier: `signsetu.landmarks.xy-wrist.v1`.

The original headerless `sign_data.csv` is immutable input. Model/encoder files
are unchanged. `validate_dataset.py` migrates into `data/clean/legacy-v1/`.
It never edits its source or overwrites different existing outputs.

## CSV contract

UTF-8, comma-separated, explicit header, LF record terminators. One sample per
record. Exactly 53 columns: the 11 metadata fields below, followed by 42 numeric
features. Header order is mandatory. No index column or implicit header inference.

| Column | Contract |
|---|---|
| schema_version | Exact schema identifier above |
| sample_id | Unique nonempty ID; legacy IDs are `legacy:<source SHA256>:<physical row>` |
| label | Exact case-sensitive sign label; never trimmed, normalized or renamed; new labels supported |
| participant_id | Pseudonymous participant ID or literal `unknown`; no name/email required |
| session_id | Collection-session ID or `unknown` |
| collected_at | ISO-8601 timestamp with timezone or `unknown`; migration time is NOT collection time |
| handedness | `left`, `right`, or `unknown` |
| camera_id | Camera/configuration identifier or `unknown` |
| collection_conditions | JSON object (e.g. lighting, background, distance, orientation, camera settings) or `unknown` |
| source_sha256 | Original source-file SHA256 or `unknown` for newly collected samples |
| source_row | Original 1-based physical row or `unknown` |

Features in order: `lm_00_x,lm_00_y,...,lm_20_x,lm_20_y`.
Each is the original mirrored-frame MediaPipe coordinate minus wrist coordinate,
not scale/rotation normalized. Numeric values must be finite. No zero filling,
padding or coercion of invalid text. Original numeric text and labels are retained
verbatim in migration. Missing historical metadata remains `unknown`.

Labels are open-ended, 1–128 characters, with no surrounding whitespace, control
characters, conflict markers or reserved missing tokens (`nan`, `none`, `null`,
`unknown`, case-insensitive). Duplicate feature samples are reported and preserved;
duplicate sample IDs are rejected. This validates structural/numeric integrity,
not anatomical plausibility, correct signing, class semantics or diversity.

## Reproduce and inspect (no training)

From this repository:

```sh
python3 -B validate_dataset.py
python3 -B train_sign_model.py --validate-only
python3 -B -m unittest discover -s tests -v
```

Outputs: `samples.csv`, `validation_report.json`, `quarantine.json`.
The report accounts for EVERY original physical row, includes source and output
hashes, class counts, duplicate references and rejection reasons. Quarantine retains
exact raw text including its line terminator. The legacy format is explicitly
headerless and single-line-per-sample; a header or malformed multiline CSV is not
silently interpreted as data. Invalid UTF-8 aborts migration explicitly.

Outputs contain no run timestamp, absolute source path or random ID; identical
source bytes produce byte-identical outputs. Reruns verify existing outputs.
The six original classes must remain; extra valid classes are allowed.

## Collector/trainer consistency

The collector now uses the SAME schema and validation helpers and writes only to
`data/collected/samples-v1.csv`; it never appends to the original dataset or clean
migration. Each saved sample gets a UUID, observed collection timestamp and session
ID. Participant/handedness/conditions remain unknown unless actually recorded.
Each accepted save is flushed to disk. This writer is for one collector process;
concurrent collection into one file is not supported. Diversity controls, camera
quality assessment and multi-label UI are deferred to Stage C.

The trainer reads feature columns explicitly, never includes metadata as features,
and rejects malformed/headerless input and missing original classes. `--validate-only`
does not import ML libraries or fit/save any model. Its existing RF training algorithm
is retained for future use, but requires a NEW `--output-dir`; original artifact
paths cannot be overwritten. Row-split results are exploratory, not independent-user
performance. No training or promotion occurs in Stage B.

The second repository is preserved unchanged and is not the canonical repaired
dataset toolchain. Existing Flask and React consumers remain unchanged.
