# Team data collection

Run commands from `signsetu_dataset/signsetu-dataset`, the active ML repository. Nothing here changes the running website or production model. Collection starts ONLY when you explicitly run `collect` and press SPACE. No images or videos are saved; canonical features, landmark provenance and rejection events are stored locally.

## Setup

Use a separate environment on a desktop with a working webcam and GUI. Do not install these requirements into the running backend environment. `requirements-team.txt` preserves existing ML package versions but selects **only opencv-contrib-python 4.12.0.88**, which provides both MediaPipe's contrib dependency and desktop preview. The original requirements use headless OpenCV and are unsuitable for the GUI collector. Never install headless/main/contrib variants together: they share `cv2`.

```sh
python3 -m venv .venv-team
source .venv-team/bin/activate
python -m pip install -r requirements-team.txt
python -m pip check
python -c "import cv2, mediapipe, sklearn; print(cv2.__version__, mediapipe.__version__, sklearn.__version__)"
python team_data.py --help
```

On Windows use `py -3.11 -m venv .venv-team` and `.venv-team\Scripts\activate` in Command Prompt. Python 3.11 is a suggested compatibility target, not a tested Windows installation. Use a MediaPipe 0.10.9 supported wheel/platform; stop and report install errors instead of upgrading packages silently. Platform-specific setup results and limitations are in the Stage I report. Freeze the successfully verified environment with `python -m pip freeze > team-environment.txt` for team review. Do not commit virtual environments.

### Setup verification limits from Stage I

A fresh macOS Python 3.9 environment installed this profile and passed `pip check`. The machine's separate Python 3.11 launcher could not create a working venv (`encodings` missing); no existing interpreter was modified. The fresh native MediaPipe blank-frame probe did not finish within approximately 80 seconds and was terminated; physical collection in that environment is **not verified**. Existing-environment regression tests pass. On a teammate machine, verify imports and a short explicit webcam session before committing to a collection run; report any native initialization hang. Software test success does not prove webcam reliability.

## Agree on participants and signs

Use a pseudonymous participant ID such as `p01`, never a name/email. The SAME person MUST retain the SAME ID across all sessions and branches. Assign distinct session codes for separate recording sessions; a session may contain multiple labels, but the simple command below collects one label. Codes allow letters, digits, underscore and hyphen, max 64 characters. Existing sessions/contributions cannot be overwritten. No metadata is inferred for legacy samples.

`config/team_labels.json` enables hello, namaste, help and ok as the four user-verified gestures. thankyou and the sixth original model label remain explicitly excluded. New agreed gestures go in `additional_labels` through a reviewed configuration PR; this makes them collectable, not verified or production-supported. All contributors must re-export with the same registry before combining. Do not rename labels to resolve prediction mistakes. Labels needing motion or two hands are outside the current single-frame/single-hand model; do not represent a partial gesture as a complete sample.

## Collect (requires you at the camera)

Stop the website camera first; never open the same camera in two processes. This tool does not stop any server.

```sh
python team_data.py collect --participant p01 --session day01-hello --label hello --samples 50 --camera 0 --conditions '{"lighting":"daylight","background":"plain"}'
```

Replace conditions with real observations; Windows Command Prompt users can omit `--conditions` (recorded as unknown) or escape JSON double quotes. Repeat with `namaste`, `help`, `ok`, each using a fresh session code. `--samples` is a target of **accepted** samples, not raw frames. SPACE starts/pauses, S requests one sample, Q saves and exits early. The window shows skeleton, selected label, quality decisions and counts. N/P is available for the original multi-label collector. Automatically finishes at target; insufficient valid frames do not become zero-filled data.

Stage C sampling interval (0.75 seconds), duplicate RMS threshold (0.008), finite/in-frame 21-landmark checks, minimum hand span, handedness confidence and single-hand checks are preserved. Stored 42 features use `signsetu.landmarks.xy-wrist.v1`; input is mirrored once and wrist subtraction happens once. Vary real position, distance, angle, background, lighting and handedness deliberately across sessions. Hundreds of consecutive held frames are not diverse data. Geometric checks cannot verify signing correctness or guarantee lighting/blur quality; a teammate should review the demonstrated sign before collecting.

## Validate and export

```sh
python team_data.py inspect data/collected/team/p01/session-day01-hello/samples.csv
python team_data.py export data/collected/team/p01/session-day01-hello
python team_data.py validate data/contributions/p01/day01-hello
```

`inspect` reports every logical CSV record with validation errors and exits nonzero if any fail. Export refuses a corrupt/incomplete session rather than silently dropping its records. Quit before reaching the target is allowed when saved samples are valid; the export reports actual count. Never edit original samples to fill metadata. A session with no accepted samples cannot be exported.

Each contribution contains `samples.csv`, `session.json`, `labels.json`, `quality.json`, `validation.json`, and a SHA-256 `manifest.json`. Participant/session/timestamp/handedness/conditions/schema remain in each CSV row. Per-sample validation status and quality checks are in the ledger; duplicates/suspicious items are in quality reports. Feature values are potentially sensitive biometric-derived data: obtain participant consent, use access-controlled team storage and agree on retention.

```text
data/collected/team/p01/session-day01-hello/   # local working session, ignored
  samples.csv  session.json  events.jsonl  quality_report.json
data/contributions/p01/day01-hello/          # immutable exported contribution
  samples.csv  session.json  labels.json  quality.json  validation.json  manifest.json
data/team-combined/team-v1/                 # generated merged version, ignored
experiments/team/candidate-v1/              # experimental bundle, ignored
```

## Git workflow (instructions only; no branches were created/pushed)

Keep reviewed production code on `main`; maintain integration on `development`. The maintainer creates `development` once if absent. Each teammate starts from the latest integration branch and works on a unique branch:

```sh
git status --short
git switch development
git pull --ff-only
git switch -c data/p01-day01-hello
python team_data.py validate data/contributions/p01/day01-hello
git add data/contributions/p01/day01-hello
git diff --cached --stat
git status --short
git commit -m "Add validated p01 day01 hello contribution"
git push -u origin data/p01-day01-hello
```

Start only with a clean/understood worktree; never reset or stash another person's changes blindly. Open a PR into `development`. Review manifest hashes, identities, counts and label definitions before merge. Do not resolve dataset conflicts by accepting one side or editing CSV records; preserve separate session directories and investigate identity collisions. Production promotion is a separate reviewed PR/action after explicit approval, not a side effect of merging data.

Never use `git add .` for contributions. Do not commit secrets, `.env`, virtual environments, caches, temporary files or webcam media. Existing ML `.gitignore` contains pre-existing conflict markers; Stage I preserves them and appends explicit local-output ignores. Review ignore hygiene in a separate cleanup instead of assuming all files are protected.

For growing data use a reviewed Git LFS policy or private shared storage with the same immutable paths and manifests. GitHub requires LFS for individual files beyond its normal 100 MiB limit; avoid rewriting existing history automatically. Candidate pickle bundles must come only from trusted maintainers; a checksum is integrity protection, not authentication. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/adding-a-file-to-a-repository?platform=linux), [MediaPipe 0.10.9 distributions](https://pypi.org/project/mediapipe/0.10.9/).
