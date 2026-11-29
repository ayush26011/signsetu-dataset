"""Collection decisions and exclusive per-session storage, independent of camera UI."""
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from .dataset import append_samples, json_bytes, label_error, make_record, sha256
from .features import coordinates, extract_features, features_from_record
from .quality import duplicate_of, missing_metadata, quality_report
from .schema import SCHEMA_VERSION, UNKNOWN


class CollectorSession:
    def __init__(self, root, participant, labels, camera_info, conditions=UNKNOWN,
                 interval=0.75, duplicate_threshold=0.008, min_span=0.05, references=(), session_id=None):
        if label_error(participant):
            raise ValueError("Supply a real pseudonymous participant code (not unknown)")
        if not labels or any(label_error(x) for x in labels) or len(set(labels)) != len(labels):
            raise ValueError("Labels must be valid, distinct, explicitly supplied")
        if not math.isfinite(interval) or interval < 0.1 or not math.isfinite(duplicate_threshold) or duplicate_threshold < 0:
            raise ValueError("Invalid interval/duplicate threshold")
        if not math.isfinite(min_span) or min_span <= 0:
            raise ValueError("Invalid min_span")
        if not camera_info or camera_info == UNKNOWN:
            raise ValueError("Actual camera information is required")
        self.participant, self.labels = participant, list(labels)
        if session_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", session_id):
            raise ValueError("Session ID must be a safe 1-64 character code")
        self.session_id = session_id if session_id is not None else uuid4().hex
        self.camera_info, self.conditions = camera_info, conditions
        self.interval, self.threshold, self.min_span = interval, duplicate_threshold, min_span
        self.references = [(r, features_from_record(r)) for r in references]
        self.records, self.last_attempt, self.last_accepted = [], None, None
        self.last_status = "PAUSED"
        # Validate metadata before touching the filesystem.
        make_record([0] * 42, labels[0], "metadata-validation", participant_id=participant,
                    session_id=self.session_id, camera_id=camera_info, collection_conditions=conditions)
        self.path = Path(root) / ("session-" + self.session_id)
        self.path.mkdir(parents=True, exist_ok=False)
        self.write_new("session.json", {"session_id": self.session_id, "participant_id": participant,
            "created_at": datetime.now(timezone.utc).isoformat(), "schema_version": SCHEMA_VERSION,
            "labels": labels, "camera_info": camera_info, "conditions": conditions,
            "mirrored_input": True, "interval_seconds": interval, "duplicate_rms": duplicate_threshold,
            "min_hand_span": min_span, "gesture_type": "unverified_single_frame",
            "reference_sample_count": len(self.references)})

    def write_new(self, name, value):
        with (self.path / name).open("xb") as f:
            f.write(json_bytes(value))

    def event(self, value):
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def capture(self, landmarks, label, handedness, hand_count=1, now=None):
        tick = time.monotonic() if now is None else now
        if self.last_attempt is not None and tick - self.last_attempt < self.interval:
            self.last_status = "SAMPLING_INTERVAL"
            return None
        self.last_attempt = tick
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            if label not in self.labels:
                raise ValueError("LABEL_NOT_SELECTED")
            if hand_count != 1:
                raise ValueError("NO_HAND" if hand_count == 0 else "MULTIPLE_HANDS: single-hand schema only")
            features = extract_features(landmarks, self.min_span)
            sample = make_record(features, label, uuid4().hex, participant_id=self.participant,
                session_id=self.session_id, collected_at=stamp, handedness=handedness,
                camera_id=self.camera_info, collection_conditions=self.conditions)
            missing = missing_metadata(sample)
            if missing:
                raise ValueError("MISSING_REQUIRED_METADATA:" + ",".join(missing))
            duplicate = duplicate_of(features, self.references, self.threshold)
            if duplicate:
                self.last_status = duplicate["kind"].upper()
                self.event({"timestamp": stamp, "status": "rejected", "label": label, "reason": self.last_status, "match": duplicate})
                return None
        except ValueError as exc:
            self.last_status = str(exc)
            self.event({"timestamp": stamp, "status": "rejected", "label": label, "reason": str(exc)})
            return None
        # Provenance is written first: incomplete attempts are never silently lost.
        self.event({"timestamp": stamp, "status": "candidate", "sample_id": sample["sample_id"],
                    "landmarks": coordinates(landmarks), "label": label, "handedness": handedness})
        append_samples(self.path / "samples.csv", [sample])
        self.records.append(sample)
        self.references.append((sample, features))
        self.last_accepted = tick
        self.last_status = "SAVED"
        self.event({"timestamp": stamp, "status": "saved", "sample_id": sample["sample_id"]})
        return sample

    def finish(self):
        report = quality_report(self.records, self.threshold)
        report["session_files_sha256"] = {name: sha256((self.path / name).read_bytes())
            for name in ("session.json", "samples.csv", "events.jsonl") if (self.path / name).exists()}
        self.write_new("quality_report.json", report)
