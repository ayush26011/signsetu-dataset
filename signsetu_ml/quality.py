"""Non-destructive quality reporting; thresholds are collection targets, not accuracy."""
import math
from collections import Counter
from .features import features_from_record
from .schema import LEGACY_CLASSES, UNKNOWN

NEW_REQUIRED = ("participant_id", "session_id", "collected_at", "handedness", "camera_id")


def missing_metadata(record):
    return [key for key in NEW_REQUIRED if record.get(key, UNKNOWN) == UNKNOWN]


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / 42)


def duplicate_of(features, references, threshold=0.008):
    """Nearest match across labels; flag cross-label ambiguity too."""
    best = None
    for record, prior in references:
        rms = distance(features, prior)
        if rms <= threshold and (best is None or rms < best["rms"]):
            best = {"sample_id": record["sample_id"], "label": record["label"], "rms": rms,
                    "kind": "exact_duplicate" if rms == 0 else "near_duplicate"}
    return best


def quality_report(records, threshold=0.008, target_per_class=50):
    if not math.isfinite(threshold) or threshold < 0 or target_per_class <= 0:
        raise ValueError("invalid quality thresholds")
    records = list(records)
    counts = Counter(r["label"] for r in records)
    issues, prior = [], []
    participants, sessions = set(), set()
    for r in records:
        item = {"sample_id": r["sample_id"], "label": r["label"], "issues": []}
        missing = missing_metadata(r)
        if missing:
            item["issues"].append({"missing_metadata": missing, "legacy": r["sample_id"].startswith("legacy:")})
        try:
            features = features_from_record(r)
            duplicate = duplicate_of(features, prior, threshold)
            if duplicate:
                item["issues"].append({**duplicate, "cross_label": duplicate["label"] != r["label"]})
            prior.append((r, features))
        except ValueError as exc:
            item["issues"].append({"invalid_features": str(exc)})
        if item["issues"]:
            issues.append(item)
        if r["participant_id"] != UNKNOWN:
            participants.add(r["participant_id"])
        if r["session_id"] != UNKNOWN:
            sessions.add(r["session_id"])
    expected = sorted(LEGACY_CLASSES | set(counts))
    return {"samples": len(records), "class_counts": dict(sorted(counts.items())),
            "class_targets": {c: {"count": counts[c], "below_target": counts[c] < target_per_class} for c in expected},
            "max_min_present_class_ratio": max(counts.values()) / min(counts.values()) if counts else None,
            "known_participants": len(participants), "known_sessions": len(sessions),
            "near_duplicate_rms_threshold": threshold, "target_per_class": target_per_class,
            "suspicious_samples": issues, "samples_removed": 0,
            "limitations": "Single-frame geometry only; no signing correctness, blur/lighting assurance or dynamic recognition. Targets are not completed collection."}
