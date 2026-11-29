"""Canonical v1 geometry for collection, training preparation and future inference.

Input is 21 MediaPipe landmarks from an already horizontally mirrored frame.
Output order: x0-xw,y0-yw,...,x20-xw,y20-yw. No scale/rotation/handedness
canonicalization: those would change the existing model's input contract.
"""
import math
from numbers import Real
from .dataset import feature_errors, validate_record
from .schema import FEATURE_COLUMNS, SCHEMA_VERSION


class FeatureError(ValueError):
    pass


def coordinates(landmarks):
    if landmarks is None:
        raise FeatureError("NO_HAND")
    points = getattr(landmarks, "landmark", landmarks)
    try:
        points = list(points)
    except TypeError as exc:
        raise FeatureError("INVALID_LANDMARKS") from exc
    if len(points) != 21:
        raise FeatureError(f"LANDMARK_COUNT: expected 21, got {len(points)}")
    result = []
    for i, point in enumerate(points):
        try:
            x, y = (point["x"], point["y"]) if isinstance(point, dict) else (point.x, point.y)
            z = point.get("z") if isinstance(point, dict) else getattr(point, "z", None)
        except (KeyError, AttributeError) as exc:
            raise FeatureError(f"MISSING_COORDINATE:{i}") from exc
        for value in (x, y) + (() if z is None else (z,)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise FeatureError(f"INVALID_COORDINATE:{i}")
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise FeatureError(f"OUT_OF_FRAME:{i}")
        result.append({"x": float(x), "y": float(y), **({"z": float(z)} if z is not None else {})})
    return result


def extract_features(landmarks, min_span=0.05):
    """Reject incomplete/off-frame/tiny hands; min_span is a collection heuristic."""
    if not math.isfinite(min_span) or min_span <= 0:
        raise ValueError("min_span must be positive and finite")
    points = coordinates(landmarks)
    span = max(max(p[c] for p in points) - min(p[c] for p in points) for c in ("x", "y"))
    if span < min_span:
        raise FeatureError("LOW_QUALITY: hand extent too small or collapsed")
    wrist = points[0]
    return validate_features(tuple(p[c] - wrist[c] for p in points for c in ("x", "y")))


def validate_features(values):
    values = tuple(values)
    errors = feature_errors(values)
    if errors:
        raise FeatureError("; ".join(errors))
    result = tuple(float(v) for v in values)
    if result[:2] != (0.0, 0.0):
        raise FeatureError("SCHEMA_MISMATCH: wrist-relative origin must be zero")
    if any(abs(v) > 1 for v in result):
        raise FeatureError("SCHEMA_MISMATCH: relative coordinates outside [-1,1]")
    return result


def features_from_record(record):
    validate_record(record)
    # Stored features are already relative. Do not subtract/normalize again.
    return validate_features(record[key] for key in FEATURE_COLUMNS)


def prepare_training_input(records):
    """No model fitting, no reshuffling, no mutation or imputation."""
    records = list(records)
    return [features_from_record(r) for r in records], [r["label"] for r in records]
