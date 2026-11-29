"""Dataset v1: exact legacy geometry plus explicit provenance and metadata."""

SCHEMA_VERSION = "signsetu.landmarks.xy-wrist.v1"
FEATURE_COLUMNS = tuple(f"lm_{i:02d}_{axis}" for i in range(21) for axis in ("x", "y"))
METADATA_COLUMNS = (
    "schema_version", "sample_id", "label", "participant_id", "session_id",
    "collected_at", "handedness", "camera_id", "collection_conditions",
    "source_sha256", "source_row",
)
COLUMNS = METADATA_COLUMNS + FEATURE_COLUMNS
UNKNOWN = "unknown"
LEGACY_CLASSES = frozenset(("hello", "namaste", "ok", "help", "thankyou", "fuck off"))
