"""Strict CSV IO. No imputation, relabelling, deduplication, or model imports."""

import csv
import hashlib
import io
import json
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

from .schema import COLUMNS, FEATURE_COLUMNS, SCHEMA_VERSION, UNKNOWN


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def label_error(label):
    if not label or label != label.strip():
        return "label must be nonempty with no surrounding whitespace"
    if len(label) > 128 or any(unicodedata.category(c).startswith("C") for c in label):
        return "label contains control characters or exceeds 128 characters"
    if label.casefold() in {"nan", "none", "null", "unknown"}:
        return "label is a reserved missing-value token"
    if any(marker in label for marker in ("<<<<<<<", "=======", ">>>>>>>")):
        return "label contains a Git conflict marker"
    return None


def feature_errors(values):
    if len(values) != len(FEATURE_COLUMNS):
        return [f"expected 42 features, found {len(values)}"]
    errors = []
    for name, value in zip(FEATURE_COLUMNS, values):
        try:
            number = float(value)
        except (ValueError, TypeError):
            errors.append(f"{name}: nonnumeric value {value!r}")
            continue
        if not math.isfinite(number):
            errors.append(f"{name}: nonfinite value {value!r}")
    return errors


def make_record(values, label, sample_id, **metadata):
    errors = feature_errors(values)
    issue = label_error(label)
    if issue:
        errors.append(issue)
    if errors:
        raise ValueError("; ".join(errors))
    record = {key: UNKNOWN for key in COLUMNS}
    record.update(schema_version=SCHEMA_VERSION, sample_id=sample_id, label=label)
    if set(metadata) - set(COLUMNS[:11]):
        raise ValueError("unknown metadata field")
    record.update(metadata)
    record.update(zip(FEATURE_COLUMNS, map(str, values)))
    validate_record(record)
    return record


def validate_record(record):
    if set(record) != set(COLUMNS):
        raise ValueError("record columns do not match schema")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("incompatible schema_version")
    errors = feature_errors([record[key] for key in FEATURE_COLUMNS])
    issue = label_error(record["label"])
    if issue:
        errors.append(issue)
    for key in COLUMNS[:11]:
        value = record[key]
        if not isinstance(value, str) or not value or value != value.strip() or any(unicodedata.category(c).startswith("C") for c in value):
            errors.append(f"{key}: expected nonempty text without surrounding whitespace/control characters")
    if record["sample_id"] == UNKNOWN:
        errors.append("sample_id must be known")
    if record["handedness"] not in {UNKNOWN, "left", "right"}:
        errors.append("handedness must be left, right or unknown")
    if record["collected_at"] != UNKNOWN:
        try:
            timestamp = datetime.fromisoformat(record["collected_at"].replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("timezone required")
        except (ValueError, TypeError):
            errors.append("collected_at must be ISO-8601 with timezone or unknown")
    if record["source_sha256"] != UNKNOWN and not re.fullmatch(r"[0-9a-f]{64}", record["source_sha256"]):
        errors.append("source_sha256 must be lowercase SHA-256 or unknown")
    if record["source_row"] != UNKNOWN and not re.fullmatch(r"[1-9][0-9]*", record["source_row"]):
        errors.append("source_row must be a positive integer or unknown")
    if record["collection_conditions"] != UNKNOWN:
        try:
            conditions = json.loads(record["collection_conditions"], parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if not isinstance(conditions, dict):
                raise ValueError("object required")
        except (ValueError, TypeError):
            errors.append("collection_conditions must be a JSON object or unknown")
    if errors:
        raise ValueError("; ".join(errors))


def csv_bytes(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for record in records:
        validate_record(record)
        writer.writerow(record)
    return stream.getvalue().encode("utf-8")


def load_dataset(path):
    """Read only canonical headered CSV; fail closed on ANY invalid record."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        # DictReader skips blank records; reject them explicitly instead.
        for number, row in enumerate(csv.reader(stream, strict=True), 1):
            if len(row) != len(COLUMNS):
                raise ValueError(f"CSV row {number}: expected {len(COLUMNS)} fields, found {len(row)}")
        stream.seek(0)
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("CSV header does not match documented v1 schema; migrate legacy CSV first")
        records, ids = [], set()
        for row in reader:
            validate_record(row)
            if row["sample_id"] in ids:
                raise ValueError(f"duplicate sample_id: {row['sample_id']}")
            ids.add(row["sample_id"])
            records.append(row)
    if not records:
        raise ValueError("dataset has no samples")
    return records


def migrate_legacy(source):
    """Legacy format is explicitly headerless, one sample per physical line."""
    data = Path(source).read_bytes()
    source_hash = sha256(data)
    records, ledger, quarantine = [], [], []
    seen = {}
    counts = Counter()
    for row_number, raw in enumerate(data.decode("utf-8").splitlines(keepends=True), 1):
        line = raw.rstrip("\r\n")
        entry = {"source_row": row_number, "raw_sha256": sha256(raw.encode("utf-8"))}
        errors = []
        if line.startswith(("<<<<<<<", "=======", ">>>>>>>")):
            errors.append("unresolved Git conflict marker")
        try:
            row = next(csv.reader([line], strict=True))
            if len(row) != 43:
                errors.append(f"expected 43 CSV fields (42 features + label), found {len(row)}")
            else:
                errors.extend(feature_errors(row[:-1]))
                issue = label_error(row[-1])
                if issue:
                    errors.append(issue)
        except (csv.Error, StopIteration) as exc:
            errors.append(f"invalid CSV record: {exc}")
        if errors:
            entry.update(status="quarantined", reasons=errors)
            quarantine.append({**entry, "raw_text": raw})
        else:
            record = make_record(row[:-1], row[-1], f"legacy:{source_hash}:{row_number}", source_sha256=source_hash, source_row=str(row_number))
            key = tuple(float(v) for v in row[:-1])
            entry.update(status="preserved", sample_id=record["sample_id"], label=row[-1], duplicate_features_of_row=seen.get(key))
            seen.setdefault(key, row_number)
            records.append(record)
            counts[row[-1]] += 1
        ledger.append(entry)
    clean = csv_bytes(records)
    report = {
        "schema_version": SCHEMA_VERSION, "feature_count": 42,
        "source_sha256": source_hash, "clean_sha256": sha256(clean),
        "total_original_rows": len(ledger), "preserved_samples": len(records),
        "quarantined_rows": len(quarantine), "class_counts": dict(sorted(counts.items())),
        "duplicate_feature_rows_preserved": sum(e.get("duplicate_features_of_row") is not None for e in ledger),
        "legacy_metadata": "unknown; no user/session/handedness/time inferred",
        "rows": ledger,
    }
    return clean, json_bytes(report), json_bytes(quarantine)


def append_samples(path, records):
    """Single-writer collector: validate entire batch and existing schema first."""
    import os
    path = Path(path)
    records = list(records)
    if not records:
        return
    existing = load_dataset(path) if path.exists() else []
    ids = {r["sample_id"] for r in existing}
    for record in records:
        validate_record(record)
        if record["sample_id"] in ids:
            raise ValueError("duplicate sample_id")
        ids.add(record["sample_id"])
    payload = csv_bytes(records).decode("utf-8")
    if existing:
        if not path.read_bytes().endswith(b"\n"):
            raise ValueError("existing CSV must end with newline before append")
        payload = payload.split("\n", 1)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if existing else "x", encoding="utf-8", newline="") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
