"""Strict schema ingestion. Stage B uses --validate-only; no model is retrained."""
import argparse
import json
from collections import Counter
from pathlib import Path
from signsetu_ml.dataset import load_dataset
from signsetu_ml.schema import FEATURE_COLUMNS, LEGACY_CLASSES
from signsetu_ml.features import prepare_training_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "data/clean/legacy-v1/samples.csv")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Required for training; must not exist. Original model pair is never overwritten.")
    args = parser.parse_args()
    records = load_dataset(args.dataset)
    feature_rows, labels = prepare_training_input(records)
    counts = Counter(r["label"] for r in records)
    if not LEGACY_CLASSES.issubset(counts):
        raise ValueError("dataset is missing registered legacy classes; refusing silent class loss")
    print(json.dumps({"samples": len(records), "features": len(FEATURE_COLUMNS), "classes": dict(sorted(counts.items()))}, sort_keys=True))
    if args.validate_only:
        return
    if args.output_dir is None or args.output_dir.exists():
        parser.error("training requires --output-dir pointing to a NEW directory")

    # Existing RF algorithm retained. Grouped evaluation/model selection belongs
    # to Stage C/D. This row split must not be called independent-user accuracy.
    import numpy as np
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder

    X = np.array(feature_rows, dtype=np.float64)
    y = labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("Exploratory row-split accuracy (NOT independent-user evaluation):", model.score(X_test, y_test))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, args.output_dir / "sign_model.pkl")
    joblib.dump(le, args.output_dir / "label_encoder.pkl")
    print("Candidate pair saved; NOT promoted. Versioned evaluation is pending Stage C/D.")


if __name__ == "__main__":
    main()
