"""Reproducible legacy migration. Existing outputs are verified, never overwritten."""
import argparse
import json
from pathlib import Path
from signsetu_ml.dataset import migrate_legacy
from signsetu_ml.schema import LEGACY_CLASSES

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "sign_data.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/clean/legacy-v1")
    args = parser.parse_args()
    clean, report, quarantine = migrate_legacy(args.source)
    summary = json.loads(report)
    if not LEGACY_CLASSES.issubset(summary["class_counts"]):
        raise ValueError("migration would lose one or more registered legacy classes")
    outputs = {"samples.csv": clean, "validation_report.json": report, "quarantine.json": quarantine}
    for name, data in outputs.items():
        target = args.output_dir / name
        if target.resolve() == args.source.resolve():
            raise ValueError("output may not overwrite source")
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"refusing to overwrite different output: {target}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        target = args.output_dir / name
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(data)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
