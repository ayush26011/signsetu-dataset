"""Read-only input analysis with exclusive, new quality-report output."""
import argparse
from pathlib import Path
from signsetu_ml.dataset import json_bytes, load_dataset, sha256
from signsetu_ml.quality import quality_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', type=Path)
    parser.add_argument('--report', required=True, type=Path, help='New JSON file, never overwritten')
    parser.add_argument('--near-duplicate-rms', type=float, default=0.008)
    parser.add_argument('--target-per-class', type=int, default=50)
    args = parser.parse_args()
    records = [r for path in args.datasets for r in load_dataset(path)]
    report = quality_report(records, args.near_duplicate_rms, args.target_per_class)
    report['source_hashes'] = [sha256(path.read_bytes()) for path in args.datasets]
    report['duplicate_sample_ids'] = sorted({r['sample_id'] for r in records if sum(x['sample_id'] == r['sample_id'] for x in records) > 1})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('xb') as f:
        f.write(json_bytes(report))
    print(f"Reported {len(records)} samples and {len(report['suspicious_samples'])} suspicious samples; no input changed.")


if __name__ == '__main__':
    main()
