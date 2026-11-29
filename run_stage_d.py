"""Train a separate Stage D experiment; production model is never promoted."""
import argparse
import re
from pathlib import Path
from signsetu_ml.dataset import json_bytes
from signsetu_ml.experiment import run_experiment

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='stage-d-v1', help='NEW folder name under experiments/')
    args = parser.parse_args()
    if not re.fullmatch(r'stage-d-[a-zA-Z0-9_-]+',args.run_name):
        parser.error('run-name must start stage-d- and contain only letters, digits, _ or -')
    output = ROOT/'experiments'/args.run_name
    result = run_experiment(ROOT/'data/clean/legacy-v1/samples.csv',ROOT/'sign_model.pkl',ROOT/'label_encoder.pkl',output)
    (output/'reports/summary.json').write_bytes(json_bytes(result))
    print(json_bytes({k:v for k,v in result.items() if k!='metrics'}).decode())


if __name__ == '__main__':
    main()
