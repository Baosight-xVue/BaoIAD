"""Run a single final Test from an existing independent RD freeze."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baoiad.independent_training import evaluate_frozen_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train_work_dir')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    print(evaluate_frozen_test(args.train_work_dir, offline=args.offline))


if __name__ == '__main__':
    main()
