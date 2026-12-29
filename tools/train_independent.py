"""Train the supported BaoIAD RD recipe prospectively on Train normals until its fixed final epoch."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baoiad.independent_training import train_fixed_last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--categories', nargs='+', required=True)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    print(train_fixed_last(args.config, args.data_root, args.categories, args.work_dir, offline=args.offline))


if __name__ == '__main__':
    main()
