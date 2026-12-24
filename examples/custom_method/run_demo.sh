#!/usr/bin/env bash
set -euo pipefail

example_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
repo_root="$(CDPATH= cd -- "$example_dir/../.." && pwd)"
python_bin="${PYTHON_BIN:-python}"

cd "$repo_root"
"$python_bin" examples/custom_method/make_demo_data.py
"$python_bin" tools/test.py examples/custom_method/demo_config.py \
  --cpu \
  --offline \
  --work-dir work_dirs/custom_method_demo
"$python_bin" examples/custom_method/verify_demo.py
