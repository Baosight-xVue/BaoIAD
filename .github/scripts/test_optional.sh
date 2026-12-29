#!/usr/bin/env bash
# A missing SDK or checkpoint must not turn a required case into a green skip.
set -euo pipefail
case "$1" in
  models)
    expected=32
    python -c 'from importlib.metadata import version; assert version("open-clip-torch") == "2.24.0"'
    cases=(
      tests/test_datasets/test_glass_dataset.py
      tests/test_utils/test_glass_alignment_guards.py
      tests/test_models/test_detectors/test_{uflow,dinomaly,adaclip,anovl}.py
      tests/test_models/test_detectors/test_anomalyclip.py::TestAnomalyCLIPDetector
    )
    ;;
  deployment)
    expected=12
    cases=(
      tests/test_deploy_backends.py::test_real_coreml_package_export_when_sdk_is_installed
      tests/test_deploy_backends.py::test_real_paddle_reloads_ordered_graph_and_default_pooling
      tests/test_deploy_backends.py::test_real_tiny_onnx_lifecycle_when_optional_sdks_are_installed
      tests/test_deploy_backends.py::test_real_tiny_openvino_lifecycle_when_optional_sdks_are_installed
      tests/test_deploy_bundle.py::test_onnx_component_preserves_two_actual_inputs
      tests/test_deploy_bundle.py::test_onnx_cpu_optimization_survives_profiled_bundle_reload
      tests/test_deploy_extensions.py::test_anomalyclip_ir_operators_reject_bad_inputs
      tests/test_deploy_network_blocks.py::test_openvino_component_reload_and_scope
      tests/test_deploy_pooling.py::test_real_pool_export_supports_dynamic_batch_and_records_lowering
      tests/test_deploy_transport.py::test_real_onnx_frozen_resize_constant_supports_dynamic_batch_when_available
      tests/test_deploy_transport.py::test_real_onnx_structured_transport_supports_dynamic_batch_when_available
    )
    ;;
  *) exit 2 ;;
esac

report=$(mktemp)
trap 'rm -f "$report"' EXIT
python -m pytest -v -rs --tb=short --junitxml="$report" "${cases[@]}"
python - "$report" "$expected" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
skipped = [c.get("name") for c in cases if c.find("skipped") is not None]
if skipped or len(cases) < int(sys.argv[2]):
    raise SystemExit(f"Expected at least {sys.argv[2]} tests, got {len(cases)}, skipped {skipped}")
PY
