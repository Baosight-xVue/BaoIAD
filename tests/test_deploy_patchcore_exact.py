"""Offline regression gates for the opt-in PatchCore profile."""

import pytest

from baoiad.deploy.bundle import export_bundle
from baoiad.deploy.cli import parser
from baoiad.deploy.patchcore_exact import operator_library, _SITES


def test_standard_is_default():
    args = [
        "export",
        "--config",
        "cfg.py",
        "--method",
        "patchcore",
        "--output",
        "bundle",
        "--format",
        "onnx",
    ]
    assert parser().parse_args(args).onnx_mode == "standard"
    assert parser().parse_args(args + ["--onnx-mode", "exact"]).onnx_mode == "exact"
    assert len(_SITES) == 43 and sum(_SITES.values()) == 38


@pytest.mark.parametrize(
    "change",
    [
        dict(format="torch"),
        dict(method="stfpm"),
        dict(device="cuda"),
        dict(precision="fp16"),
        dict(dynamic_batch=True),
        dict(capture_batch_size=2),
        dict(capture_batch_profiles=[1, 2]),
        dict(onnx_cpu_optimization_level="all"),
    ],
)
def test_invalid_profile_rejected_before_capture(tmp_path, change):
    args = dict(method="patchcore", format="onnx", onnx_mode="exact")
    args.update(change)
    with pytest.raises(ValueError, match="Exact mode requires"):
        export_bundle("cfg.py", None, tmp_path / "bundle", **args)
    assert not (tmp_path / "bundle").exists()


def test_explicit_library_required(tmp_path, monkeypatch):
    monkeypatch.delenv("BAOIAD_PATCHCORE_OP", raising=False)
    with pytest.raises(ValueError, match="BAOIAD_PATCHCORE_OP"):
        operator_library()
    path = tmp_path / "op.so"
    path.write_bytes(b"test")
    monkeypatch.setenv("BAOIAD_PATCHCORE_OP", str(path))
    with pytest.raises(ValueError, match="SHA256"):
        operator_library("bad")
