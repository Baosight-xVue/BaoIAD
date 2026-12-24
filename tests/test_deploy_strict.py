"""Offline safeguards for complete and attributed, per-image validation."""
from types import SimpleNamespace

import numpy as np
import pytest

from baoiad.deploy.strict import CallTrace, capture, check_predictions, fingerprint, strict_pair

pytestmark = pytest.mark.offline


def test_fingerprint_includes_sign_shape_and_width():
    token = fingerprint(np.float32(0))
    assert token != fingerprint(np.float32(-0.0))
    assert token != fingerprint(np.float64(0))
    assert token != fingerprint(np.array([0], np.float32))
    a = np.arange(15).reshape(3, 5).T
    assert fingerprint(a) == fingerprint(a.copy(order="C"))


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan, np.array([]), "bad", None])
def test_invalid_prediction(bad):
    with pytest.raises(ValueError):
        fingerprint(bad)


@pytest.mark.parametrize("ids,fields", [
    (["a", "a"], ["pred_score"]),
    (["b"], ["pred_score"]),
    (["a"], ["pred_score", "pred_anomaly_map"]),
    (["a"], []),
    (["a"], ["pred_score", "pred_score"]),
])
def test_coverage_rejected(ids, fields):
    with pytest.raises(ValueError):
        check_predictions([dict(input_id="a", pred_score=0)], ids, fields)


def test_call_trace_rejects_count_without_batch_coverage():
    totals = {"encoder": 4}
    trace = CallTrace(totals, ["encoder"])
    trace(["a"])
    totals["encoder"] += 3
    trace(["b"])
    assert not trace.finish(["a", "b"])
    with pytest.raises(ValueError):
        trace.finish(["a", "c"])
    totals["encoder"] += 1
    with pytest.raises(ValueError):
        trace.finish(["a", "b"])


def test_capture_does_not_leak_on_error():
    native = SimpleNamespace()
    with pytest.raises(RuntimeError):
        with capture(native):
            with capture(native):
                pytest.fail("nested capture")
    assert not hasattr(native, "_validation_observer")


class PairMember:
    def __init__(self, fmt):
        self.root = fmt
        self.metadata = dict(format=fmt, method="example", detector_type="Detector",
                             source_checkpoint_sha256="checkpoint", inference_contract_sha256="contract")
        self.native = SimpleNamespace(model=object())
        self.graph_calls = {"encoder": 0}
        self.negative_zero = False

    def predict(self, records, batch_size):
        observer = getattr(self.native, "_validation_observer")
        rows = []
        for i, record in enumerate(records):
            key = record.get("img_path", f"array:{i}")
            if observer:
                self.graph_calls["encoder"] += 1
                observer([key])
            rows.append(dict(input_id=key, pred_score=np.float32(-0.0 if self.negative_zero else 0.0)))
        return rows


def _check(left, right, **kw):
    return strict_pair(left, right, kw.get("source", [np.zeros((1, 2))]),
                       fields=["pred_score"], required=["encoder"], batch_size=1, reference_batch_size=1)


def test_strict_pair_array_offline():
    a, b = PairMember("torch"), PairMember("torchscript")
    _, _, result = _check(a, b)
    assert result["all_batches_executed"] and result["all_fingerprints_equal"]
    b.negative_zero = True
    assert not _check(a, b)[2]["all_fingerprints_equal"]
    b.metadata["source_checkpoint_sha256"] = "different checkpoint"
    with pytest.raises(ValueError, match="checkpoint"):
        _check(a, b)


def test_no_self_comparison_or_duplicate_rows():
    a, b = PairMember("torch"), PairMember("torchscript")
    with pytest.raises(ValueError):
        _check(a, PairMember("torch"))
    with pytest.raises(ValueError):
        _check(a, b, source=[dict(img_path="x.png")] * 2)
    b.native.model = a.native.model
    with pytest.raises(ValueError):
        _check(a, b)
    assert not b.graph_calls["encoder"]
