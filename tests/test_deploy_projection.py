"""Tiny CPU round trips without downloads, original checkpoints, or test images."""

import pytest
import torch

from baoiad.deploy.projection.bridge import MountedProjection, export, prepare
from baoiad.deploy.projection.packed import PackedProjection

pytestmark = pytest.mark.offline


def _package(tmp_path):
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1)).eval()
    weights, package = tmp_path / "weights", tmp_path / "deployment"
    prepare(model, {"0": [(3, 5, 6), (3, 3, 7)]}, "native-id", weights)
    export(weights, "torchscript", package)
    return model, package


def _open(model, package, **kw):
    return MountedProjection(model, "native-id", package, target="torchscript", **kw)


def test_two_profiles_real_torchscript(tmp_path):
    model, package = _package(tmp_path)
    images = [torch.randn(2, 3, 5, 6), torch.randn(1, 3, 3, 7)]
    with torch.no_grad():
        reference = [model(x) for x in images]
        with _open(model, package) as runtime:
            for x, result in zip(images, reference):
                torch.testing.assert_close(model(x), result)
            with pytest.raises(ValueError):
                model(torch.zeros(1, 3, 4, 4))
            with pytest.raises(ValueError):
                _open(model, package)
            stats = runtime.finish()
    assert stats == {"graph_calls": {"0": 2}, "runtime_calls": {"0": 2, "1": 1}}
    assert "forward" not in model[0].__dict__
    assert not hasattr(model[0], "_baoiad_projection")


def test_rejects_different_layer_and_tampered_artifact(tmp_path):
    model, package = _package(tmp_path)
    with torch.no_grad():
        model[0].weight.zero_()
    with pytest.raises(ValueError):
        _open(model, package)
    (package / "p0/projection.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact"):
        _open(model, package)


def test_avoids_forward_override(tmp_path):
    model, package = _package(tmp_path)
    old = model[0].forward
    model[0].forward = old
    with pytest.raises(ValueError, match="adapter"):
        _open(model, package)
    assert model[0].forward is old


def test_constructor_rollback_and_all_session_cleanup(tmp_path):
    model, package = _package(tmp_path)
    closed = []

    class Session:
        def __init__(self, index):
            self.index = index

        def __call__(self, x):
            raise AssertionError("not called")

        def close(self):
            closed.append(self.index)
            if self.index == "p1":
                raise RuntimeError("second cleanup error")

    def load(target, root, spec, plugin):
        return Session(root.name), {"runtime": "test"}

    def broken(target, root, spec, plugin):
        if root.name == "p1":
            raise ValueError("load failure")
        return load(target, root, spec, plugin)

    with pytest.raises(ValueError, match="load failure"):
        _open(model, package, loader=broken)
    assert closed == ["p0"]
    with pytest.raises(RuntimeError, match="cleanup"):
        _open(model, package, loader=load).close()
    assert closed == ["p0", "p1", "p0"]
    assert "forward" not in model[0].__dict__


@pytest.mark.parametrize("layout", ["chw", "hwc4", "tokens"])
def test_packed_patch_projection(tmp_path, layout):
    if layout == "tokens":
        layer, x = torch.nn.Linear(12, 8), torch.randn(2, 15, 12)
    else:
        layer, x = torch.nn.Conv2d(3, 8, 2, stride=2), torch.randn(2, 3, 6, 10)
    layer.eval().requires_grad_(False)
    expected = layer(x)
    random_state = torch.random.get_rng_state().clone()
    view = PackedProjection(layer, "real", layout=layout, grid=(3, 5))
    assert torch.equal(random_state, torch.random.get_rng_state())
    prepare(view, view.selection, "native-id", tmp_path / "w")
    export(tmp_path / "w", "torchscript", tmp_path / "ts")
    with view.mount(lambda proxy: _open(proxy, tmp_path / "ts")) as active:
        torch.testing.assert_close(layer(x), expected)
        assert active.finish()["graph_calls"] == {"real": 1}
    assert not hasattr(layer, "_baoiad_projection") and "forward" not in layer.__dict__
    assert torch.equal(layer(x), expected)


def test_validation_independently_reloads_and_checks_live_output(tmp_path, monkeypatch):
    from baoiad.deploy import bundle
    from baoiad.deploy.projection import validate_projection
    from types import SimpleNamespace
    import numpy as np
    import copy

    kernel = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1, bias=False)).eval().requires_grad_(False)
    kernel[0].weight.fill_(1.0)
    manifest = tmp_path / "bundle.json"
    manifest.write_text("{}")
    native_id = bundle.file_sha256(manifest)
    prepare(kernel, {"0": [(3, 4, 5)]}, native_id, tmp_path / "weights")
    export(tmp_path / "weights", "torchscript", tmp_path / "artifact")
    models = []

    class LocalBundle:
        def __init__(self, root, **kwargs):
            self.metadata = {"format": "torch"}
            self.identity = {"manifest_sha256": native_id}
            self.native = SimpleNamespace(model=copy.deepcopy(kernel))
            models.append(self.native.model)

        def predict(self, records, *, batch_size):
            rows = []
            for i, record in enumerate(records):
                y = self.native.model(torch.tensor(record["img"])[None])
                key = f"array:{i}"
                rows.append(dict(input_id=key, pred_score=y.sum().numpy(), pred_anomaly_map=y.numpy()))
                self.native._validation_observer([key])
            return rows

    monkeypatch.setattr(bundle, "DeploymentBundle", LocalBundle)
    inputs = [np.full((3, 4, 5), i, np.float32) for i in range(2)]
    report = validate_projection(tmp_path, tmp_path / "artifact", inputs, target="torchscript",
                                 fields=["pred_anomaly_map", "pred_score"])
    assert len(models) == 2 and models[0] is not models[1]
    assert report["projection_and_outputs_bitwise"] and report["all_bitwise"]
    assert report["scope"]["runtime_calls"] == {"0": 2}
    assert report["scope"]["level"] == "learned_image_projection"
    assert not hasattr(models[1][0], "_baoiad_projection")

    def shifted(target, root, spec, plugin):
        def run(x):
            return np.full(spec["output"], 5.0, dtype=np.float32)
        return run, dict(runtime="intentional mismatch")

    changed = validate_projection(tmp_path, tmp_path / "artifact", inputs, target="torchscript",
                                  fields=["pred_anomaly_map", "pred_score"], loader=shifted)
    assert not changed["projection_and_outputs_bitwise"]
    assert not changed["all_within_tolerance"]
