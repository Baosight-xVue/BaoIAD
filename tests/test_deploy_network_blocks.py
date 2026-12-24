"""Offline tests for fixed-shape component export and call verification."""

import copy

import pytest
import torch
from torch import nn

from baoiad.deploy.graph import TensorTreeWrapper
from baoiad.deploy.network_blocks import export_component, load_component
from baoiad.deploy.network_blocks._program import Capture, Program, pack
from baoiad.deploy.network_blocks._runtime import Runtime

pytestmark = pytest.mark.offline


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 1, 3, padding=1),
        )

    def forward(self, images):
        features = self.encoder(images)
        return {"spatial": features, "summary": (features.amax((1, 2, 3)),)}


def _program(tmp_path):
    net = TensorTreeWrapper(Features().eval())
    x = torch.randn(1, 3, 12, 12)
    capture = Capture(x)
    with capture:
        out = net(x)
    return net, capture.make(out, tmp_path)


@torch.inference_mode()
def test_parameterized_network_on_new_inputs(tmp_path):
    net, plan = _program(tmp_path)
    assert len(plan["blocks"]) >= 2
    runtime = Program(plan, tmp_path)
    for _ in range(2):
        images = torch.randn(1, 3, 12, 12)
        expected = pack(net(images))
        actual = runtime.run(images)
        assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))


def _mixed_edge(tmp_path):
    encoder = Features().eval().encoder

    def network(x):
        summary = x.amax((1, 2, 3))
        return summary, encoder(x)

    x = torch.randn(1, 3, 12, 12)
    capture = Capture(x)
    with capture:
        out = network(x)
    return network, capture.make(out, tmp_path)


@torch.inference_mode()
def test_features_before_scalar_on_internal_edges_only(tmp_path):
    network, plan = _mixed_edge(tmp_path)
    shapes = [entry[1] for entry in plan["dims"]]
    assert len(plan["blocks"]) >= 2
    for left, right in zip(plan["blocks"], plan["blocks"][1:]):
        assert left["outputs"] == right["inputs"]
        sizes = [torch.Size(shapes[k]).numel() for k in left["outputs"]]
        assert sizes[0] % 16 == 0 and sizes[-1] == 1
    assert [shapes[k] for k in plan["blocks"][-1]["outputs"]] == [[1], [1, 1, 12, 12]]
    image = torch.randn(1, 3, 12, 12)
    assert torch.equal(Program(plan, tmp_path).run(image), pack(network(image)))


@torch.inference_mode()
def test_reload_respects_existing_edge_order(tmp_path):
    network, plan = _mixed_edge(tmp_path)
    # Existing artifacts stored slices in capture order, including scalar first.
    for left, right in zip(plan["blocks"], plan["blocks"][1:]):
        left["outputs"] = sorted(left["outputs"])
        right["inputs"] = list(left["outputs"])
    assert plan["dims"][plan["blocks"][0]["outputs"][0]][1] == [1]
    image = torch.randn(1, 3, 12, 12)
    assert torch.equal(Program(plan, tmp_path).run(image), pack(network(image)))


@torch.inference_mode()
def test_reject_unknown_operator_and_weight_change(tmp_path):
    _, plan = _program(tmp_path)
    fake = copy.deepcopy(plan)
    fake["ops"][0][0] = "aten.unregistered_component.default"
    with pytest.raises(ValueError, match="invalid operator"):
        Program(fake, tmp_path)
    next(tmp_path.glob("*.bin")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="parameter integrity"):
        Program(plan, tmp_path)


def test_reject_input_dependent_scalar():
    x = torch.randn(2, 3)
    with pytest.raises(ValueError, match="input-dependent scalar"), Capture(x):
        x.sum().item()


def test_reject_invalid_exports(tmp_path):
    args = dict(method="test", component="encoder", format="openvino")
    with pytest.raises(ValueError, match="evaluation-mode"):
        export_component(Features(), (1, 3, 12, 12), tmp_path / "train", **args)
    with pytest.raises(ValueError, match="passthrough"):
        export_component(
            nn.Identity().eval(), (1, 3, 12, 12), tmp_path / "identity", **args
        )
    with pytest.raises(FileExistsError):
        export_component(Features().eval(), (1, 3, 12, 12), tmp_path, **args)


def test_require_trust_and_external_digest(tmp_path):
    with pytest.raises(PermissionError):
        load_component(tmp_path, expected_sha256="0" * 64)
    (tmp_path / "graph").mkdir()
    (tmp_path / "graph/bundle.json").write_bytes(b"not json")
    with pytest.raises(ValueError, match="digest"):
        load_component(tmp_path, expected_sha256="0" * 64, trusted=True)


def test_empty_or_partial_trace_cannot_pass():
    from collections import Counter
    from types import SimpleNamespace

    runtime = Runtime.__new__(Runtime)
    runtime.calls = Counter()
    runtime.steps = {0: [0, 1]}
    runtime.ctx = SimpleNamespace(events=Counter(), fail=None)
    with pytest.raises(ValueError, match="block counts"):
        runtime.verify()
    runtime.calls[0] = 1
    runtime.ctx.events[0] = 1
    with pytest.raises(ValueError, match="block counts"):
        runtime.verify()


@pytest.mark.optional
@torch.inference_mode()
def test_openvino_component_reload_and_scope(tmp_path):
    pytest.importorskip("openvino")
    encoder = Features().eval()
    path = tmp_path / "graph-export"
    digest = export_component(
        encoder,
        (1, 3, 12, 12),
        path,
        method="test",
        component="encoder",
        format="openvino",
    )
    runtime = load_component(path, trusted=True, expected_sha256=digest)
    with pytest.raises(ValueError):
        runtime.receipt()
    x = torch.randn(1, 3, 12, 12)
    ref = encoder(x)
    out = runtime(x)
    assert torch.equal(
        ref["spatial"].view(torch.int32), out["spatial"].view(torch.int32)
    )
    assert torch.equal(ref["summary"][0], out["summary"][0])
    assert runtime.receipt()["counts"] == {0: 1}
    assert len(runtime.receipt()["blocks"]) >= 2
    with pytest.raises(ValueError):
        runtime(x[:, :, :4])
    with pytest.raises(ValueError):
        runtime(x.to(torch.float16))
    with pytest.raises(ValueError):
        runtime(torch.full_like(x, float("nan")))
    (path / "graph/p0/component.xml").write_bytes(b"bad")
    with pytest.raises(ValueError, match="graph changed"):
        load_component(path, trusted=True, expected_sha256=digest)
