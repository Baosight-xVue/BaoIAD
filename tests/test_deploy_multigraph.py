"""Multi-stage graph capture and timing contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from baoiad.deploy.bundle import (  # noqa: E402
    DeploymentBundle,
    _capture_graph_components,
    _component_requests,
    _graph_input_layout,
    _install_graph_runtimes,
    _maximal_available_components,
)
from baoiad.deploy.graph import flatten_tensors  # noqa: E402
from baoiad.deploy.transport import capture_inputs  # noqa: E402


pytestmark = pytest.mark.offline


class _Add(nn.Module):
    def forward(self, value, *, offset):
        return {"value": value + offset}


class _Parent(nn.Module):
    def __init__(self):
        super().__init__()
        self.child = nn.Identity()

    def forward(self, value):
        return self.child(value) + 1


class _ConstantBoundary(nn.Module):
    def forward(self, value, *, scale):
        return value * scale.value


class _CaptureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent = _Parent()
        self.other = _Add()
        self.alias = self.other
        self.invalid = _ConstantBoundary()

    def forward(self, value):
        parent = self.parent(value)
        other = self.other(value, offset=value * 2)["value"]
        return self.invalid(parent + other, scale=SimpleNamespace(value=2))


def test_default_capture_keeps_maximal_nonoverlapping_boundaries_and_reasons() -> None:
    model = _CaptureModel().eval()
    candidates = [
        "parent.child",
        "parent",
        "other",
        "alias",
        "invalid",
        "missing",
    ]
    with torch.no_grad():
        selected, remaining = _capture_graph_components(
            model,
            candidates,
            lambda: model(torch.ones(1, 3)),
            explicit=False,
        )

    assert [item["component"] for item in selected] == ["parent", "other"]
    assert selected[1]["input_layout"]["kind"] == "packed"
    reasons = {item["component"]: item["reason"] for item in remaining}
    assert reasons["parent.child"] == "covered_by_parent:parent"
    assert reasons["alias"] == "alias_of:other"
    assert reasons["invalid"].startswith("input_boundary:TypeError")
    assert reasons["missing"].startswith("missing_submodule:")
    for module in (model.parent, model.parent.child, model.other, model.invalid):
        assert not module._forward_pre_hooks
        assert not module._forward_hooks


def test_explicit_capture_fails_when_any_requested_boundary_is_invalid() -> None:
    model = _CaptureModel().eval()
    with torch.no_grad(), pytest.raises(
        ValueError, match="invalid.*input_boundary"
    ):
        _capture_graph_components(
            model, ["other", "invalid"],
            lambda: model(torch.ones(1, 3)), explicit=True,
        )


def test_capture_rejects_active_train_mode_and_native_autograd() -> None:
    class Weighted(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(3))

        def forward(self, value):
            return value * self.weight

    class Stages(nn.Module):
        def __init__(self):
            super().__init__()
            self.stage = Weighted()

        def forward(self, value):
            return self.stage(value)

    value = torch.ones(2, 3)

    training = Stages()
    training.stage = nn.BatchNorm1d(3)
    training.train()
    with torch.no_grad():
        selected, remaining = _capture_graph_components(
            training, ["stage"], lambda: training(value), explicit=False
        )
    assert selected == []
    assert remaining == [{"component": "stage", "reason": "active_train_mode"}]

    adapting = Stages().eval()
    selected, remaining = _capture_graph_components(
        adapting, ["stage"], lambda: adapting(value), explicit=False
    )
    assert selected == []
    assert remaining == [
        {"component": "stage", "reason": "requires_native_autograd"}
    ]

    frozen = Stages().eval().requires_grad_(False)
    selected, remaining = _capture_graph_components(
        frozen, ["stage"], lambda: frozen(value), explicit=False
    )
    assert [item["component"] for item in selected] == ["stage"]
    assert remaining == []


def test_explicit_autograd_boundary_fails_closed() -> None:
    model = _CaptureModel().eval()
    model.other.register_parameter("gain", nn.Parameter(torch.ones(1)))
    original = model.other.forward

    def with_gain(value, *, offset):
        return {"value": original(value, offset=offset)["value"] * model.other.gain}

    model.other.forward = with_gain
    with pytest.raises(ValueError, match="requires_native_autograd"):
        _capture_graph_components(
            model, ["other"], lambda: model(torch.ones(1, 3)), explicit=True
        )


def test_component_filter_accepts_list_and_commas_but_rejects_catalog_escape() -> None:
    catalog = ["teacher", "student", "decoder"]
    assert _component_requests(["teacher,student", "decoder"], catalog) == (
        catalog,
        True,
    )
    assert _component_requests(None, catalog) == (catalog, False)
    with pytest.raises(ValueError, match="not declared"):
        _component_requests("teacher,unknown", catalog)


def test_native_measure_network_profiles_all_nonoverlapping_catalog_modules(
    monkeypatch,
) -> None:
    model = _CaptureModel()
    bundle = DeploymentBundle.__new__(DeploymentBundle)
    bundle.metadata = {"format": "torch", "method": "rd"}
    bundle.native = SimpleNamespace(model=model)
    bundle.identity = {"native_device": "cpu"}
    bundle.network_times_ms = []
    bundle.network_component_times_ms = {}

    monkeypatch.setattr(
        "baoiad.deploy.catalog.get_capabilities",
        lambda method: {
            "graph_components": ["parent.child", "parent", "other", "alias"]
        },
    )
    with bundle.measure_network() as names:
        model(torch.ones(1, 3))

    assert names == ["parent", "other"]
    assert len(bundle.network_times_ms) == 2
    assert set(bundle.network_component_times_ms) == {"parent", "other"}
    assert all(len(values) == 1 for values in bundle.network_component_times_ms.values())
    assert not model.parent._forward_pre_hooks
    assert not model.other._forward_hooks


def test_maximal_available_components_rejects_aliases_and_descendants() -> None:
    model = _CaptureModel()
    selected = _maximal_available_components(
        model, ["parent.child", "other", "parent", "alias"]
    )
    assert [name for name, _module in selected] == ["other", "parent"]


def test_graph_layout_precision_copy_does_not_mutate_native_layout() -> None:
    _packed, layout = capture_inputs(
        (torch.ones(1, 2),), {"offset": torch.ones(1, 2)}
    )
    converted = _graph_input_layout(layout, "fp16")

    assert converted["dtypes"] == ["torch.float16", "torch.float16"]
    assert layout["dtypes"] == ["torch.float32", "torch.float32"]
    assert converted is not layout


def test_multigraph_runtime_packs_structured_calls_and_times_each_stage(
    tmp_path,
) -> None:
    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Identity()
            self.second = _Add()

        def forward(self, value):
            first = self.first(value)
            return self.second(first, offset=first * 2)["value"]

    model = Pipeline()
    sample = torch.ones(1, 3)
    _first_packed, first_layout = capture_inputs((sample,), {})
    second_packed, second_layout = capture_inputs(
        (sample,), {"offset": sample * 2}
    )
    _leaves, tensor_tree = flatten_tensors(sample)
    _leaves, mapping_tree = flatten_tensors({"value": sample})
    owner = SimpleNamespace(
        root=tmp_path,
        native=SimpleNamespace(model=model),
        network_times_ms=[],
        network_component_times_ms={},
        _network_timing_components={"first", "second"},
    )
    metadata = {
        "format": "onnx",
        "graphs": [
            {
                "component": "first",
                "graph_root": "graph/0",
                "input_layout": first_layout,
                "native_output_dtypes": ["float32"],
                "graph": {
                    "input_dtype": "float32",
                    "output_tree": tensor_tree,
                },
            },
            {
                "component": "second",
                "graph_root": "graph/1",
                "input_layout": second_layout,
                "native_output_dtypes": ["float32"],
                "graph": {
                    "input_dtype": "float32",
                    "output_tree": mapping_tree,
                },
            },
        ]
    }

    def load_graph(_graph, root, _device):
        if root.name == "0":
            def execute(array):
                return [array + 1]
        else:
            width = second_packed.shape[1] // 2

            def execute(array):
                return [array[:, :width] + array[:, width:]]
        execute.runtime_info = {"root": root.name}
        return execute

    runtimes = _install_graph_runtimes(owner, metadata, "cpu", load_graph)
    result = model(sample)

    torch.testing.assert_close(result, torch.full((1, 3), 6.0))
    assert [item["component"] for item in runtimes] == ["first", "second"]
    assert len(owner.network_times_ms) == 2
    assert set(owner.network_component_times_ms) == {"first", "second"}


def test_partial_export_measurement_combines_compiled_and_native_stages(
    tmp_path,
) -> None:
    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.teacher = nn.Identity()
            self.student = nn.Identity()

        def forward(self, value):
            return self.student(self.teacher(value))

    model = Pipeline()
    sample = torch.ones(1, 3)
    _leaves, tree = flatten_tensors(sample)
    bundle = DeploymentBundle.__new__(DeploymentBundle)
    bundle.root = tmp_path
    bundle.native = SimpleNamespace(model=model)
    bundle.metadata = {
        "format": "onnx",
        "method": "rd",
        "catalog_graph_components": ["teacher", "student"],
        "graphs": [{
            "component": "teacher",
            "graph_root": "graph/0",
            "input_layout": {"kind": "tensor"},
            "native_output_dtypes": ["float32"],
            "graph": {"input_dtype": "float32", "output_tree": tree},
        }],
    }
    bundle.identity = {"native_device": "cpu"}
    bundle.network_times_ms = []
    bundle.network_component_times_ms = {}

    def load_graph(_graph, _root, _device):
        def execute(array):
            return [array + 1]
        execute.runtime_info = {}
        return execute

    _install_graph_runtimes(bundle, bundle.metadata, "cpu", load_graph)
    with bundle.measure_network() as names:
        result = model(sample)

    assert names == ["teacher", "student"]
    torch.testing.assert_close(result, sample + 1)
    assert len(bundle.network_times_ms) == 2
    assert all(
        len(bundle.network_component_times_ms[name]) == 1 for name in names
    )
    assert not hasattr(bundle, "_network_timing_components")
    assert not model.student._forward_hooks

    bundle.network_times_ms.clear()
    for values in bundle.network_component_times_ms.values():
        values.clear()
    with bundle.measure_network(components="student") as names:
        model(sample)
    assert names == ["student"]
    assert len(bundle.network_times_ms) == 1
    assert bundle.network_component_times_ms["teacher"] == []
    assert len(bundle.network_component_times_ms["student"]) == 1


def test_compiled_boundary_timer_includes_pack_restore_and_completion_sync(
    tmp_path, monkeypatch,
) -> None:
    events = []
    clocks = iter([10.0, 10.25])

    def synchronize(device):
        events.append(("sync", device))

    def pack_inputs(args, kwargs, layout):
        events.append(("pack", layout["kind"]))
        return args[0]

    def restore(values, tree):
        events.append(("restore", tree["kind"]))
        return values[0]

    def perf_counter():
        events.append(("clock", None))
        return next(clocks)

    monkeypatch.setattr("baoiad.deploy.evaluation.synchronize", synchronize)
    monkeypatch.setattr("baoiad.deploy.transport.pack_inputs", pack_inputs)
    monkeypatch.setattr("baoiad.deploy.graph.unflatten_tensors", restore)
    monkeypatch.setattr("baoiad.deploy.bundle.time.perf_counter", perf_counter)

    model = nn.Module()
    model.stage = nn.Identity()
    owner = SimpleNamespace(
        root=tmp_path,
        native=SimpleNamespace(model=model),
        network_times_ms=[],
        network_component_times_ms={},
        _network_timing_components={"stage"},
    )
    metadata = {
        "format": "onnx",
        "graphs": [{
            "component": "stage",
            "graph_root": "graph/0",
            "input_layout": {"kind": "tensor"},
            "native_output_dtypes": ["float32"],
            "graph": {
                "input_dtype": "float32",
                "output_tree": {"kind": "tensor"},
            },
        }],
    }

    def load_graph(_graph, _root, _device):
        def execute(array):
            events.append(("execute", None))
            return [array]
        return execute

    _install_graph_runtimes(owner, metadata, "cpu", load_graph)
    result = model.stage(torch.ones(1, 2))

    torch.testing.assert_close(result, torch.ones(1, 2))
    assert events == [
        ("sync", "cpu"),
        ("clock", None),
        ("pack", "tensor"),
        ("execute", None),
        ("restore", "tensor"),
        ("sync", "cpu"),
        ("clock", None),
    ]
    assert owner.network_times_ms == [250.0]
