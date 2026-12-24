"""The exported directory cannot authorize loading its own code."""
from hashlib import sha256

import numpy as np
import pytest

from baoiad.deploy import backends
from baoiad.deploy.extension import checked_loader
from baoiad.deploy.projection.build import command


pytestmark = pytest.mark.offline


def _recipe(folder, fmt):
    model, library = folder / "bundle.json", folder / "kernel.so"
    model.write_bytes(b"fixture")
    library.write_bytes(b"extension")
    (folder / "graph.bin").write_bytes(b"graph")
    hashes = {"kernel.so": sha256(library.read_bytes()).hexdigest()}
    metadata = dict(format=fmt, precision="fp32", files=hashes)
    policy = dict(format=fmt, manifest=sha256(model.read_bytes()).hexdigest(), threads=2,
                  libraries=hashes.copy(), graphs={"graph.bin": ["kernel.so"]})
    if fmt == "openvino":
        policy.update(operators={"graph.bin": ["SampleOp"]}, disable_snippets=True)
    return metadata, policy


@pytest.mark.parametrize("fmt", ["onnx", "openvino", "paddle"])
def test_missing_trust_anchor_or_modified_extension(tmp_path, fmt):
    metadata, policy = _recipe(tmp_path, fmt)
    with pytest.raises(ValueError, match="another export"):
        checked_loader(tmp_path, metadata, "cpu", dict(policy, manifest="wrong"))
    with pytest.raises(ValueError, match="extensions"):
        checked_loader(tmp_path, metadata, "cuda:0", policy)
    (tmp_path / "kernel.so").write_bytes(b"altered extension")
    with pytest.raises(ValueError, match="changed"):
        checked_loader(tmp_path, metadata, "cpu", policy)


@pytest.mark.parametrize("fmt", ["onnx", "openvino"])
def test_digests_and_runtime_binding(tmp_path, monkeypatch, fmt):
    metadata, policy = _recipe(tmp_path, fmt)
    marker = object()
    calls = []

    def fake_load(graph, root, device, *, cpu_policy):
        calls.append(cpu_policy)
        return marker

    monkeypatch.setattr(backends, "load_graph", fake_load)
    load, verify = checked_loader(tmp_path, metadata, "cpu", policy)
    with pytest.raises(ValueError, match="differ"):
        verify()
    with pytest.raises(ValueError, match="Unexpected"):
        load(dict(artifact="graph.bin", format="paddle"), tmp_path, "cpu")
    model = load(dict(artifact="graph.bin", format=fmt), tmp_path, "cpu")
    assert model is marker
    verify()
    assert calls[0]["libraries"] == [(tmp_path / "kernel.so", policy["libraries"]["kernel.so"])]
    if fmt == "openvino":
        assert calls[0]["disable_snippets"] is True and calls[0]["operators"] == ["SampleOp"]


def test_ov_policy_does_not_import_dynamic_types(tmp_path):
    metadata, policy = _recipe(tmp_path, "openvino")
    policy["operator_types"] = {"SampleOp": "package.operator"}
    with pytest.raises(ValueError, match="trusted host"):
        checked_loader(tmp_path, metadata, "cpu", policy)


def test_compiler_commands_pin_cpu_and_cuda_options(tmp_path):
    (tmp_path / "onnxruntime_c_api.h").touch()
    cpu = command("onnx", tmp_path / "name with spaces.so", include=tmp_path)
    assert "-ffp-contract=off" in cpu and cpu[-1] == str(tmp_path / "name with spaces.so")
    trt = command("tensorrt", tmp_path / "trt.so", arch="sm_80")
    assert "-arch=sm_80" in trt and "--fmad=false" in trt
    with pytest.raises(ValueError, match="SM"):
        command("tensorrt", tmp_path / "trt.so", arch="not-an-arch")


def test_openvino_profile_declares_actual_operator_names(tmp_path, monkeypatch):
    seen = []

    class Graph:
        def get_ordered_ops(self):
            from types import SimpleNamespace
            return [SimpleNamespace(get_type_name=lambda: "CustomStem")]

    class Core:
        available_devices = ["CPU"]

        def add_extension(self, path):
            seen.append(path)

        def read_model(self, path):
            return Graph()

        def compile_model(self, graph, device, config):
            assert device == "CPU" and config["SNIPPETS_MODE"] == "DISABLE"
            assert config["INFERENCE_NUM_THREADS"] == 2
            return self

        def get_property(self, name):
            return {"EXECUTION_DEVICES": ["CPU"], "INFERENCE_PRECISION_HINT": "f32",
                    "INFERENCE_NUM_THREADS": 2}[name]

        def output(self, name):
            return name

        def __call__(self, feed):
            return {"output": feed["input"]}

    class OV:
        pass

    OV.Core = Core
    monkeypatch.setattr(backends, "require_backend_module", lambda *a, **kw: OV)
    policy = dict(threads=2, disable_snippets=True, libraries=[(tmp_path / "op.so", "pinned")],
                  operators=["CustomStem"], classes=[])
    run = backends._load_openvino(tmp_path / "graph.xml", "input", ["output"], "cpu", "fp32",
                                  cpu_policy=policy)
    assert seen == [str(tmp_path / "op.so")]
    assert run.runtime_info["registered_operators"] == {"CustomStem": 1}
    assert run(np.array([9.0], dtype=np.float32))[0].item() == 9.0
    with pytest.raises(backends.BackendConfigurationError, match="Missing expected"):
        backends._load_openvino(tmp_path / "graph.xml", "input", ["output"], "cpu", "fp32",
                                cpu_policy=dict(policy, operators=["Absent"]))


@pytest.mark.parametrize("extension", ["mlmodel", "mlpackage"])
def test_coreml_receives_a_string_path(tmp_path, monkeypatch, extension):
    from types import SimpleNamespace

    path = tmp_path / ("graph." + extension)
    tensor = np.ones((1, 3), np.float32)
    modes = SimpleNamespace(CPU_ONLY=1, CPU_AND_GPU=2, CPU_AND_NE=3, ALL=4)

    def model(artifact, compute_units):
        assert isinstance(artifact, str) and artifact == str(path)
        assert compute_units == modes.CPU_ONLY
        return SimpleNamespace(predict=lambda data: {"out": data["x"] + 1})

    sdk = SimpleNamespace(ComputeUnit=modes, models=SimpleNamespace(MLModel=model))
    monkeypatch.setattr(backends, "platform", SimpleNamespace(system=lambda: "Darwin"))
    monkeypatch.setattr(backends, "require_backend_module", lambda *a, **kw: sdk)
    run = backends._load_coreml(path, "x", ["out"], "cpu")
    np.testing.assert_array_equal(run(tensor)[0], tensor + 1)


def test_retained_cait_passes_both_resolutions_to_the_real_graph():
    import torch
    from baoiad.deploy.extension import _uflow_cait

    def graph(x):
        return [x]

    graph.runtime_info = {"backend": "paddle"}
    source = torch.linspace(-1, 1, 3 * 448 * 448, dtype=torch.float32).reshape(1, 3, 448, 448)
    target = torch.nn.functional.interpolate(source, size=(224, 224), mode="bicubic", align_corners=True)
    run = _uflow_cait(graph)
    packed, = run(source.numpy())
    assert list(packed.shape) == run.runtime_info["packed_input"] == [1, 752640]
    assert packed[:, :source.numel()].tobytes() == source.numpy().tobytes()
    assert packed[:, source.numel():].tobytes() == target.numpy().tobytes()
    with pytest.raises(ValueError, match="U-Flow"):
        run(target.numpy())


def test_cuda_onnx_uses_only_approved_artifact_and_ordered_host_libraries(tmp_path, monkeypatch):
    metadata, original = _recipe(tmp_path, "onnx")
    graph = dict(format="onnx", precision="fp32", artifact="graph.bin")
    pin = sha256((tmp_path / "graph.bin").read_bytes()).hexdigest()
    metadata["files"]["graph.bin"] = pin
    libs = [(tmp_path / "kernel.so", metadata["files"]["kernel.so"])]
    policy = dict(format="onnx", device="cuda:0", manifest=original["manifest"],
                  graph="graph.bin", graph_sha256=pin, extensions=libs)
    used = []

    def load(g, path, device, **opts):
        used.append((device, opts))

    monkeypatch.setattr(backends, "load_graph", load)
    for change in ({"manifest": "stale"}, {"graph_sha256": "old"}, {"extensions": []},
                   {"extensions": libs + libs}, {"extensions": [("relative.so", libs[0][1])]},
                   {"extensions": [(libs[0][0], "untrusted")]}):
        with pytest.raises(ValueError):
            checked_loader(tmp_path, metadata, "cuda:0", dict(policy, **change))
    with pytest.raises(ValueError):
        checked_loader(tmp_path, metadata, "cuda:1", policy)
    read, finish = checked_loader(tmp_path, metadata, "cuda:0", policy)
    with pytest.raises(ValueError):
        finish()
    with pytest.raises(ValueError):
        read(graph, tmp_path, "cpu")
    read(graph, tmp_path, "cuda:0")
    assert used == [("cuda:0", {"cuda_extensions": tuple(libs)})]
    with pytest.raises(ValueError):
        read(graph, tmp_path, "cuda:0")
    finish()
    read, _ = checked_loader(tmp_path, metadata, "cuda:0", policy)
    (tmp_path / "graph.bin").write_bytes(b"modified")
    with pytest.raises(ValueError):
        read(graph, tmp_path, "cuda:0")


def test_anomalyclip_ir_operators_reject_bad_inputs():
    pytest.importorskip("openvino")
    from openvino import opset13 as ops
    from baoiad.deploy.ov_ops import operator_types
    stages = operator_types("anomalyclip", ["BaoClipImageScore", "BaoClipPatchMap"])
    score = stages["BaoClipImageScore"]
    args = [ops.parameter(list(shape), dtype=np.float32) for shape in score.shapes]
    assert list(score(args).get_output_shape(0)) == [1]
    with pytest.raises((ValueError, RuntimeError)):
        score(args[:-1])
    with pytest.raises((ValueError, RuntimeError)):
        score([ops.parameter([1370, 1, 1024], dtype=np.float16), *args[1:]])
    with pytest.raises(ValueError):
        operator_types("anomalyclip", ["export_author_graph"])


@pytest.mark.parametrize("pin", ["", "A" * 64, "0" * 63, "g" * 64, None])
def test_clip_policy_needs_a_trusted_digest(pin):
    from baoiad.deploy.anomalyclip_openvino import policy
    with pytest.raises(ValueError, match="SHA-256"):
        policy(pin)


def test_clip_reexport_checks_scope_and_destination_before_loading(tmp_path):
    from baoiad.deploy.anomalyclip_openvino import export
    source = tmp_path / "native"
    source.mkdir()
    (source / "bundle.json").write_text('{"method":"anomalyclip","format":"openvino"}')
    with pytest.raises(ValueError, match="native FP32"):
        export(source, tmp_path / "rebuild")
    with pytest.raises(ValueError, match="outside"):
        export(source, source / "rebuild")
    assert not (source / "rebuild").exists()
    assert not (tmp_path / "rebuild").exists()


def test_clip_assets_must_be_verified_and_separate_from_ir(tmp_path):
    from baoiad.deploy.anomalyclip_openvino import _copy_native_files
    src, target = tmp_path / "native", tmp_path / "staging"
    src.mkdir()
    target.mkdir()
    (src / "graph").mkdir()
    (src / "graph/extra").write_bytes(b"bad")
    (src / "model.bin").write_bytes(b"weight")
    with pytest.raises(ValueError, match="Invalid native asset"):
        _copy_native_files(src, target, {"graph/extra": sha256(b"bad").hexdigest()})
    with pytest.raises(ValueError, match="asset changed"):
        _copy_native_files(src, target, {"model.bin": sha256(b"wrong").hexdigest()})
