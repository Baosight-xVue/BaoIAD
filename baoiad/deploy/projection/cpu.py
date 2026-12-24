"""Self-contained ONNX, OpenVINO IR and TorchScript image projection graphs."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def attributes(spec):
    return dict(stride=spec["stride"], pad=spec["pad"], has_bias=(spec.get("reduction", 0) | int(spec["bias"])))


def write_onnx(root, spec, weight, bias):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    node = helper.make_node("FusedProjection", ["image", "weight", "bias"], ["features"],
                            domain="com.baoiad.projection", **attributes(spec))
    graph = helper.make_graph(
        [node], "BaoIAD_image_projection",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, spec["input"])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, spec["output"])],
        initializer=[numpy_helper.from_array(weight, "weight"), numpy_helper.from_array(bias, "bias")])
    model = helper.make_model(graph, ir_version=9, producer_name="BaoIAD", opset_imports=[
        helper.make_opsetid("", 17), helper.make_opsetid("com.baoiad.projection", 1)])
    onnx.checker.check_model(model)
    onnx.save(model, str(root / "projection.onnx"))


def write_openvino(root, spec, weight, bias):
    """IR v11 with two FP32 constants. No precision compression or transforms."""
    net = ET.Element("net", name="BaoIAD_image_projection", version="11")
    layers = ET.SubElement(net, "layers")
    edges = ET.SubElement(net, "edges")

    def layer(index, label, kind, version="opset1", **attrs):
        obj = ET.SubElement(layers, "layer", id=str(index), name=label, type=kind, version=version)
        if attrs:
            ET.SubElement(obj, "data", **{k: str(v) for k, v in attrs.items()})
        return obj

    def ports(obj, direction, start, *shapes):
        node = ET.SubElement(obj, direction)
        for i, shape in enumerate(shapes, start):
            port = ET.SubElement(node, "port", id=str(i), precision="FP32")
            for dim in shape:
                ET.SubElement(port, "dim").text = str(dim)

    def wire(a, b, src, dst):
        ET.SubElement(edges, "edge", {"from-layer": str(a), "to-layer": str(b),
                                      "from-port": str(src), "to-port": str(dst)})

    def shape_str(dims):
        return ",".join(map(str, dims))

    x, y = spec["input"], spec["output"]
    ports(layer(0, "image", "Parameter", element_type="f32", shape=shape_str(x)), "output", 0, x)
    with (root / "projection.bin").open("xb") as binary:
        for idx, (name, value) in enumerate([("weight", weight), ("bias", bias)], 1):
            ports(layer(idx, name, "Const", element_type="f32", shape=shape_str(value.shape),
                        offset=binary.tell(), size=value.nbytes), "output", 0, value.shape)
            binary.write(value.tobytes())
    op = layer(3, "projection", "FusedProjection", "baoiad_projection_v1", **attributes(spec))
    ports(op, "input", 0, x, weight.shape, bias.shape)
    ports(op, "output", 3, y)
    ports(layer(4, "features", "Result"), "input", 0, y)
    for idx in range(3):
        wire(idx, 3, 0, idx)
    wire(3, 4, 3, 0)
    ET.ElementTree(net).write(root / "projection.xml", encoding="utf-8", xml_declaration=True)


def write_torchscript(root, spec, weight, bias):
    import torch
    k, _, channels, outputs = weight.shape
    conv = torch.nn.Conv2d(channels, outputs, k, spec["stride"], spec["pad"], bias=spec["bias"])
    conv.eval().requires_grad_(False)
    conv.weight.copy_(torch.from_numpy(weight.transpose(3, 2, 0, 1).copy()))
    if spec["bias"]:
        conv.bias.copy_(torch.from_numpy(bias.ravel()))
    torch.jit.save(torch.jit.script(conv), str(root / "projection.pt"))


def load_cpu(target, root: Path, spec, plugin=None):
    if target == "torchscript":
        import torch
        module = torch.jit.load(str(root / "projection.pt"), map_location="cpu").eval()
        if "aten::" not in str(module.inlined_graph):
            raise ValueError("No TorchScript operators in image projection.")

        def execute(x):
            with torch.inference_mode():
                return module(torch.from_numpy(x)).numpy()

        return execute, dict(runtime="TorchScript", device="cpu", version=str(torch.__version__))
    library = Path(plugin).resolve(strict=True)
    info = dict(extension_sha256=sha256(library.read_bytes()).hexdigest())
    if target == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.register_custom_ops_library(str(library))
        session = ort.InferenceSession(str(root / "projection.onnx"), sess_options=opts,
                                       providers=["CPUExecutionProvider"])
        session.disable_fallback()
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Unexpected ONNX Runtime provider.")
        info.update(runtime="ONNX Runtime", version=ort.__version__, device=session.get_providers())
        return lambda x: session.run(["features"], {"image": x})[0], info
    if target == "openvino":
        import openvino as ov
        core = ov.Core()
        core.add_extension(str(library))
        graph = core.read_model(str(root / "projection.xml"))
        if [op.get_type_name() for op in graph.get_ops()].count("FusedProjection") != 1:
            raise ValueError("Expected one FusedProjection in OpenVINO IR.")
        compiled = core.compile_model(graph, "CPU", {"INFERENCE_NUM_THREADS": 1,
                                                    "INFERENCE_PRECISION_HINT": "f32"})
        devices = list(compiled.get_property("EXECUTION_DEVICES"))
        if devices != ["CPU"]:
            raise RuntimeError(f"Unexpected OpenVINO execution devices {devices}.")
        info.update(runtime="OpenVINO", version=ov.__version__, device=devices)
        return lambda x: compiled([x], share_inputs=True, share_outputs=False)[0], info
    raise ValueError(f"Unsupported CPU runtime {target}.")
