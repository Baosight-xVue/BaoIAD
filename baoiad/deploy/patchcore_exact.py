"""Static Amazon PatchCore WR50 encoder for the CPU B1 parity profile."""

import os
import io
from pathlib import Path
from hashlib import sha256
import torch

DOMAIN = "com.baoiad.patchcore"

# Profile is fixed at export design time, independent of calibration/test inputs.
_SITES = {
    "/encoder/stem/stem.0/Conv": True,
    "/encoder/stem/stem.4/stem.4.0/conv1/Conv": False,
    "/encoder/stem/stem.4/stem.4.0/conv2/Conv": True,
    "/encoder/stem/stem.4/stem.4.0/conv3/Conv": False,
    "/encoder/stem/stem.4/stem.4.0/downsample/downsample.0/Conv": False,
    "/encoder/stem/stem.4/stem.4.1/conv1/Conv": True,
    "/encoder/stem/stem.4/stem.4.1/conv2/Conv": True,
    "/encoder/stem/stem.4/stem.4.1/conv3/Conv": False,
    "/encoder/stem/stem.4/stem.4.2/conv1/Conv": True,
    "/encoder/stem/stem.4/stem.4.2/conv2/Conv": True,
    "/encoder/stem/stem.4/stem.4.2/conv3/Conv": False,
    "/encoder/layer2/layer2.0/conv1/Conv": True,
    "/encoder/layer2/layer2.0/conv2/Conv": True,
    "/encoder/layer2/layer2.0/conv3/Conv": True,
    "/encoder/layer2/layer2.0/downsample/downsample.0/Conv": True,
    "/encoder/layer2/layer2.1/conv1/Conv": True,
    "/encoder/layer2/layer2.1/conv2/Conv": True,
    "/encoder/layer2/layer2.1/conv3/Conv": True,
    "/encoder/layer2/layer2.2/conv1/Conv": True,
    "/encoder/layer2/layer2.2/conv2/Conv": True,
    "/encoder/layer2/layer2.2/conv3/Conv": True,
    "/encoder/layer2/layer2.3/conv1/Conv": True,
    "/encoder/layer2/layer2.3/conv2/Conv": True,
    "/encoder/layer2/layer2.3/conv3/Conv": True,
    "/encoder/layer3/layer3.0/conv1/Conv": True,
    "/encoder/layer3/layer3.0/conv2/Conv": True,
    "/encoder/layer3/layer3.0/conv3/Conv": True,
    "/encoder/layer3/layer3.0/downsample/downsample.0/Conv": True,
    "/encoder/layer3/layer3.1/conv1/Conv": True,
    "/encoder/layer3/layer3.1/conv2/Conv": True,
    "/encoder/layer3/layer3.1/conv3/Conv": True,
    "/encoder/layer3/layer3.2/conv1/Conv": True,
    "/encoder/layer3/layer3.2/conv2/Conv": True,
    "/encoder/layer3/layer3.2/conv3/Conv": True,
    "/encoder/layer3/layer3.3/conv1/Conv": True,
    "/encoder/layer3/layer3.3/conv2/Conv": True,
    "/encoder/layer3/layer3.3/conv3/Conv": True,
    "/encoder/layer3/layer3.4/conv1/Conv": True,
    "/encoder/layer3/layer3.4/conv2/Conv": True,
    "/encoder/layer3/layer3.4/conv3/Conv": True,
    "/encoder/layer3/layer3.5/conv1/Conv": True,
    "/encoder/layer3/layer3.5/conv2/Conv": True,
    "/encoder/layer3/layer3.5/conv3/Conv": True,
}


def operator_library(expected=None):
    path = Path(os.environ.get("BAOIAD_PATCHCORE_OP", ""))
    if not path.is_absolute() or not path.is_file():
        raise ValueError(
            "Set BAOIAD_PATCHCORE_OP to an absolute path to a trusted local AuthorConvB1 library."
        )
    digest = sha256(path.read_bytes()).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("AuthorConvB1 SHA256 differs from the exported profile.")
    if torch.get_num_threads() != 2:
        raise ValueError("PatchCore exact mode requires --threads 2.")
    return path, digest


class _Outputs(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        features = self.encoder(x)
        return features["layer2"], features["layer3"]


def export_exact(encoder, sample, artifact, output_names):
    import onnx
    from .patchcore_author_encoder import AmazonPatchCoreEncoder

    if (
        not isinstance(encoder, AmazonPatchCoreEncoder)
        or tuple(sample.shape) != (1, 3, 224, 224)
        or sample.device.type != "cpu"
        or sample.dtype != torch.float32
    ):
        raise ValueError("Expected Amazon PatchCore CPU FP32 input [1,3,224,224].")
    _, digest = operator_library()
    buf = io.BytesIO()
    torch.onnx.export(
        _Outputs(encoder).eval(),
        sample,
        buf,
        input_names=["input"],
        output_names=output_names,
        opset_version=17,
        dynamo=False,
        training=torch.onnx.TrainingMode.PRESERVE,
        do_constant_folding=False,
    )
    model = onnx.load_model_from_string(buf.getvalue())
    _normalize(model)
    model = onnx.shape_inference.infer_shapes(model)
    _convolutions(model)
    onnx.save(model, str(artifact))
    return dict(
        onnx_mode="exact",
        operator_sha256=digest,
        author_convs=38,
        author_batch_norms=43,
        onnx_cpu_optimization_level="disabled",
    )


def _normalize(model):
    """Use FP32 affine coefficients and round once after the promoted multiply-add."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    if sum(n.op_type == "BatchNormalization" for n in model.graph.node) != 43:
        raise ValueError("Expected 43 unfused batch normalization nodes.")
    graph = model.graph
    consts = {x.name: numpy_helper.to_array(x) for x in graph.initializer}
    nodes = []
    for index, node in enumerate(graph.node):
        if node.op_type == "Identity" and node.input[0] in consts:
            consts[node.output[0]] = consts[node.input[0]]
        if node.op_type != "BatchNormalization":
            nodes.append(node)
            continue
        data, gamma, bias, mean, var = node.input
        gamma, bias, mean, var = (consts[x] for x in (gamma, bias, mean, var))
        attrs = {x.name: helper.get_attribute_value(x) for x in node.attribute}
        if attrs.get("training_mode", 0) or len(node.output) != 1:
            raise ValueError("Expected evaluation batch normalization.")
        epsilon = attrs["epsilon"]
        base = f"patchcore_bn_author_{index}"

        def put(name, array, base=base):
            value = f"{base}_{name}"
            graph.initializer.append(
                numpy_helper.from_array(
                    array.astype(np.float64).reshape(1, -1, 1, 1), value
                )
            )
            return value

        def emit(kind, args, suffix, *, base=base, **attrs):
            out = f"{base}_{suffix}"
            nodes.append(helper.make_node(kind, args, [out], name=out, **attrs))
            return out

        promoted = emit("Cast", [data], "input64", to=onnx.TensorProto.DOUBLE)
        g, b, m, v = (
            torch.from_numpy(np.array(x, copy=True)) for x in (gamma, bias, mean, var)
        )
        alpha = torch.rsqrt(v + epsilon) * g
        offset = torch.addcmul(b, m, alpha, value=-1)
        a = put("alpha", alpha.numpy())
        intercept = put("beta", offset.numpy())
        scaled = emit("Mul", [promoted, a], "scaled")
        summed = emit("Add", [scaled, intercept], "summed")
        nodes.append(
            helper.make_node(
                "Cast",
                [summed],
                list(node.output),
                name=f"{base}_output",
                to=onnx.TensorProto.FLOAT,
            )
        )
    graph.ClearField("node")
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)


def _convolutions(model):
    import onnx
    from onnx import helper

    graph = model.graph
    convs = [n.name for n in graph.node if n.op_type == "Conv"]
    if len(convs) != 43 or set(convs) != set(_SITES):
        raise ValueError("Unexpected WR50 convolution layout for PatchCore exact mode.")
    chosen = {name for name, custom in _SITES.items() if custom}
    revised = []
    for node in graph.node:
        if node.name not in chosen:
            revised.append(node)
            continue
        if node.op_type != "Conv" or len(node.input) != 2:
            raise ValueError(node.name)
        attrs = {x.name: helper.get_attribute_value(x) for x in node.attribute}
        if (
            attrs["group"] != 1
            or attrs["dilations"] != [1, 1]
            or len(set(attrs["pads"])) != 1
        ):
            raise ValueError(node.name)
        pad = attrs["pads"][0]
        if attrs["kernel_shape"] != [2 * pad + 1] * 2:
            raise ValueError(node.name)
        if len(set(attrs["strides"])) != 1 or attrs["strides"][0] not in (1, 2):
            raise ValueError(node.name)
        revised.append(
            helper.make_node(
                "AuthorConvB1",
                list(node.input),
                list(node.output),
                name=node.name + "_author_arithmetic",
                domain=DOMAIN,
                pad=pad,
                stride=attrs["strides"][0],
            )
        )
    if sum(n.domain == DOMAIN for n in revised) != 38:
        raise ValueError("Expected 38 AuthorConvB1 sites.")
    graph.ClearField("node")
    graph.node.extend(revised)
    model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    onnx.checker.check_model(model, full_check=True)
