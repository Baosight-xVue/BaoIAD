"""Core ML image projection with embedded FP32 weights and an Apple CPU custom layer."""
from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import threading

import numpy as np

from .bridge import checksum


_prediction_lock = threading.Lock()


def write_coreml(root, spec, weight, bias):
    from coremltools.proto import Model_pb2, FeatureTypes_pb2

    model = Model_pb2.Model()
    model.specificationVersion = 4
    model.description.metadata.shortDescription = "BaoIAD learned image projection, CPU FP32"
    for group, name, shape in [(model.description.input, "image", spec["input"]),
                                (model.description.output, "features", spec["output"])]:
        feature = group.add()
        feature.name = name
        feature.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32
        feature.type.multiArrayType.shape.extend(shape)
    model.neuralNetwork.arrayInputShapeMapping = 1  # EXACT_ARRAY_MAPPING
    layer = model.neuralNetwork.layers.add()
    layer.name = "learned_image_projection"
    layer.input.append("image")
    layer.output.append("features")
    custom = layer.custom
    custom.className = "BaoIADProjectionFP32"
    _, c, h, w = spec["input"]
    values = dict(channels=c, height=h, width=w, kernel=spec["kernel"],
                  outputs=spec["output"][1], stride=spec["stride"],
                  pad=spec["pad"], bias=int(spec["bias"]))
    if spec.get("reduction"):
        values["reduction"] = spec["reduction"]
    for key, value in values.items():
        custom.parameters[key].intValue = value
    for array in (weight, bias):
        custom.weights.add().rawValue = array.astype("<f4", copy=False).tobytes()
    (root / "projection.mlmodel").write_bytes(model.SerializeToString(deterministic=True))


def load(target, root, spec, plugin):
    import coremltools as ct

    if target != "coreml" or platform.system() != "Darwin":
        raise RuntimeError("Use a macOS Core ML CPU runtime.")
    library = Path(plugin).resolve(strict=True)
    extension = ctypes.CDLL(str(library))
    if spec.get("reduction") and extension.baoiad_grouped_abi() != 1:
        raise ValueError("This Core ML plugin does not implement grouped projection.")
    counter = extension.baoiad_coreml_calls
    counter.restype = ctypes.c_uint64
    counter.argtypes = []
    model = ct.models.MLModel(str(root / "projection.mlmodel"), compute_units=ct.ComputeUnit.CPU_ONLY)
    layers = model.get_spec().neuralNetwork.layers
    if len(layers) != 1 or layers[0].custom.className != "BaoIADProjectionFP32":
        raise ValueError("Unexpected Core ML graph.")

    def run(x):
        if x.dtype != np.float32 or list(x.shape) != spec["input"]:
            raise ValueError("Invalid projection input.")
        with _prediction_lock:
            before = counter()
            y = model.predict({"image": x})["features"]
            if counter() != before + 1:
                raise RuntimeError("Missing or duplicate Core ML CPU evaluation.")
        if y.dtype != np.float32 or list(y.shape) != spec["output"]:
            raise RuntimeError("Invalid Core ML result.")
        return y

    return run, dict(runtime="Core ML", device="CPU_ONLY", macos=platform.mac_ver()[0],
                     version=ct.__version__, host=platform.machine(), extension_sha256=checksum(library))
