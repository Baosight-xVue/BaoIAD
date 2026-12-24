import platform

from ._program import check


def write_ml(path, ops):
    from coremltools.proto import FeatureTypes_pb2, Model_pb2

    model = Model_pb2.Model()
    model.specificationVersion = 4
    model.neuralNetwork.arrayInputShapeMapping = 1
    for f, name, n in [
        (model.description.input.add(), "activation", ops[0][2]),
        (model.description.output.add(), "features", ops[-1][3]),
    ]:
        f.name = name
        f.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32
        f.type.multiArrayType.shape.extend([1, 1, n])
    prev = "activation"
    for i, opts in enumerate(ops):
        item = model.neuralNetwork.layers.add()
        item.name = "block_" + str(opts[0])
        item.input.append(prev)
        prev = "features" if i + 1 == len(ops) else "boundary_" + str(i)
        item.output.append(prev)
        item.custom.className = "BaoIADATenBlock"
        for key, v in zip(("slot", "tag", "nin", "nout"), opts):
            item.custom.parameters[key].intValue = v
    (path / "network.mlmodel").write_bytes(model.SerializeToString(deterministic=True))


def runtime(path, ops, info):
    import coremltools as ct

    check(
        platform.system() == "Darwin" and platform.machine() == "arm64",
        "Apple CPU required",
    )
    net = ct.models.MLModel(
        str(path / "network.mlmodel"), compute_units=ct.ComputeUnit.CPU_ONLY
    )
    layers = net.get_spec().neuralNetwork.layers
    check(
        len(layers) == len(ops)
        and all(x.custom.className == "BaoIADATenBlock" for x in layers),
        "network layers",
    )
    info.update(
        runtime="Core ML",
        device="CPU_ONLY",
        version=ct.__version__,
        host=platform.machine(),
        macOS=platform.mac_ver()[0],
    )

    def run(x):
        return net.predict({"activation": x.reshape(1, 1, -1)})["features"]

    return run
