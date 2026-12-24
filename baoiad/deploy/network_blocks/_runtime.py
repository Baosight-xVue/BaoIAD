"""One fixed-shape component graph per format and profile. All kernels use the
serialized operator specification. Explicit process-local extension binding only."""

import ctypes
import functools
import math
import threading
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ._program import Program, check, dump, load, sha

# One copy of each optional extension per process. The native ABI keeps
# one active callback. Serialize construction and execution across instances.
LOCK = threading.RLock()
LIBRARIES = {}


def configure(fmt, directory):
    if fmt == "openvino":
        return None
    check(
        directory is not None,
        "Pass the directory of locally built, trusted extensions.",
    )
    rel = dict(
        onnx="ort.so",
        paddle="paddle/baoiad_aten_ops/baoiad_aten_ops.so",
        coreml="blocks.dylib",
        tensorrt="trt.so",
    )[fmt]
    folder = Path(directory).resolve(strict=True)
    path = (folder / rel).resolve(strict=True)
    check(path.is_relative_to(folder) and path.is_file(), "invalid extension path")
    signature = sha(path)
    check(
        LIBRARIES.setdefault(fmt, (path, signature)) == (path, signature),
        "extension changed in this process",
    )
    return signature


def spec(entry, d):
    base = entry["index"] * 10000
    tag = int(entry["digest"][:7], 16) or 1
    return [(base + j, tag, b["nin"], b["nout"]) for j, b in enumerate(d["blocks"])]


@functools.lru_cache(None)
def paddle_api():
    import paddle
    from paddle.utils.cpp_extension.cpp_extension import _import_module_from_library

    mod = _import_module_from_library("baoiad_aten_ops", str(lib("paddle").parent))
    return paddle, mod


def lib(fmt):
    return LIBRARIES[fmt][0]


def custom(context=None):
    import openvino as ov

    class BaoIADBlock(ov.Op):
        def __init__(self, inputs=None):
            super().__init__(self, inputs)
            if inputs is not None:
                self.constructor_validate_and_infer_types()

        def validate_and_infer_types(self):
            v = self.input_value(1).get_node().get_data().tolist()
            check(len(v) == 4 and v[2:][0] > 0 and v[3] > 0, "block descriptor")
            self.set_output_type(0, ov.Type.f32, ov.PartialShape([int(v[3])]))

        def visit_attributes(self, visitor):
            return True

        def clone_with_new_inputs(self, inputs):
            return BaoIADBlock(inputs)

        def has_evaluate(self):
            return True

        def evaluate(self, outputs, inputs):
            x = inputs[0].data
            check(x.dtype == np.float32 and inputs[1].data.size == 4, "OV block input")
            context.eval_cpu(*map(int, inputs[1].data.tolist()), x, outputs[0].data)
            return True

    return BaoIADBlock


def write(fmt, path, ops):
    ni = ops[0][2]
    no = ops[-1][3]
    if fmt == "onnx":
        import onnx
        from onnx import helper as h

        def make(t, n):
            return h.make_tensor_value_info(t, onnx.TensorProto.FLOAT, [n])

        domain = "com.baoiad.blocks"
        nodes = []
        for i, (idx, tag, a, b) in enumerate(ops):
            nodes.append(
                h.make_node(
                    "AtenBlock",
                    ["v" + str(i)],
                    ["v" + str(i + 1)],
                    name="block_" + str(idx),
                    domain=domain,
                    slot=idx,
                    tag=tag,
                    input_size=a,
                    output_size=b,
                )
            )
        graph = h.make_graph(
            nodes, "BaoIAD_network", [make("v0", ni)], [make("v" + str(len(nodes)), no)]
        )
        model = h.make_model(
            graph,
            ir_version=9,
            opset_imports=[h.make_opsetid("", 17), h.make_opsetid(domain, 1)],
        )
        onnx.checker.check_model(model)
        onnx.save(model, path / "component.onnx")
    elif fmt == "openvino":
        import openvino as ov
        from openvino import opset13 as op

        block = custom()
        x = y = op.parameter([ni], np.float32, name="activation")
        for q in ops:
            y = block([y, op.constant(np.array(q, dtype=np.int64))])
            y.set_friendly_name("block_" + str(q[0]))
        ov.save_model(
            ov.Model([y], [x], "BaoIAD_network"),
            str(path / "component.xml"),
            compress_to_fp16=False,
        )
    elif fmt == "paddle":
        paddle, ext = paddle_api()

        class Net(paddle.nn.Layer):
            def __init__(self, layers):
                super().__init__()
                self.layers = layers

            def forward(self, data):
                v = data
                for i in range(len(self.layers)):
                    a = self.layers[i]
                    v = ext.baoiad_aten_block(v, a[0], a[1], a[2], a[3])
                return v

        graph = paddle.jit.to_static(
            Net(ops).eval(),
            input_spec=[
                paddle.static.InputSpec(shape=[ni], dtype="float32", name="activation")
            ],
            full_graph=True,
        )
        paddle.jit.save(graph, str(path / "component"))
        check(
            (path / "component.json").read_bytes().count(b"baoiad_aten_block")
            >= len(ops),
            "Paddle static graph",
        )
    elif fmt == "coreml":
        from ._apple import write_ml

        write_ml(path, ops)
    elif fmt == "tensorrt":
        from ._trt import write_trt

        write_trt(path, ops)
    else:
        raise ValueError(fmt)


def build(root, dst, fmt):
    index = root / "index.json"
    record = load(index)
    dst.mkdir(exist_ok=False, parents=True)
    for entry in record["entries"]:
        f = root / entry["filename"]
        check(sha(f) == entry["digest"], "graph integrity")
        folder = dst / ("p" + str(entry["index"]))
        folder.mkdir()
        write(fmt, folder, spec(entry, load(f)))
    meta = dict(
        method=record["method"],
        sha=sha(index),
        source=record["source"],
        extension_sha256=None if fmt == "openvino" else sha(lib(fmt)),
        format=fmt,
        exporter=sha(__file__),
        files={str(t.relative_to(dst)): sha(t) for t in dst.rglob("*") if t.is_file()},
    )
    check(meta["files"], "no graphs")
    dump(dst / "bundle.json", meta)


callback_type = ctypes.CFUNCTYPE(
    ctypes.c_int, *([ctypes.c_int] * 4 + [ctypes.c_void_p] * 3)
)


def cpu_array(p, n):
    check(p and 0 < n <= 2147483647, "buffer")
    return np.ctypeslib.as_array((ctypes.c_float * n).from_address(p))


class Dispatch:
    def __init__(self, fmt):
        self.fmt = fmt
        self.kernels = {}
        self.events = Counter()
        self.fail = None
        self.weights = {}
        self.threads = torch.get_num_threads()
        if fmt != "openvino":
            if fmt == "paddle":
                paddle_api()
            self.lib = ctypes.CDLL(str(lib(fmt)))
            self.callback = callback_type(self.native)
            self.lib.baoiad_bind_blocks.argtypes = [callback_type]
            self.lib.baoiad_bind_blocks.restype = None

    def register(self, entry, desc, root, device):
        p = Program(desc, root / "weights", device, self.weights)
        seq = spec(entry, desc)
        for i, (j, tag, a, b) in enumerate(seq):
            check(j not in self.kernels, "duplicate reference")
            self.kernels[j] = (tag, a, b, p, i)
        return seq

    def eval_cpu(self, j, tag, a, b, x, y):
        with torch.inference_mode():
            tt, aa, bb, p, i = self.kernels[j]
            check(
                (tag, a, b) == (tt, aa, bb) and x.size == a and y.size == b,
                "CPU block mismatch",
            )
            check(
                torch.get_num_threads() == self.threads, "ATen thread settings changed"
            )
            t = torch.from_numpy(x.reshape(-1)).clone().to(p.device)
            z = p.block(i, t).cpu().numpy()
            check(z.size == b and z.dtype == np.float32, "output")
            np.copyto(y.reshape(-1), z)
            self.events[j] += 1

    def native(self, j, tag, a, b, x, y, stream):
        try:
            tt, aa, bb, p, i = self.kernels[j]
            check((tag, a, b) == (tt, aa, bb), "unauthorized graph")
            if self.fmt == "tensorrt":
                from ._trt import gpu_block

                gpu_block(p, i, x, y, a, b, stream)
                self.events[j] += 1
            else:
                self.eval_cpu(j, tag, a, b, cpu_array(x, a), cpu_array(y, b))
            return 0
        except BaseException as exc:
            self.fail = repr(exc)
            return -1


def graph_runtime(fmt, path, ops, ctx):
    info = dict(
        backend=fmt, kernels="ATen custom network blocks", device="cpu", blocks=len(ops)
    )
    if fmt != "openvino":
        info["extension"] = sha(lib(fmt))
    if fmt == "onnx":
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opt.register_custom_ops_library(str(lib(fmt)))
        sess = ort.InferenceSession(
            str(path / "component.onnx"),
            sess_options=opt,
            providers=["CPUExecutionProvider"],
        )
        check(sess.get_providers() == ["CPUExecutionProvider"], "ORT CPU")
        info.update(runtime="ONNX Runtime", version=ort.__version__)

        def run(x):
            return sess.run(None, {"v0": x})[0]
    elif fmt == "openvino":
        import openvino as ov

        core = ov.Core()
        block = custom(ctx)
        core.add_extension(block)
        net = core.read_model(str(path / "component.xml"))
        check(
            len([i for i in net.get_ops() if i.get_type_name() == "BaoIADBlock"])
            == len(ops),
            "OV blocks",
        )
        model = core.compile_model(
            net,
            "CPU",
            {
                "INFERENCE_PRECISION_HINT": ov.Type.f32,
                "INFERENCE_NUM_THREADS": 2,
                "NUM_STREAMS": 1,
            },
        )
        check(list(model.get_property("EXECUTION_DEVICES")) == ["CPU"], "OV CPU")
        info.update(runtime="OpenVINO", version=ov.__version__)

        def run(x):
            _ = core, block
            return model([x])[0]
    elif fmt == "paddle":
        paddle, _ = paddle_api()
        net = paddle.jit.load(str(path / "component"))
        net.eval()
        info.update(runtime="PaddlePaddle JIT", version=paddle.__version__)

        def run(x):
            with paddle.no_grad():
                y = net(paddle.to_tensor(x, place=paddle.CPUPlace()))
            check(y.place.is_cpu_place() and y.dtype == paddle.float32, "Paddle CPU")
            return y.numpy()
    elif fmt == "coreml":
        from ._apple import runtime

        run = runtime(path, ops, info)
    elif fmt == "tensorrt":
        from ._trt import runtime

        run = runtime(path, ops, info)
    else:
        raise ValueError(fmt)
    return run, info


class Runtime:
    def __init__(self, root, dst, fmt, device="cpu"):
        index = root / "index.json"
        self.record = record = load(index)
        self.manifest = sha(dst / "bundle.json")
        meta = load(dst / "bundle.json")
        check(
            (meta["format"], meta["method"], meta["sha"], meta["source"])
            == (fmt, record["method"], sha(index), record["source"]),
            "plan",
        )
        for name, h in meta["files"].items():
            check(
                (dst / name).resolve().is_relative_to(dst.resolve())
                and sha(dst / name) == h,
                "graph changed",
            )
        self.ctx = ctx = Dispatch(fmt)
        self.executors = {}
        self.calls = Counter()
        self.infos = []
        self.steps = {}
        self.format = fmt
        for entry in record["entries"]:
            j = entry["index"]
            f = root / entry["filename"]
            check(
                f.resolve().is_relative_to(root.resolve())
                and sha(f) == entry["digest"],
                "graph changed",
            )
            d = load(f)
            seq = ctx.register(entry, d, root, device)
            executor, info = graph_runtime(fmt, dst / ("p" + str(j)), seq, ctx)
            info.update(
                component=entry["component"],
                index=j,
                graph=entry["digest"],
                ops=entry["ops"],
                arithmetic=device,
            )
            self.infos.append(info)
            self.executors[j] = (executor, entry["signature"]["graph"], seq)
            self.steps[j] = [i[0] for i in seq]

    def run(self, j, x):
        with LOCK:
            if self.format == "openvino":
                return self._invoke(j, x)
            self.ctx.lib.baoiad_bind_blocks(self.ctx.callback)
            try:
                return self._invoke(j, x)
            finally:
                self.ctx.lib.baoiad_bind_blocks(callback_type())

    def _invoke(self, j, x):
        run, g, ops = self.executors[j]
        seen = self.ctx.events.copy()
        check(
            not self.ctx.fail
            and x.dtype == np.float32
            and list(x.shape) == g["input_shape"],
            "input shape",
        )
        y = run(np.ascontiguousarray(x).reshape(-1)).reshape(-1)
        delta = self.ctx.events - seen
        check(
            not self.ctx.fail and delta == Counter(self.steps[j]),
            ("block count", delta, self.ctx.fail),
        )
        check(y.dtype == np.float32 and y.size == ops[-1][3], "output shape")
        self.calls[j] += 1
        res = []
        start = 0
        for shape in g["output_shapes"]:
            end = start + math.prod(shape)
            res.append(y[start:end].reshape(shape).copy())
            start = end
        check(start == y.size, "components")
        return res

    def verify(self):
        totals = Counter()
        for j, n in self.calls.items():
            totals.update({i: n for i in self.steps[j]})
        check(
            self.calls and totals == self.ctx.events and not self.ctx.fail,
            "actual block counts",
        )
        return dict(
            counts=dict(self.calls),
            blocks=dict(totals),
            runtime=self.infos,
            manifest=self.manifest,
        )
