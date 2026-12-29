"""Lower a trusted static image network to data-only ATen blocks.
The runtime reads tensor parameters and an ordered list of ATen operations;
it cannot import a detector, load a TorchScript model, or access image IDs.
"""

import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ._operators import ALLOWED


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def dump(p, x):
    with Path(p).open("x") as f:
        json.dump(x, f, separators=(",", ":"), allow_nan=False)


def flatten(a):
    if isinstance(a, (list, tuple)):
        return [v for t in a for v in flatten(t)]
    if not isinstance(a, torch.Tensor):
        raise TypeError(type(a))
    return [a]


def desc(t):
    return [str(t.dtype).split(".")[-1], list(t.shape), list(t.stride()), t.device.type]


def numel(d):
    return math.prod(d[1])


def _slice_alignment(d):
    """Largest power-of-two divisor of this slice's length in FP32 elements."""
    count = numel(d)
    return count & -count


def check(x, msg):
    if not x:
        raise ValueError(msg)


def target(dev, device):
    return device if dev == "cuda" else dev


class Capture(TorchDispatchMode):
    def __init__(self, x):
        super().__init__()
        self.dims = []
        self.keys = {}
        self.const = {}
        self.steps = []
        self.alloc(x)

    def alloc(self, t):
        k = len(self.dims)
        self.dims.append(desc(t))
        self.keys[t._cdata] = (torch._C._WeakTensorRef(t), k)
        return k

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        return self.dispatch(fn, types, args, kwargs)

    def dispatch(self, fn, types, args=(), kwargs=None):
        reads = []
        writes = []

        def arg(x):
            if isinstance(x, torch.Tensor):
                known = self.keys.get(x._cdata)
                if known and not known[0].expired():
                    i = known[1]
                else:
                    i = self.alloc(x)
                    self.const[i] = x.detach()
                reads.append(i)
                return {"t": i}
            if isinstance(x, (tuple, list)):
                return [arg(a) for a in x]
            if isinstance(x, torch.device):
                return {"d": x.type}
            if isinstance(x, (torch.dtype, torch.layout, torch.memory_format)):
                return {"a": str(x).split(".")[-1]}
            if isinstance(x, float) and not math.isfinite(x):
                return {"float": str(x)}
            check(isinstance(x, (int, float, str, bool, type(None))), str(type(x)))
            return x

        def output(x):
            if isinstance(x, torch.Tensor):
                i = self.alloc(x)
                writes.append(i)
                return i
            if isinstance(x, (tuple, list)):
                return [output(y) for y in x]
            if x is None:
                return None
            raise ValueError(("non-tensor computed result", str(fn), type(x)))

        op = str(fn)
        if op.split(".")[1] in (
            "size",
            "dim",
            "numel",
            "stride",
            "is_contiguous",
            "sym_size",
            "sym_numel",
            "storage_offset",
        ):
            return fn(*args, **(kwargs or {}))
        if op.split(".")[1] in (
            "Int",
            "Bool",
            "Float",
            "ScalarImplicit",
            "IntImplicit",
            "_local_scalar_dense",
            "item",
        ) and isinstance(args[0], torch.Tensor):
            t = args[0]
            a = self.keys.get(t._cdata)
            if a and not a[0].expired() and a[1] not in self.const:
                affected = {0}
                for step in self.steps:
                    if affected.intersection(step[4]):
                        affected.update(step[5])
                check(a[1] not in affected, ("input-dependent scalar", a[1]))
            return fn(*args, **(kwargs or {}))
        if "dropout" in op and len(args) >= 3 and args[2] is False:
            return args[0]
        check(op in ALLOWED, "unsupported dynamic op " + op)
        a = arg(args)
        kw = {k: arg(v) for k, v in (kwargs or {}).items()}
        y = fn(*args, **(kwargs or {}))
        o = output(y)
        self.steps.append([op, a, kw, o, reads, writes])
        return y

    def make(self, y, folder):
        outputs = [self.keys[v._cdata][1] for v in flatten(y)]
        # Each output must depend on the input. A constant result is not an inference graph.
        reachable = {0}
        for op, _, _, _, reads, writes in self.steps:
            if reachable.intersection(reads):
                reachable.update(writes)
        check(
            outputs and set(outputs).issubset(reachable) and 0 not in outputs,
            "unused input or passthrough",
        )
        live = set(outputs)
        slots = [None] * (len(self.steps) + 1)
        slots[-1] = sorted(live)
        for n in range(len(self.steps) - 1, -1, -1):
            op, a, kw, o, reads, writes = self.steps[n]
            live.difference_update(writes)
            live.update(i for i in reads if i not in self.const)
            slots[n] = sorted(live)
        check(
            slots[0] == [0] and len(outputs) == len(set(outputs)),
            ("unbound inputs/outputs", slots[0], outputs),
        )
        slots[-1] = outputs
        weights = {}
        for i, t in self.const.items():
            raw = t.cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            ident = hashlib.sha256(raw).hexdigest()
            wp = folder / (ident + ".bin")
            if not wp.exists():
                with wp.open("xb") as f:
                    f.write(memoryview(raw))
            weights[str(i)] = ident
        # Prefer a small live tensor set at block boundaries. No outputs are cached.
        cuts = [0]
        n = len(self.steps)
        span = max(4, min(90, (n + 5) // 6))
        while n - cuts[-1] > span * 1.5:
            a = cuts[-1] + max(1, span // 2)
            b = min(n, a + span)
            opts = [
                i
                for i in range(a, b)
                if slots[i]
                and all(
                    self.dims[k][0] in ("float32", "float16")
                    and numel(self.dims[k]) > 0
                    and self.dims[k][3] == self.dims[0][3]
                    for k in slots[i]
                )
            ]
            if not opts:
                opts = [
                    i
                    for i in range(b, n)
                    if slots[i]
                    and all(
                        self.dims[k][0] in ("float32", "float16")
                        and numel(self.dims[k]) > 0
                        and self.dims[k][3] == self.dims[0][3]
                        for k in slots[i]
                    )
                ][:2]
            if not opts:
                break

            def cost(i, a=a):
                return (
                    len(slots[i]),
                    sum(numel(self.dims[k]) for k in slots[i]),
                    abs(i - a - span // 2),
                )

            cuts.append(min(opts, key=cost))
        cuts.append(n)
        # A leading scalar offsets every following feature by four bytes.
        # Place more strongly aligned slices first on internal edges only.
        # Both neighbors use the same slot order. Serialized plans keep theirs.
        for boundary in cuts[1:-1]:
            slots[boundary].sort(
                key=lambda key: _slice_alignment(self.dims[key]), reverse=True
            )
        blocks = [
            dict(start=a, end=b, inputs=slots[a], outputs=slots[b])
            for a, b in zip(cuts, cuts[1:])
        ]
        check(
            all(self.dims[i][0] in ("float32", "float16") for i in [0] + outputs),
            "only FP32/FP16 tensors can cross block boundaries",
        )
        return dict(ops=self.steps, weights=weights, dims=self.dims, blocks=blocks)


def unpack(vec, keys, dims):
    offset = 0
    vals = {}
    for i in keys:
        dtype, size, stride, dev = dims[i]
        count = math.prod(size)
        t = vec.narrow(0, offset, count).reshape(size)
        t = t.to(getattr(torch, dtype))
        if tuple(t.stride()) != tuple(stride):
            if any(a == 0 and b > 1 for a, b in zip(stride, size)):
                cut = tuple(slice(0, 1) if a == 0 else slice(None) for a in stride)
                t = t[cut].contiguous().expand(size)
            else:
                t = torch.empty_strided(
                    size, stride, dtype=t.dtype, device=t.device
                ).copy_(t)
        vals[i] = t
        offset += count
    check(offset == vec.numel(), "invalid packed tensor length")
    return vals


def pack(ts):
    ts = [t.float() for t in ts]
    if len(ts) == 1:
        return ts[0].reshape(-1).contiguous()
    return torch.cat([v.reshape(-1) for v in ts])


class Program:
    def __init__(self, d, wp, device="cpu", cache=None):
        self.desc = d
        self.device = device
        self.params = {}
        self.tasks = []
        self.dims = d["dims"]
        self.blocks = d["blocks"]
        if cache is None:
            cache = {}
        for k, h in d["weights"].items():
            i = int(k)
            dt, size, stride, dev = self.dims[i]
            dev = target(dev, device)
            key = (h, dt, tuple(size), tuple(stride), dev)
            if key not in cache:
                check(
                    len(h) == 64 and all(x in "0123456789abcdef" for x in h),
                    "invalid parameter hash",
                )
                f = wp / (h + ".bin")
                check(not f.is_symlink() and sha(f) == h, "parameter integrity")
                dtype = getattr(torch, dt)
                n = math.prod(size)
                check(
                    f.stat().st_size == n * torch.empty((), dtype=dtype).element_size(),
                    "parameter shape",
                )
                t = torch.from_file(str(f), size=n, dtype=dtype).reshape(size).to(dev)
                if list(t.stride()) != stride:
                    t = torch.empty_strided(
                        size, stride, dtype=dtype, device=dev
                    ).copy_(t)
                cache[key] = t
            self.params[i] = cache[key]

        def bind(x):
            if isinstance(x, list):
                fs = [bind(y) for y in x]
                return lambda vs: [f(vs) for f in fs]
            if isinstance(x, dict):
                if "t" in x:
                    i = x["t"]
                    if i not in self.params:
                        return lambda vs: vs[i]
                    x = self.params[i]
                elif "a" in x:
                    a = x["a"]
                    check(
                        a.isidentifier() and not a.startswith("_"), "invalid torch type"
                    )
                    x = getattr(torch, a)
                    check(
                        isinstance(x, (torch.dtype, torch.layout, torch.memory_format)),
                        a,
                    )
                elif "d" in x:
                    x = torch.device(target(x["d"], device))
                elif "float" in x:
                    x = float(x["float"])
                else:
                    raise ValueError("unknown argument type")
            return lambda vs: x

        for b in self.blocks:
            sizes = [
                sum(numel(self.dims[k]) for k in b[g]) for g in ["inputs", "outputs"]
            ]
            b.update(nin=sizes[0], nout=sizes[1])
            seq = d["ops"][b["start"] : b["end"]]
            last = {k: i for i, op in enumerate(seq) for k in op[4]}
            run = []
            for i, (op, args, kw, out, reads, writes) in enumerate(seq):
                space, name, overload = op.split(".")
                check(op in ALLOWED, "invalid operator")
                fn = getattr(getattr(getattr(torch.ops, space), name), overload)
                check(isinstance(fn, torch._ops.OpOverload), op)
                if isinstance(out, list):
                    check(all(type(t) == int or t is None for t in out), op)
                remove = [
                    k
                    for k in set(reads + writes)
                    if k not in self.params
                    and k not in b["outputs"]
                    and last.get(k, i) == i
                ]
                run.append(
                    (fn, bind(args), {k: bind(v) for k, v in kw.items()}, out, remove)
                )
            self.tasks.append(run)

    def block(self, idx, x):
        b = self.blocks[idx]
        vs = unpack(x, b["inputs"], self.dims)
        for fn, af, kw, out, remove in self.tasks[idx]:
            y = fn(*af(vs), **{k: f(vs) for k, f in kw.items()})
            if isinstance(out, list):
                for k, v in zip(out, y, strict=True):
                    if k is not None:
                        vs[k] = v
            elif out is not None:
                vs[out] = y
            for k in remove:
                vs.pop(k, None)
        return pack([vs[i] for i in b["outputs"]])

    def run(self, x):
        x = x.reshape(-1)
        for j in range(len(self.blocks)):
            x = self.block(j, x.clone())
        return x
