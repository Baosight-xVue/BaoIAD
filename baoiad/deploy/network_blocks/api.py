"""Export, reload and inspect a trusted network component.

All public inputs are real tensors. Graphs have no access to image IDs, labels,
prediction records or the source module. Keep the returned SHA-256 separately.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from baoiad.deploy.graph import TensorTreeWrapper, unflatten_tensors

from ._program import Capture, Program, check, dump, load, pack, sha
from ._runtime import LOCK, Runtime, build, configure

_FORMATS = frozenset({"onnx", "openvino", "paddle", "coreml", "tensorrt"})
_VERSION = "baoiad.network_blocks.v1"


def _device(fmt: str) -> str:
    check(fmt in _FORMATS, "Supported formats: " + ", ".join(sorted(_FORMATS)))
    if fmt == "tensorrt":
        check(torch.cuda.is_available(), "TensorRT requires CUDA")
        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"


def _abi(device: str) -> dict[str, Any]:
    abi = dict(
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        device=device.split(":")[0],
    )
    if device.startswith("cuda"):
        abi.update(
            gpu=torch.cuda.get_device_name(),
            cudnn=torch.backends.cudnn.version(),
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        )
    return abi


def _require_equal(reference: Tensor, actual: Tensor) -> None:
    check(bool(torch.isfinite(reference).all()), "nonfinite reference output")
    check(
        reference.shape == actual.shape
        and torch.equal(reference.view(torch.int32), actual.view(torch.int32)),
        "Synthetic probe differs from the source component",
    )


def _features(values: tuple[Tensor, ...]) -> list[list[int]]:
    check(
        bool(values)
        and all(t.numel() > 0 and t.dtype == torch.float32 for t in values),
        "Outputs must be nonempty float32 tensors",
    )
    return [list(t.shape) for t in values]


class NetworkComponent(nn.Module):
    """Fixed input shape, tensor-tree output and a receipt for calls made by this instance."""

    def __init__(self, runtime: Runtime, device: str):
        super().__init__()
        self._runtime = runtime
        self._device = device
        meta = runtime.record
        self.method = meta["method"]
        self.component = meta["entries"][0]["component"]
        self._abi = meta["abi"]
        self._graph = meta["entries"][0]["signature"]["graph"]
        self.eval()

    @torch.inference_mode()
    def forward(self, image: Tensor) -> Any:
        with LOCK:
            check(not self.training, "Only evaluation mode is supported")
            check(
                str(image.device) == self._device
                and _device(self._runtime.format) == self._device,
                "Use the same device as the selected runtime",
            )
            check(_abi(self._device) == self._abi, "Arithmetic settings changed")
            check(
                image.dtype == torch.float32
                and list(image.shape) == self._graph["input_shape"],
                "Expected float32 input with the captured shape",
            )
            check(bool(torch.isfinite(image).all()), "nonfinite input")
            arrays = self._runtime.run(0, image.detach().contiguous().cpu().numpy())
            leaves = [torch.from_numpy(x).to(self._device) for x in arrays]
            check(
                all(bool(torch.isfinite(t).all()) for t in leaves),
                "nonfinite component output",
            )
            return unflatten_tensors(leaves, self._graph["output_tree"])

    def receipt(self) -> dict[str, Any]:
        """Return measured counts. Raise if the graph has not executed or any block is missing."""
        import copy

        with LOCK:
            return copy.deepcopy(self._runtime.verify())


@torch.inference_mode()
def export_component(
    module: nn.Module,
    input_shape: tuple[int, ...],
    path: str | Path,
    *,
    method: str,
    component: str,
    format: str,
    library_dir: str | Path | None = None,
) -> str:
    """Record an eval submodule on synthetic images and verify a separate probe.

    A new directory is required. The return value pins graph, state and native
    extension digests. Only pass trusted code and locally compiled libraries.
    A failed check may leave a partial directory, never reuse it.
    """
    with LOCK:
        check(
            isinstance(module, nn.Module)
            and all(not m.training for m in module.modules()),
            "Pass an evaluation-mode module",
        )
        check(method.strip() and component.strip(), "Specify method and component")
        check(
            input_shape
            and all(type(n) == int and n > 0 for n in input_shape)
            and math.prod(input_shape) < 2**31,
            "A fixed positive input shape is required",
        )
        device = _device(format)
        configure(format, library_dir)
        check(
            all(
                str(t.device) == device
                for t in [*module.parameters(), *module.buffers()]
            ),
            "Move module and buffers to the target device before export",
        )
        base = Path(path)
        base.mkdir(parents=True, exist_ok=False)
        root = base / "program"
        weights = root / "weights"
        weights.mkdir(parents=True)
        rng = torch.Generator(device="cpu").manual_seed(314159)

        def sample():
            return (
                torch.randn(input_shape, generator=rng, dtype=torch.float32).to(device)
                * 0.1
            )

        wrapper = TensorTreeWrapper(module)
        x = sample()
        capture = Capture(x)
        with capture:
            out = wrapper(x)
        shapes = _features(out)
        plan = capture.make(out, weights)
        check(
            plan["ops"] and plan["weights"],
            "Expected a parameterized network component",
        )
        engine = Program(plan, weights, device)
        probe = sample()
        native = wrapper(probe.clone())
        check(_features(native) == shapes, "Variable output shape")
        expected = pack(native)
        _require_equal(expected, engine.run(probe.clone()))
        plan_path = root / "p0.json"
        dump(plan_path, plan)
        entry = dict(
            component=component,
            index=0,
            filename="p0.json",
            digest=sha(plan_path),
            ops=len(plan["ops"]),
            blocks=len(plan["blocks"]),
            signature=dict(
                graph=dict(
                    input_shape=list(input_shape),
                    output_shapes=shapes,
                    output_tree=wrapper.output_tree,
                )
            ),
        )
        dump(
            root / "index.json",
            dict(
                schema=_VERSION,
                source="eval",
                method=method,
                entries=[entry],
                abi=_abi(device),
            ),
        )
        dest = base / "graph"
        build(root, dest, format)
        manifest = sha(dest / "bundle.json")
        runtime = _open_bundle(base, manifest, library_dir)
        from baoiad.deploy.graph import flatten_tensors

        result, tree = flatten_tensors(runtime(probe))
        check(tree == wrapper.output_tree, "Runtime output structure differs")
        _require_equal(expected, pack(result))
        receipt = runtime.receipt()
        # A partially exported or untested directory cannot be loaded via the public API.
        dump(base / "verified.json", dict(manifest=manifest, synthetic_probe=receipt))
        return manifest


def load_component(
    path: str | Path,
    *,
    expected_sha256: str,
    trusted: bool = False,
    library_dir: str | Path | None = None,
) -> NetworkComponent:
    """Load locally trusted artifacts with a separately stored manifest digest.

    Digest pinning detects changes. It does not make an unknown network or
    extension safe. TensorRT plans in particular contain executable code.
    """
    if trusted is not True:
        raise PermissionError(
            "Only load trusted local graphs and extensions with trusted=True"
        )
    with LOCK:
        base = Path(path).resolve(strict=True)
        check(
            sha(base / "graph/bundle.json") == expected_sha256,
            "Manifest digest mismatch",
        )
        ready = base / "verified.json"
        check(
            ready.is_file()
            and not ready.is_symlink()
            and load(ready)["manifest"] == expected_sha256,
            "Export did not complete its synthetic probe",
        )
        return _open_bundle(base, expected_sha256, library_dir)


def _open_bundle(
    base: Path, expected_sha256: str, library_dir: str | Path | None
) -> NetworkComponent:
    root = base / "program"
    dest = base / "graph"
    meta = dest / "bundle.json"
    check(sha(meta) == expected_sha256, "Manifest digest mismatch")
    spec = load(meta)
    check(
        not any(t.is_symlink() for d in (root, dest) for t in [d, *d.rglob("*")]),
        "Unexpected symlink",
    )
    check(sha(root / "index.json") == spec["sha"], "Program digest mismatch")
    record = load(root / "index.json")
    fmt = spec["format"]
    device = _device(fmt)
    check(
        record["schema"] == _VERSION and record["abi"] == _abi(device),
        "Runtime version or arithmetic mismatch",
    )
    check(
        len(record["entries"]) == 1 and record["entries"][0]["index"] == 0,
        "Only one profile per export",
    )
    check(record["entries"][0]["filename"] == "p0.json", "Unexpected capture path")
    check(
        spec["extension_sha256"] == configure(fmt, library_dir),
        "Extension digest mismatch",
    )
    check(
        set(spec["files"])
        == {
            str(p.relative_to(dest))
            for p in dest.rglob("*")
            if p.is_file() and p != meta
        },
        "Unexpected graph files",
    )
    out = NetworkComponent(Runtime(root, dest, fmt, device), device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return out
