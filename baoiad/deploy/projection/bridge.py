"""Export, validate and substitute learned image projections in an existing frozen model.

A projection artifact supplements a native model. It never contains predicted scores,
retrieval outputs, example images, or a callable fallback to the unexported module.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Callable

import numpy as np


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _read(root):
    doc = json.loads((root / "projection.json").read_text(encoding="utf-8"))
    if doc.get("version") != 1 or not doc["profiles"] or not doc["files"]:
        raise ValueError("Invalid projection manifest.")
    for key, value in doc["files"].items():
        member = (root / key).resolve(strict=True)
        if Path(key).is_absolute() or not member.is_relative_to(root) or checksum(member) != value:
            raise ValueError(f"Changed projection artifact {key}.")
    if _files(root) != doc["files"]:
        raise ValueError("Unexpected projection artifact members.")
    return doc


def _files(root):
    return {path.relative_to(root).as_posix(): checksum(path)
            for path in sorted(root.rglob("*"))
            if path.is_file() and path != root / "projection.json"}


def _padding(module):
    import torch
    if module.__class__.__name__ == "Conv2dStaticSamePadding":
        layer = module.static_padding
        if isinstance(layer, torch.nn.ZeroPad2d):
            return "constant", list(layer.padding), 0
        if not isinstance(layer, torch.nn.Identity):
            raise ValueError(f"Unknown padding implementation {layer!r}.")
    if module.padding_mode != "zeros":
        if module.padding_mode not in ("reflect", "replicate", "circular"):
            raise ValueError("Unsupported padding mode.")
        return module.padding_mode, list(module._reversed_padding_repeated_twice), 0
    if isinstance(module.padding, str) or len(set(module.padding)) != 1:
        raise ValueError("Unsupported padding size.")
    return "none", [0, 0, 0, 0], int(module.padding[0])


def describe(module, name, chw):
    """Bind to the weight values actually present after checkpoint restoration."""
    import torch
    if module.training or not isinstance(module, torch.nn.Conv2d):
        raise ValueError(f"{name} must be an evaluation-mode Conv2d.")
    if type(module) is not torch.nn.Conv2d and type(module).__name__ != "Conv2dStaticSamePadding":
        raise ValueError(f"Unsupported forward implementation {type(module).__name__}.")
    if (module.groups != 1 or tuple(module.dilation) != (1, 1) or len(set(module.kernel_size)) != 1
            or len(set(module.stride)) != 1 or tuple(module.weight.shape[:2]) != (module.out_channels, module.in_channels)):
        raise ValueError(f"{name} has unsupported convolution geometry.")
    if module.weight.dtype != torch.float32 or (module.bias is not None and module.bias.dtype != torch.float32):
        raise TypeError("Projection weights must be FP32.")
    weight = module.weight.detach().cpu().numpy().transpose(2, 3, 1, 0).copy()
    bias = (module.bias.detach().cpu().numpy().copy() if module.bias is not None
            else np.zeros(module.out_channels, dtype=np.float32)).reshape(1, 1, 1, -1)
    if not np.isfinite(weight).all() or not np.isfinite(bias).all() or not weight.any():
        raise ValueError("Invalid projection parameters.")
    mode, external, pad = _padding(module)
    c, h, w = map(int, chw)
    if c != module.in_channels or min(h, w) <= 0:
        raise ValueError("The input shape does not match the selected module.")
    left, right, top, bottom = external
    h_in, w_in = h + top + bottom, w + left + right
    stride, kernel = int(module.stride[0]), int(module.kernel_size[0])
    out = [(n + 2 * pad - kernel) // stride + 1 for n in (h_in, w_in)]
    if min(out) < 1:
        raise ValueError("Empty projection output.")
    spec = dict(component=name, raw=[c, h, w], input=[1, c, h_in, w_in],
                output=[1, int(module.out_channels), *out], stride=stride, pad=pad,
                external_pad=external, padding_mode=mode, kernel=kernel, bias=module.bias is not None,
                weights_sha256=hashlib.sha256(weight.tobytes()).hexdigest(),
                bias_sha256=hashlib.sha256(bias.tobytes()).hexdigest())
    reduction = getattr(module, "_baoiad_reduction", 0)
    if reduction == 32:
        if (kernel % 2 or stride != kernel or pad or mode != "none" or c != 3 or h % kernel
                or w % kernel or module.out_channels % 16 or module.bias is None):
            raise ValueError("Invalid TF32 RGB patch projection.")
        spec["reduction"] = 32
    elif reduction:
        if (reduction not in (4, 8) or module.bias is not None or kernel != 1 or stride != 1
                or pad or mode != "none" or module.in_channels % 16 or module.out_channels % 16):
            raise ValueError("Invalid grouped FP16 patch profile.")
        spec["reduction"] = reduction
    return spec, weight, bias


def prepare(model, selected, native_id: str, root):
    """Persist the selected weights and geometry in an intermediate export directory."""
    if not native_id or not selected:
        raise ValueError("Provide a frozen model ID and at least one learned layer.")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    profiles = []
    seen = set()
    for name, shapes in selected.items():
        module = model.get_submodule(name)
        if id(module) in seen or not shapes:
            raise ValueError("Empty shape list or repeated module alias.")
        seen.add(id(module))
        for shape in shapes:
            spec, weight, bias = describe(module, name, shape)
            if spec in profiles:
                raise ValueError("Repeated projection profile.")
            np.savez(root / f"p{len(profiles)}.npz", weight=weight, bias=bias)
            profiles.append(spec)
    _save(root / "projection.json", dict(version=1, format="weights", native_id=native_id,
                                         profiles=profiles, files=_files(root)))


def export(weights, target, output, *, writer=None):
    """Create a backend artifact for every declared fixed spatial resolution."""
    from .cpu import write_onnx, write_openvino, write_torchscript

    root = Path(weights).resolve(strict=True)
    meta = _read(root)
    if meta["format"] != "weights":
        raise ValueError("Expected intermediate weights.")
    output = Path(output).resolve()
    if writer is None:
        writer = {"torchscript": write_torchscript, "onnx": write_onnx,
                  "openvino": write_openvino}[target]
    output.mkdir(parents=True, exist_ok=False)
    for i, spec in enumerate(meta["profiles"]):
        if spec.get("reduction") and target == "torchscript" and writer is write_torchscript:
            raise ValueError("Grouped projections require an explicitly supported TorchScript writer.")
        path = output / f"p{i}"
        path.mkdir()
        with np.load(root / f"p{i}.npz", allow_pickle=False) as arrays:
            w, b = arrays["weight"], arrays["bias"]
            if (hashlib.sha256(w.tobytes()).hexdigest() != spec["weights_sha256"]
                    or hashlib.sha256(b.tobytes()).hexdigest() != spec["bias_sha256"]):
                raise ValueError("Projection weights differ from the captured module.")
            writer(path, spec, w, b)
    meta.update(format=target, files=_files(output))
    _save(output / "projection.json", meta)


class MountedProjection:
    """Own live target calls, preserve ordinary module hooks and restore on close."""

    def __init__(self, model, native_id, root, *, target, plugin=None, loader=None):
        from .cpu import load_cpu

        root = Path(root).resolve(strict=True)
        meta = _read(root)
        if meta["native_id"] != native_id or meta["format"] != target:
            raise ValueError("This artifact belongs to another model or runtime.")
        self.counts, self.profile_calls, self.runtime_info = {}, {}, []
        by_name, modules = {}, {}
        precision = {0: "fp32", 4: "fp16_grouped", 8: "fp16_grouped", 32: "tf32_products"}
        kinds = set()
        # Validate all shapes and weights before opening any backend sessions.
        for i, spec in enumerate(meta["profiles"]):
            name = spec["component"]
            module = model.get_submodule(name)
            if (getattr(module, "_baoiad_projection", False) or "forward" in module.__dict__
                    or any(module is other and key != name for key, other in modules.items())):
                raise ValueError(f"Existing forward adapter or repeated alias at {name}.")
            modules[name] = module
            actual, _, _ = describe(module, name, spec["raw"])
            if actual != spec:
                raise ValueError(f"Model layer {name} differs from the deployed state.")
            kinds.add(precision[spec.get("reduction", 0)])
            key = tuple(spec["raw"])
            options = by_name.setdefault(name, {})
            if key in options:
                raise ValueError("Duplicate spatial profile.")
            options[key] = i
        if not by_name:
            raise ValueError("An empty deployment cannot be mounted.")
        self.scope = dict(level="learned_image_projection", converted=list(by_name),
                          native_remaining="other network layers, scoring and post-processing",
                          format=target, custom_operator=(target != "torchscript"),
                          precision=next(iter(kinds)) if len(kinds) == 1 else "mixed",
                          profile_batch=1, profiles=meta["profiles"], runtimes=self.runtime_info,
                          artifact_sha256=checksum(root / "projection.json"), files=meta["files"])
        with ExitStack() as cleanup:
            sessions = []
            for i, spec in enumerate(meta["profiles"]):
                name = spec["component"]
                execute, info = (loader or load_cpu)(target, root / f"p{i}", spec, plugin)
                if hasattr(execute, "close"):
                    cleanup.callback(execute.close)
                if not callable(execute) or not isinstance(info, dict) or not info.get("runtime"):
                    raise ValueError(f"Unidentified projection runtime for {name}.")
                sessions.append((str(i), spec, execute))
                self.runtime_info.append(dict(profile=i, component=name, **info))
                self.counts[name] = 0
                self.profile_calls[str(i)] = 0
            for name, indices in by_name.items():
                profiles = {key: sessions[i] for key, i in indices.items()}
                self._attach(modules[name], self._forward(name, profiles), cleanup)
            self._cleanup = cleanup.pop_all()

    @staticmethod
    def _attach(module, forward, cleanup):
        if getattr(module, "_baoiad_projection", False) or "forward" in module.__dict__:
            raise ValueError("Refusing to replace an existing forward adapter.")
        module._baoiad_projection = True
        cleanup.callback(delattr, module, "_baoiad_projection")
        module.forward = forward

        def restore():
            if module.__dict__.get("forward") is forward:
                del module.forward

        cleanup.callback(restore)

    def _forward(self, name: str, profiles: dict) -> Callable:
        import torch

        def run(x):
            if x.ndim != 4 or x.shape[0] < 1 or x.dtype != torch.float32 or x.requires_grad:
                raise ValueError("Only detached, nonempty NCHW FP32 batches are supported.")
            key = tuple(x.shape[1:])
            if key not in profiles:
                raise ValueError(f"Unsupported spatial profile {key} for {name}.")
            profile, spec, execute = profiles[key]
            if spec["padding_mode"] != "none":
                x = torch.nn.functional.pad(x, spec["external_pad"], mode=spec["padding_mode"])
            array = x.detach().cpu().contiguous().numpy()
            if list(array.shape[1:]) != spec["input"][1:] or not np.isfinite(array).all():
                raise ValueError("Invalid projection input.")
            out = np.empty((len(array), *spec["output"][1:]), dtype=np.float32)
            for i in range(len(array)):
                value = execute(array[i:i + 1])
                if (not isinstance(value, np.ndarray) or list(value.shape) != spec["output"]
                        or value.dtype != np.float32 or not np.isfinite(value).all()):
                    raise ValueError("Invalid result from image projection runtime.")
                out[i] = value[0]
                self.profile_calls[profile] += 1
            self.counts[name] += 1
            return torch.from_numpy(out).to(x.device)
        return run

    def close(self):
        """Restore all modules and release all runtimes, including on partial failure."""
        self._cleanup.close()

    def finish(self):
        self.close()
        if not all(self.counts.values()):
            raise ValueError("Not all selected learned layers executed.")
        return dict(graph_calls=dict(self.counts), runtime_calls=dict(self.profile_calls))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
