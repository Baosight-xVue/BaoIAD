"""Portable AnoVL encoder boundaries with the accepted CPU adaptation lifecycle."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import importlib
import inspect
import json
import logging
from pathlib import Path
import random
import sys
from threading import RLock
from time import perf_counter
from typing import Callable

from mmengine.dataset import pseudo_collate
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from baoiad.datasets.transforms.formatting import PackADInputs
from baoiad.models.detectors.anovl_author import AnoVLAuthorDetector, AnoVLReleaseInput


AUTHOR_COMMIT = "3a70bfdaea6baf1eeb140c5de8155b535bd94833"
SOURCE_SHA256 = "1f2e8c8bb637e68cf959be5fc7feabc9d818addf5401599b18e16a791dbec041"
WEIGHT_SHA256 = AnoVLAuthorDetector.WEIGHT_SHA256
DETECTOR_SHA256 = "71eb22960ac1a49a4f5efb162e3084262c235069a7dc35a52a71ea25aa7c9ec3"
TOKENS_SHA256 = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
BRANCH_SETTINGS = {"mvtec": (111, False), "visa": (42, True)}
PROFILES = {"mvtec": {"score": 22, "patches": 1}, "visa": {"tiles": 2}}
LAYERS = [3, 6, 9, 12]
_SOURCE_MODULES = {"clip", "dataset", "model", "open_clip", "prompt_ensemble", "utils", "vl_test", "vis_test"}
_LOCK = RLock()


def digest_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_file(root: Path, relative: str, expected: str) -> Path:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or digest_file(path) != expected:
        raise ValueError(f"AnoVL asset escaped its root or changed: {relative}")
    return path


def verify_author_source(root: Path, manifest: Path) -> None:
    if digest_file(manifest) != SOURCE_SHA256:
        raise ValueError("AnoVL author source receipt changed.")
    source = json.loads(manifest.read_bytes())
    if source["commit"] != AUTHOR_COMMIT:
        raise ValueError("AnoVL author revision changed.")
    root = root.resolve(strict=True)
    for name, expected in source["code_files"].items():
        checked_file(root, name, expected["sha256"])
    for name in ("clip", "open_clip"):
        checked_file(root, f"{name}/bpe_simple_vocab_16e6.txt.gz", TOKENS_SHA256)


@contextmanager
def _author_modules(root: Path):
    """Bind legacy absolute imports to the verified source for one execution."""
    def belongs(name):
        return name.split(".", 1)[0] in _SOURCE_MODULES

    old_path = sys.path.copy()
    old_modules = {name: obj for name, obj in sys.modules.copy().items() if belongs(name)}
    for name in old_modules:
        del sys.modules[name]
    old_basic_config = logging.basicConfig
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path[:] = old_path
        for name in tuple(sys.modules):
            if belongs(name):
                del sys.modules[name]
        sys.modules.update(old_modules)
        logging.basicConfig = old_basic_config
        sys.dont_write_bytecode = old_bytecode


def tensor_digest(value: Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = sha256()
    digest.update(str(array.dtype).encode())
    digest.update(repr(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def rng_digest() -> dict:
    numpy_state = np.random.get_state()
    numpy_state_bytes = numpy_state[1].tobytes() + repr(numpy_state[2:]).encode()
    return {
        "torch": tensor_digest(torch.random.get_rng_state()),
        "numpy": sha256(numpy_state_bytes).hexdigest(),
        "python": sha256(repr(random.getstate()).encode()).hexdigest(),
    }


@contextmanager
def _host_policy(source_root: Path, deterministic: bool):
    # This method scopes the same process-wide CPU RNG and deterministic policy
    # as the author loop. Concurrent cohorts must run in independent processes.
    with _LOCK, _author_modules(source_root), torch.random.fork_rng(devices=[]):
        numpy_state = np.random.get_state()
        python_state = random.getstate()
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(deterministic)
            yield
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)
            np.random.set_state(numpy_state)
            random.setstate(python_state)


class _OrderedInputs(Dataset):
    def __init__(self, dataset: str, rows: list[dict]) -> None:
        self.rows = rows
        self.transform = AnoVLReleaseInput(dataset)
        self.pack = PackADInputs()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = dict(self.rows[index])
        row.setdefault("gt_mask_path", None)
        row.setdefault("gt_label", 0)
        return self.pack(self.transform(row))


class AnoVLFrozenImageGraph(nn.Module):
    """Export only computations detached by the accepted author detector."""

    def __init__(self, visual: nn.Module, profile: str) -> None:
        super().__init__()
        if visual.attn is None:
            raise ValueError("Capture AnoVL after native first-encode attention replacement.")
        if profile not in {"score", "patches", "tiles"}:
            raise ValueError(f"Unknown AnoVL image graph profile: {profile}")
        self.visual = visual
        self.profile = profile

    def forward(self, images: Tensor):
        pooled, patches = self.visual(images, LAYERS)
        if self.profile == "score":
            return pooled
        # Author LinearLayer.forward for ViT drops the class token, then uses
        # visual ln_post and visual projection. The adapter uses route 6.
        projected = self.visual.ln_post(patches[6][:, 1:, :]) @ self.visual.proj
        if self.profile == "patches":
            return projected
        return pooled, projected


@dataclass
class _ProjectedPatches:
    value: Tensor


def _check_output(name: str, value: Tensor, shape: tuple[int, ...]) -> None:
    if (value.device.type != "cpu" or value.requires_grad or value.dtype != torch.float32
            or tuple(value.shape) != shape or not torch.isfinite(value).all()):
        raise ValueError(f"Invalid AnoVL backend tensor {name}; expected detached CPU FP32 {shape}.")


class _ImageCalls:
    """Route source encode calls without changing the surrounding host forward."""

    def __init__(self, host, dataset: str, graph_calls: dict[str, Callable] | None, observe, capture, timing):
        self.native_encode = host.clip.encode_image
        self.native_projection = host.projection.forward
        self.visual = host.clip.visual
        self.expected = PROFILES[dataset]
        self.graph_calls = graph_calls
        if graph_calls is not None and set(graph_calls) != set(self.expected):
            raise ValueError("AnoVL graph runtimes do not cover the dataset view profiles.")
        self.observe = observe
        self.capture = capture
        self.timing = timing

    def encode(self, images: Tensor, layers):
        if list(layers) != LAYERS or images.requires_grad or images.device.type != "cpu":
            raise ValueError("AnoVL expects the original detached image encoding calls on CPU.")
        shape = tuple(images.shape)
        names = [name for name, count in self.expected.items() if shape == (count, 3, 240, 240)]
        if len(names) != 1:
            raise ValueError(f"Unexpected AnoVL author encoder input: {shape}.")
        profile, = names
        first = self.visual.attn is None
        start = perf_counter()
        trace = {"profile": profile, "first_native_surgery": first}
        if self.observe is not None:
            trace["rng_before"] = rng_digest()

        # First-encode module construction consumes the source RNG in exactly
        # this position, after augmentation and adapter parameter reset.
        native = self.native_encode(images, layers) if first or self.graph_calls is None else None
        if self.capture is not None and profile not in self.capture:
            self.capture[profile] = images.detach().clone()
        if self.graph_calls is None:
            result = native
        else:
            pooled, projected = self.graph_calls[profile](images)
            batch = shape[0]
            if profile in {"score", "tiles"}:
                _check_output("pooled", pooled, (batch, 226, 640))
            if profile in {"patches", "tiles"}:
                _check_output("patches", projected, (batch, 225, 640))
            result = pooled, _ProjectedPatches(projected) if projected is not None else None
        if self.observe is not None:
            trace["rng_after"] = rng_digest()
            self.observe.append(trace)
        if self.timing is not None:
            self.timing(profile, (perf_counter() - start) * 1000, first)
        return result

    def project(self, patches):
        if isinstance(patches, _ProjectedPatches):
            return {6: patches.value}
        return self.native_projection(patches)


def eager_graph_calls(visual: nn.Module, dataset: str) -> dict[str, Callable]:
    """Reference graph boundaries driven by the same post-surgery visual state."""
    graphs = {}
    for profile in PROFILES[dataset]:
        # Visual surgery runs lazily on the real first source encode. Construct
        # this lightweight wrapper on first use so its guard sees that state.
        def call(images, profile=profile):
            output = AnoVLFrozenImageGraph(visual, profile)(images)
            return split_flat_outputs(profile, output if isinstance(output, tuple) else (output,))
        graphs[profile] = call
    return graphs


def split_flat_outputs(profile: str, outputs) -> tuple:
    expected = 2 if profile == "tiles" else 1
    if len(outputs) != expected:
        raise ValueError(f"AnoVL {profile} backend returned {len(outputs)} tensors; expected {expected}.")
    if profile == "score":
        return outputs[0], None
    if profile == "patches":
        return None, outputs[0]
    return tuple(outputs)


@contextmanager
def author_host(dataset: str, source_root: Path, weights: Path, categories: list[str]):
    if dataset not in BRANCH_SETTINGS or not categories or len(set(categories)) != len(categories):
        raise ValueError("AnoVL requires a branch and the ordered unique classes of its release.")
    if digest_file(Path(inspect.getfile(AnoVLAuthorDetector))) != DETECTOR_SHA256:
        raise ValueError("The installed Bao AnoVL detector is outside the accepted source identity.")
    if torch.is_inference_mode_enabled():
        raise ValueError("AnoVL gradients require a host outside inference_mode.")
    seed, deterministic = BRANCH_SETTINGS[dataset]
    expected_source = source_root / ("vl_test.py" if dataset == "mvtec" else "vis_test.py")
    with _host_policy(source_root, deterministic):
        source = importlib.import_module(expected_source.stem)
        if Path(source.__file__).resolve() != expected_source.resolve():
            raise ImportError(f"AnoVL imported the wrong author entry: {source.__file__}")
        host = AnoVLAuthorDetector(dataset=dataset, weights=str(weights), seed=seed, deterministic=deterministic)
        host.prepare_release(categories)
        host.eval()
        yield host


@contextmanager
def image_calls(host, dataset, *, graph_calls=None, observe=None, capture=None, timing=None):
    calls = _ImageCalls(host, dataset, graph_calls, observe, capture, timing)
    host.clip.encode_image = calls.encode
    host.projection.forward = calls.project
    try:
        yield
    finally:
        del host.clip.encode_image
        del host.projection.forward


def _optimizer_state(host, category: str) -> dict:
    adapter = host.adapters[category]
    optimizer = host.optimizers[category]
    summary = {}
    for name, value in adapter.named_parameters():
        summary[name] = dict(
            parameter=tensor_digest(value),
            gradient=tensor_digest(value.grad) if value.grad is not None else None,
            state={key: tensor_digest(item) if isinstance(item, Tensor) else item
                   for key, item in optimizer.state.get(value, {}).items()},
            step=int(optimizer.state.get(value, {}).get("step", 0)),
        )
    return summary


@contextmanager
def _optimizer_trace(host, traces):
    with ExitStack() as hooks:
        for category, optimizer in host.optimizers.items():
            def post_step(_optimizer, _args, _kwargs, category=category):
                traces.append({"category": category, "parameters": _optimizer_state(host, category), "rng": rng_digest()})
            handle = optimizer.register_step_post_hook(post_step)
            hooks.callback(handle.remove)
        yield


def predict_ordered(host, dataset: str, rows: list[dict], *, audit=False):
    """Yield one prediction per ordered input without restarting AdamW mid-cohort."""
    loader = DataLoader(_OrderedInputs(dataset, rows), batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=pseudo_collate)
    transitions = []
    loader_rng = rng_digest() if audit else None
    with _optimizer_trace(host, transitions) if audit else ExitStack():
        # Iterating this original-shape loader consumes its one base-seed draw.
        iterator = iter(loader)
        for index, row in enumerate(rows):
            started = perf_counter()
            data = next(iterator)
            category = row["cls_name"]
            if category not in host.optimizers:
                raise ValueError(f"AnoVL image class was not bound to the host: {category}")
            if audit:
                transitions.clear()
                before = rng_digest()
                prior_steps = {name: item["step"] for name, item in _optimizer_state(host, category).items()}
            with torch.no_grad():
                sample, = host.test_step(data)
            record = dict(
                input_id=row["img_path"], img_path=row["img_path"], cls_name=category,
                gt_label=int(sample.gt_label), gt_mask=sample.gt_mask.cpu().numpy(),
                input=data["inputs"][0].cpu().numpy(),
                pred_anomaly_map=sample.pred_anomaly_map.cpu().numpy(), pred_score=float(sample.pred_score),
                elapsed_ms=(perf_counter() - started) * 1000,
            )
            if audit:
                if len(transitions) != 5:
                    raise ValueError("AnoVL author host did not execute exactly five adaptation steps.")
                record["audit"] = dict(
                    iterator_rng_before=loader_rng if index == 0 else None,
                    rng_before=before, rng_after=rng_digest(),
                    optimizer_prior_steps=prior_steps, transitions=list(transitions),
                )
            yield record
