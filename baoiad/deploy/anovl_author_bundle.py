"""AnoVL relocatable graph-and-CPU-host deployment package."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

from .anovl_author_runtime import (
    AUTHOR_COMMIT, BRANCH_SETTINGS, PROFILES, WEIGHT_SHA256, AnoVLFrozenImageGraph, author_host,
    checked_file, digest_file, image_calls, predict_ordered, split_flat_outputs, verify_author_source,
)


VARIANT = "anovl-author-openclip-e32-cpu-tta"
MODEL_TYPE = "AnoVLAuthorDeployDetector"
SCOPE_SHA256 = "6c9e63e7601a9f0457756de76d73e1912393dbb71fc7c5c3f883978c0e64c04f"
FORMATS = {"torch", "torchscript", "onnx", "openvino", "tensorrt", "coreml", "coreai", "paddle"}
ASSET_KEYS = {"anovl-author-source", "anovl-author-source-manifest", "anovl-author-scope"}


def _read(path: Path):
    return json.loads(path.read_bytes())


def _write(path: Path, value) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _scope(path: Path, expected: str) -> dict:
    if digest_file(path) != expected:
        raise ValueError("Unexpected AnoVL deployment scope.")
    return _read(path)


def _return_predictions(row: dict) -> dict:
    return {key: row[key] for key in ("input_id", "img_path", "cls_name", "gt_label",
                                      "gt_mask", "pred_score", "pred_anomaly_map")}


def _source_rows(source, class_order: list[str], batch_size: int = 1) -> list[dict]:
    if batch_size != 1 or not isinstance(source, (list, tuple)) or not source:
        raise ValueError("AnoVL requires an ordered manifest of class-bound samples and batch size one.")
    rows = []
    for record in source:
        if not isinstance(record, dict) or record.get("cls_name") not in class_order or not record.get("img_path"):
            raise ValueError("Each AnoVL input record must have img_path and a release cls_name.")
        rows.append(dict(record))
    return rows


def _assert_train_support(rows, scope: dict, dataset: str, dataset_view=None) -> None:
    eligible = scope["branches"][dataset]["train_normal_support"]["examples"]
    directory = dataset_view or scope["branches"][dataset]["input_order"].get("dataset_view")
    if not directory:
        raise ValueError("Pass dataset_view for graph capture with a portable support manifest.")
    view = Path(directory)
    support = {(view / item["id"]).resolve(strict=True): item for item in eligible}
    seen = set()
    for row in rows:
        path = Path(row["img_path"]).resolve(strict=True)
        bound = support.get(path)
        if (bound is None or bound["category"] != row["cls_name"] or row.get("gt_label", 0)
                or row.get("gt_mask_path") or path in seen or digest_file(path) != bound["bytes_sha256"]):
            raise ValueError(f"AnoVL graph capture requires unique bound Train normals: {path}")
        seen.add(path)


def _copy_source(source: Path, manifest: Path, target: Path) -> None:
    verify_author_source(source, manifest)
    names = [*_read(manifest)["code_files"], "clip/bpe_simple_vocab_16e6.txt.gz",
             "open_clip/bpe_simple_vocab_16e6.txt.gz"]
    for relative in names:
        file = target / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, file)
    verify_author_source(target, manifest)


def _snapshot_weight(source: Path, target: Path) -> None:
    if digest_file(source) != WEIGHT_SHA256:
        raise ValueError("AnoVL export requires the published OpenCLIP e32 bytes.")
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
    if digest_file(target) != WEIGHT_SHA256:
        raise ValueError("Packaged AnoVL OpenCLIP e32 differs from the source.")


def export_anovl(
    output, *, dataset: str, format: str, device: str, checkpoint, assets: dict, sample=None,
    scope_sha256: str = SCOPE_SHA256, dataset_view=None,
) -> Path:
    """Package both the author host inputs and each frozen graph independently."""
    import torch

    from .graph import export_graph
    from .precision import deployment_precision

    if dataset not in BRANCH_SETTINGS or format not in FORMATS or set(assets) != ASSET_KEYS:
        raise ValueError("Invalid AnoVL branch, format, or pinned author assets.")
    if (format == "tensorrt" and not device.startswith("cuda:")) or (format != "tensorrt" and device != "cpu"):
        raise ValueError("Capture AnoVL on CPU except TensorRT, which needs a CUDA device.")
    destination = Path(output).expanduser().absolute()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_root = Path(assets["anovl-author-source"]).resolve(strict=True)
    source_manifest = Path(assets["anovl-author-source-manifest"]).resolve(strict=True)
    scope_path = Path(assets["anovl-author-scope"]).resolve(strict=True)
    scope = _scope(scope_path, scope_sha256)
    branch = scope["branches"][dataset]
    category_order = branch["input_order"]["class_order"]
    if format != "torch":
        sample = _source_rows(sample, category_order)
        _assert_train_support(sample, scope, dataset, dataset_view)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    started = perf_counter()
    try:
        _copy_source(source_root, source_manifest, staging / "author-source")
        shutil.copyfile(source_manifest, staging / "author-source.json")
        shutil.copyfile(scope_path, staging / "scope.json")
        _snapshot_weight(Path(checkpoint).resolve(strict=True), staging / "checkpoint.pth")
        graphs, evidence = {}, {}
        if format != "torch":
            with author_host(dataset, staging / "author-source", staging / "checkpoint.pth", category_order) as host:
                inputs = {}
                # Collect the actual Train views and let the author materialize
                # all 12 custom Attention modules before graph capture.
                with image_calls(host, dataset, capture=inputs):
                    prediction = list(predict_ordered(host, dataset, sample))
                if set(inputs) != PROFILES[dataset].keys() or len(prediction) != len(sample):
                    raise ValueError("AnoVL capture missed an author view profile.")
                for profile, example in inputs.items():
                    module = AnoVLFrozenImageGraph(host.clip.visual, profile)
                    if format == "tensorrt":
                        module = deepcopy(module).to(device)
                    with torch.no_grad(), deployment_precision(device, torch):
                        graphs[profile] = export_graph(
                            module, example.to(device), staging / "graph" / profile, format,
                            precision="fp32", dynamic_batch=False,
                        )
                    evidence[profile] = list(example.shape)
        files = {p.relative_to(staging).as_posix(): digest_file(p) for p in staging.rglob("*") if p.is_file()}
        native_identity = dict(
            variant=VARIANT, dataset=dataset, checkpoint=WEIGHT_SHA256, revision=AUTHOR_COMMIT,
            scope=scope_sha256, class_order=category_order, host_device="cpu",
            runtime_sha256=digest_file(Path(__file__).with_name("anovl_author_runtime.py")),
        )
        contract = hashlib.sha256(json.dumps(native_identity, sort_keys=True).encode()).hexdigest()
        _write(staging / "bundle.json", dict(
            schema_version=1, source_variant=VARIANT, method="anovl", dataset=dataset,
            format=format, precision="fp32", host_device="cpu", device=device,
            detector_type=MODEL_TYPE, source_checkpoint_sha256=WEIGHT_SHA256,
            inference_contract_sha256=contract, native_contract=native_identity,
            execution_scope="native_model" if format == "torch" else "image_graph_with_native_cpu_tta",
            graph_components=list(PROFILES[dataset]), graph_profiles=graphs, input_shapes=evidence,
            source_commit=AUTHOR_COMMIT, class_order=category_order, seed=branch["seed"],
            deterministic=branch["deterministic"], files=files,
            dependency_versions=branch["dependency_versions"],
            runtime_dependencies=["torchvision", "kornia", "scikit-learn", "scikit-image", "scipy",
                                  "opencv-python", "ftfy", "regex", "timm", "tabulate", "Pillow", "mmengine"],
            export_seconds=perf_counter() - started,
        ))
        os.rename(staging, destination)
        return destination
    except Exception as exc:
        _write(staging / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        raise RuntimeError(f"AnoVL export failed; preserved evidence at {staging}: {exc}") from exc


class AnoVLAuthorBundle:
    """Expose the same prediction and benchmarking interfaces as BaoIAD bundles."""

    def __init__(self, root, *, device: str = "cpu", trusted: bool = False,
                 scope_sha256: str = SCOPE_SHA256) -> None:
        import numpy as np
        import torch
        from .backends import load_graph

        started = perf_counter()
        self.root = Path(root).resolve(strict=True)
        manifest = self.root / "bundle.json"
        self.metadata = metadata = _read(manifest)
        if metadata.get("source_variant") != VARIANT or metadata["schema_version"] != 1:
            raise ValueError("Unsupported AnoVL bundle.")
        if trusted:
            raise ValueError("AnoVL author export does not require a trusted checkpoint override.")
        for relative, checksum in metadata["files"].items():
            checked_file(self.root, relative, checksum)
        scope = _scope(self.root / "scope.json", scope_sha256)
        self.dataset = metadata["dataset"]
        self.class_order = scope["branches"][self.dataset]["input_order"]["class_order"]
        if metadata["class_order"] != self.class_order or metadata["source_checkpoint_sha256"] != WEIGHT_SHA256:
            raise ValueError("AnoVL bundle class order or checkpoint changed.")
        if metadata["native_contract"]["runtime_sha256"] != digest_file(Path(__file__).with_name("anovl_author_runtime.py")):
            raise ValueError("Installed AnoVL host runtime differs from the bundle.")
        if metadata["format"] == "torch" and device != "cpu":
            raise ValueError("The accepted AnoVL author host runs on CPU.")
        verify_author_source(self.root / "author-source", self.root / "author-source.json")
        self.runtime_info = {}
        self.graph_calls = None
        if metadata["format"] != "torch":
            if set(metadata["graph_profiles"]) != set(PROFILES[self.dataset]):
                raise ValueError("AnoVL graph package does not cover the author view profiles.")
            self.graph_calls = {}
            for name, graph in metadata["graph_profiles"].items():
                execute = load_graph(graph, self.root / "graph" / name, device)
                self.runtime_info[name] = execute.runtime_info

                def call(images, execute=execute, name=name):
                    outputs = [torch.from_numpy(np.ascontiguousarray(array)) for array in execute(images.detach().numpy())]
                    return split_flat_outputs(name, outputs)
                self.graph_calls[name] = call
        self.identity = dict(
            manifest_sha256=digest_file(manifest), checkpoint_sha256=WEIGHT_SHA256,
            detector_type=MODEL_TYPE, inference_contract_sha256=metadata["inference_contract_sha256"],
            method="anovl", format=metadata["format"], precision="fp32", device=device,
            native_device="cpu", execution_scope=metadata["execution_scope"],
            arithmetic_policy=dict(host="author CPU", fp32_graph=True),
        )
        self.load_time_ms = (perf_counter() - started) * 1000
        self.network_times_ms = []
        self.network_component_times_ms = {name: [] for name in PROFILES[self.dataset]}
        self._measure = ()

    def _record(self, profile, elapsed, first) -> None:
        if profile in self._measure:
            self.network_times_ms.append(elapsed)
            self.network_component_times_ms[profile].append(elapsed)

    @contextmanager
    def measure_network(self, components=None):
        requested = tuple(components or PROFILES[self.dataset])
        if not requested or set(requested) - set(PROFILES[self.dataset]):
            raise ValueError("Unknown AnoVL benchmark graph profile.")
        previous = self._measure
        self._measure = requested
        try:
            yield list(requested)
        finally:
            self._measure = previous

    def iterate(self, source, batch_size=1, *, audit=False, observations=None):
        rows = _source_rows(source, self.class_order, batch_size=batch_size)
        with author_host(self.dataset, self.root / "author-source", self.root / "checkpoint.pth",
                         self.class_order) as host:
            with image_calls(host, self.dataset, graph_calls=self.graph_calls, observe=observations, timing=self._record):
                yield from predict_ordered(host, self.dataset, rows, audit=audit)

    def predict(self, source, batch_size=1):
        return [_return_predictions(row) for row in self.iterate(source, batch_size=batch_size)]
