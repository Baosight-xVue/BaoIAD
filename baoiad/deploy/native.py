"""Native BaoIAD inference bridge.

This module intentionally reuses the model and test pipeline declared by a
BaoIAD config.  It does not train, fit, synthesize a preprocessing recipe, or
fall back to randomly initialized weights.
"""

from __future__ import annotations

import copy
import inspect
import os
from collections.abc import Mapping, MutableMapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from baoiad.deploy.precision import deployment_math_policy, deployment_precision


_IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


class NativeModel:
    """A loaded BaoIAD model coupled to its author-configured test pipeline."""

    def __init__(
        self,
        *,
        model: Any,
        cfg: Any,
        pipeline: Any,
        pipeline_cfg: Sequence[Mapping[str, Any]],
        device: str,
        compose_type: type,
        pseudo_collate: Any,
        torch_module: Any,
        predict_requires_grad: bool = False,
        requires_cls_name: bool = False,
        bound_cls_name: str | None = None,
        default_scope_type: Any = None,
        scope_name: str = "baoiad",
        actual_device: str | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.pipeline = pipeline
        self.device = str(device)
        self.actual_device = str(actual_device) if actual_device is not None else None
        self._cudnn_allow_tf32 = cfg.get("native_cuda_cudnn_tf32", False)
        if not isinstance(self._cudnn_allow_tf32, bool):
            raise ValueError("native_cuda_cudnn_tf32 must be a boolean.")
        self.math_policy = deployment_math_policy(self.device, cudnn_allow_tf32=self._cudnn_allow_tf32)
        self._pipeline_cfg = copy.deepcopy(list(pipeline_cfg))
        self._compose_type = compose_type
        self._pseudo_collate = pseudo_collate
        self._torch = torch_module
        self._predict_requires_grad = bool(predict_requires_grad)
        self._requires_cls_name = bool(requires_cls_name)
        self._bound_cls_name = bound_cls_name
        self._default_scope_type = default_scope_type
        self._scope_name = str(scope_name)
        self._array_pipeline = None

    @property
    def pipeline_cfg(self) -> list[Mapping[str, Any]]:
        """Return the resolved preprocessing contract without exposing mutable state."""
        return copy.deepcopy(self._pipeline_cfg)

    def predict_tensors(
        self,
        inputs: Any,
        data_samples: Any = None,
    ) -> Any:
        """Run already-preprocessed tensors through the original predict path."""
        with self._scope_context():
            with self._prediction_context():
                return self.model(inputs, data_samples=data_samples, mode="predict")

    def predict(self, source: Any, batch_size: int = 1) -> list[dict[str, Any]]:
        """Predict files, directories, arrays, or a sequence of those sources.

        The configured pipeline expects a label in several legacy packers.  For
        an unlabeled source we provide label ``0`` only as an internal packing
        placeholder (and a zero mask when the configured ``LoadMask`` requests
        one).  Placeholder ground truth is never returned to the caller.
        """
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        preserve_scalar_dtype = hasattr(self, "_validation_observer")
        observer = getattr(self, "_validation_observer", None)
        records = _expand_sources(source)
        if not records:
            raise ValueError("No supported input images were found")

        outputs: list[dict[str, Any]] = []
        deferred: list[tuple[Any, dict[str, Any]]] = []
        pending_ids: set[int] = set()
        needs_postprocess = bool(
            getattr(self.model, "requires_full_test_postprocess", False)
            and callable(getattr(self.model, "score_all", None))
        )
        if needs_postprocess:
            group_classes = {
                str(record.get("cls_name") or self._bound_cls_name or "")
                for record in records
            }
            if len(group_classes) != 1 or not next(iter(group_classes)):
                raise ValueError(
                    "Full-test post-processing requires one explicitly bound class "
                    "per prediction call; mixed or unknown class groups are invalid."
                )
        if getattr(self, "_reload_required", False):
            raise RuntimeError("A previous grouped prediction failed. Reload the model before retrying.")
        # A failed group may leave detector-specific buffers populated. Block
        # reuse until the entire group has been scored and converted.
        self._reload_required = needs_postprocess
        for start in range(0, len(records), batch_size):
            chunk = [
                self._prepare(record, index)
                for index, record in enumerate(
                    records[start : start + batch_size], start=start
                )
            ]
            batch = self._pseudo_collate([item[0] for item in chunk])
            try:
                with self._scope_context():
                    with self._prediction_context():
                        predictions = self.model.test_step(batch)
            except Exception as exc:
                raise RuntimeError(
                    "Native prediction failed after applying the configured test "
                    f"pipeline: {type(exc).__name__}: {exc}"
                ) from exc

            if not isinstance(predictions, (list, tuple)):
                predictions = [predictions]
            if len(predictions) != len(chunk):
                raise RuntimeError(
                    "Model prediction count does not match the input batch: "
                    f"got {len(predictions)} outputs for {len(chunk)} inputs"
                )
            paired = _pair_predictions(predictions, [identity for _, identity in chunk])
            if observer is not None and not getattr(self.model, "deferred_graph_calls", False):
                observer([identity["input_id"] for _, identity in paired])
            if needs_postprocess:
                for prediction, _ in paired:
                    if id(prediction) in pending_ids:
                        raise ValueError("Grouped prediction reused a sample object.")
                    pending_ids.add(id(prediction))
                    _own_pending_fields(prediction)
                deferred.extend(paired)
            else:
                outputs.extend(
                    _prediction_dict(prediction, identity, preserve_scalar_dtype=preserve_scalar_dtype)
                    for prediction, identity in paired
                )
        if needs_postprocess:
            try:
                with self._scope_context():
                    with self._prediction_context():
                        if observer is not None and getattr(self.model, "deferred_graph_calls", False):
                            def completed(index):
                                observer([deferred[index][1]["input_id"]])
                            finalized = self.model.score_all(completed=completed)
                        else:
                            finalized = self.model.score_all()
            except Exception as exc:
                raise RuntimeError(
                    "Native prediction failed during configured full-test "
                    f"post-processing: {type(exc).__name__}: {exc}"
                ) from exc
            if finalized is not None:
                if len(finalized) != len(deferred):
                    raise RuntimeError(
                        "Full-test post-processing returned a different sample count: "
                        f"got {len(finalized)} for {len(deferred)} inputs"
                    )
                deferred = _pair_predictions(finalized, [identity for _, identity in deferred])
            outputs.extend(
                _prediction_dict(prediction, identity, preserve_scalar_dtype=preserve_scalar_dtype)
                for prediction, identity in deferred
            )
        self._reload_required = False
        return outputs

    @contextmanager
    def _prediction_context(self) -> Any:
        with ExitStack() as stack:
            stack.enter_context(deployment_precision(
                self.device, self._torch, cudnn_allow_tf32=self._cudnn_allow_tf32
            ))
            if self._predict_requires_grad:
                stack.enter_context(self._torch.enable_grad())
            else:
                stack.enter_context(self._torch.no_grad())
            yield

    def _scope_context(self) -> Any:
        if self._default_scope_type is None:
            return nullcontext()
        return self._default_scope_type.overwrite_default_scope(self._scope_name)

    def _prepare(
        self,
        record: Mapping[str, Any],
        index: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        explicit_gt_fields = set()
        if "gt_label" in record:
            explicit_gt_fields.add("gt_label")
        if "gt_mask" in record or "gt_mask_path" in record:
            explicit_gt_fields.add("gt_mask")
        path = record.get("img_path")
        array = record.get("img")
        if path is not None:
            identity = {
                "input_id": os.fspath(path),
                "img_path": os.fspath(path),
                "_explicit_gt_fields": explicit_gt_fields,
            }
            if record.get("xyz_path") is not None:
                identity["xyz_path"] = os.fspath(record["xyz_path"])
            pipeline = self.pipeline
        else:
            identity = {
                "input_id": f"array:{index}",
                "_explicit_gt_fields": explicit_gt_fields,
            }
            pipeline = self._get_array_pipeline()

        if 'input_id' in record:
            key = record['input_id']
            if not isinstance(key, str) or not key.strip():
                raise ValueError('input_id must be a nonempty string.')
            identity['input_id'] = key
        data = dict(record)
        cls_name = data.get("cls_name") or self._bound_cls_name
        if self._requires_cls_name and not cls_name:
            raise ValueError(
                "This method requires an explicit class identity for native "
                "prediction. Pass a source mapping with `cls_name`, or bind one "
                "class in test_dataloader.dataset via cfg_options."
            )
        if cls_name:
            data["cls_name"] = str(cls_name)
            identity["cls_name"] = str(cls_name)
        if data.get("xyz_path") is not None:
            data.setdefault("defect_type", "")
            if path is not None:
                data.setdefault("sample_stem", Path(os.fspath(path)).stem)
        # PackADInputs and a few release-compatible transforms require this key.
        # It is a pipeline compatibility value, not caller-supplied ground truth.
        data.setdefault("gt_label", 0)
        if array is not None:
            data["img"] = np.asarray(array)
            if data["img"].ndim not in (2, 3):
                raise ValueError(
                    "NumPy image inputs must have shape HxW or HxWxC; "
                    f"got {data['img'].shape}"
                )
            data.setdefault("img_shape", data["img"].shape[:2])
            data.setdefault("ori_shape", data["img"].shape[:2])

        try:
            with self._scope_context():
                packed = pipeline(data)
        except Exception as exc:
            source_name = identity["input_id"]
            raise RuntimeError(
                "Configured test pipeline could not process "
                f"{source_name!r}: {type(exc).__name__}: {exc}. "
                "Use a config whose test pipeline is self-contained for native "
                "inference; dataset-only transforms are not replaced silently."
            ) from exc
        if not isinstance(packed, Mapping) or "inputs" not in packed:
            raise RuntimeError(
                "Configured test pipeline must return a mapping containing `inputs`"
            )
        # Keep visit IDs through models which return the packed data samples,
        # including repeated files and arrays that have no path to match.
        sample = packed.get("data_samples")
        if callable(getattr(sample, "set_metainfo", None)) and not hasattr(sample, "input_id"):
            sample.set_metainfo({"input_id": identity["input_id"]})
        return dict(packed), identity

    def _get_array_pipeline(self) -> Any:
        if self._array_pipeline is not None:
            return self._array_pipeline
        pipeline_cfg = copy.deepcopy(self._pipeline_cfg)
        if pipeline_cfg and _transform_name(pipeline_cfg[0]) == "LoadImage":
            pipeline_cfg.pop(0)
        elif any(_transform_name(item) == "LoadImage" for item in pipeline_cfg):
            raise RuntimeError(
                "NumPy inference requires `LoadImage` to be the first test transform; "
                "the configured order cannot be adapted without changing preprocessing"
            )
        try:
            with self._scope_context():
                self._array_pipeline = self._compose_type(pipeline_cfg)
        except Exception as exc:
            raise RuntimeError(
                "Could not construct the NumPy variant of the configured test "
                f"pipeline: {type(exc).__name__}: {exc}"
            ) from exc
        return self._array_pipeline


def build_native(
    config_path: str | os.PathLike[str],
    checkpoint_path: str | os.PathLike[str],
    device: str = "cpu",
    trusted: bool = False,
    cfg_options: Mapping[str, Any] | None = None,
) -> NativeModel:
    """Build a native inference model from an exact config and checkpoint."""
    config_file = _required_file(config_path, "Config")
    checkpoint_file = _required_file(checkpoint_path, "Checkpoint")
    if cfg_options is not None and not isinstance(cfg_options, Mapping):
        raise TypeError("cfg_options must be a mapping accepted by Config.merge_from_dict")

    try:
        import torch
        from mmengine.config import Config
        from mmengine.dataset import Compose, pseudo_collate
        from mmengine.registry import DefaultScope
        from mmengine.utils import import_modules_from_strings
    except ImportError as exc:
        raise RuntimeError(
            "Native BaoIAD inference requires the project runtime dependencies "
            f"(torch, mmengine, and mmcv): missing {exc.name!r}"
        ) from exc

    from baoiad import register_all_modules
    from baoiad.checkpoint import checkpoint_loading_policy
    from baoiad.checkpoint import load_checkpoint as load_checkpoint_payload
    from baoiad.config import apply_data_root_overrides
    from baoiad.registry import MODELS

    try:
        # MMEngine imports ``custom_imports`` inside ``fromfile`` by default.
        # Defer that side effect until after CLI overrides have been merged so
        # callers can replace train-only registrations for deployment.
        cfg = Config.fromfile(str(config_file), import_custom_modules=False)
        apply_data_root_overrides(cfg)
        if cfg_options:
            cfg.merge_from_dict(dict(cfg_options))
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve native config {config_file}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    register_all_modules()
    custom_imports = cfg.get("custom_imports")
    if custom_imports:
        try:
            import_modules_from_strings(**dict(custom_imports))
        except Exception as exc:
            raise RuntimeError(
                "Configured optional registrations could not be imported: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    pipeline_cfg = _find_test_pipeline(cfg)
    if "model" not in cfg:
        raise KeyError(f"Config has no `model` section: {config_file}")
    build_cfg = copy.deepcopy(cfg.model)
    _disable_network_pretraining(build_cfg)
    actual_device = _bind_native_device(build_cfg, str(device))
    scope_name = str(cfg.get("default_scope") or "baoiad")
    _disable_implicit_pretraining(build_cfg, MODELS, DefaultScope, scope_name)
    try:
        with DefaultScope.overwrite_default_scope(scope_name):
            pipeline = Compose(copy.deepcopy(pipeline_cfg))
            model = MODELS.build(build_cfg)
    except Exception as exc:
        raise RuntimeError(
            "Could not build the configured test pipeline and model under "
            f"MMEngine scope {scope_name!r}: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        with checkpoint_loading_policy(bool(trusted)):
            checkpoint = load_checkpoint_payload(checkpoint_file, map_location="cpu")
        state_dict = _checkpoint_state_dict(checkpoint, torch)
        with DefaultScope.overwrite_default_scope(scope_name):
            model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint did not strictly restore the configured model (including "
            "memory banks and frozen pretrained states): "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    try:
        model.to(device)
        model.eval()
        if cfg.get("differnet_deploy_scale_profiles"):
            model.enable_differnet_deploy_scale_profiles()
    except Exception as exc:
        raise RuntimeError(
            f"Could not move the restored model to device {device!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    return NativeModel(
        model=model,
        cfg=cfg,
        pipeline=pipeline,
        pipeline_cfg=pipeline_cfg,
        device=str(device),
        compose_type=Compose,
        pseudo_collate=pseudo_collate,
        torch_module=torch,
        predict_requires_grad=_predict_requires_grad(cfg, model),
        requires_cls_name=_requires_cls_name(cfg, model),
        bound_cls_name=_bound_cls_name(cfg),
        default_scope_type=DefaultScope,
        scope_name=scope_name,
        actual_device=actual_device,
    )


def _required_file(path: str | os.PathLike[str], label: str) -> Path:
    resolved = Path(path).expanduser().resolve(strict=False)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} file not found: {resolved}")
    return resolved


def _checkpoint_state_dict(checkpoint: Any, torch_module: Any) -> Mapping[str, Any]:
    """Select an explicitly supported state dict without rewriting its keys."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            "Checkpoint payload must be a state mapping or contain `state_dict`/`model`"
        )
    for key in ("state_dict", "model"):
        if key in checkpoint:
            candidate = checkpoint[key]
            if not _is_tensor_state_dict(
                candidate,
                torch_module,
                allow_empty=key == "state_dict",
            ):
                raise TypeError(
                    f"Checkpoint `{key}` is not a tensor state dict; "
                    "optimizer/training payloads cannot be used as model weights"
                )
            return candidate
    if _is_tensor_state_dict(checkpoint, torch_module):
        return checkpoint
    keys = ", ".join(sorted(map(str, checkpoint.keys()))[:12])
    raise KeyError(
        "Checkpoint does not contain a supported model state. Expected "
        f"`state_dict`, `model`, or a raw tensor mapping; top-level keys: {keys}"
    )


def _is_tensor_state_dict(
    value: Any,
    torch_module: Any,
    *,
    allow_empty: bool = False,
) -> bool:
    if not isinstance(value, Mapping) or not (value or allow_empty):
        return False
    for key, item in value.items():
        if not isinstance(key, str):
            return False
        if key == "_extra_state" or key.endswith("._extra_state"):
            continue
        if not torch_module.is_tensor(item):
            return False
    return True


def _find_test_pipeline(cfg: Any) -> list[Mapping[str, Any]]:
    dataset_entries = _test_dataset_pipelines(cfg.get("test_dataloader"))
    configured = [pipeline for pipeline, _path in dataset_entries if pipeline is not None]
    if configured:
        unresolved = [path for pipeline, path in dataset_entries if pipeline is None]
        if unresolved:
            raise RuntimeError(
                "Ambiguous test dataset preprocessing: some configured datasets "
                "define a pipeline while others do not: " + ", ".join(unresolved)
            )
        selected = configured[0]
        if any(candidate != selected for candidate in configured[1:]):
            raise RuntimeError(
                "Ambiguous test dataset preprocessing: configured test datasets "
                "or loaders use heterogeneous pipelines"
            )
        return copy.deepcopy(selected)

    for key in ("test_pipeline", "pipeline"):
        candidate = cfg.get(key)
        if candidate is not None:
            return _validated_pipeline(candidate, key)
    raise RuntimeError(
        "No resolvable test pipeline was found. Define `test_pipeline`, "
        "`pipeline`, or `test_dataloader.dataset.pipeline` in the config."
    )


def _test_dataset_pipelines(
    test_loader: Any,
) -> list[tuple[list[Mapping[str, Any]] | None, str]]:
    if test_loader is None:
        return []
    if isinstance(test_loader, Mapping):
        loaders = [test_loader]
    elif isinstance(test_loader, Sequence) and not isinstance(
        test_loader, (str, bytes)
    ):
        loaders = list(test_loader)
    else:
        raise RuntimeError(
            "test_dataloader must be one mapping or a sequence of mappings"
        )

    entries: list[tuple[list[Mapping[str, Any]] | None, str]] = []
    for index, loader in enumerate(loaders):
        path = f"test_dataloader[{index}]"
        if not isinstance(loader, Mapping):
            raise RuntimeError(f"{path} must be a mapping")
        if "dataset" not in loader:
            entries.append((None, f"{path}.dataset"))
            continue
        entries.extend(_dataset_pipelines(loader["dataset"], f"{path}.dataset"))
    return entries


def _dataset_pipelines(
    dataset: Any,
    path: str,
) -> list[tuple[list[Mapping[str, Any]] | None, str]]:
    if isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes)):
        entries: list[tuple[list[Mapping[str, Any]] | None, str]] = []
        for index, item in enumerate(dataset):
            entries.extend(_dataset_pipelines(item, f"{path}[{index}]"))
        return entries or [(None, path)]
    if not isinstance(dataset, Mapping):
        return [(None, path)]
    if "pipeline" in dataset:
        return [(_validated_pipeline(dataset["pipeline"], f"{path}.pipeline"), path)]

    entries = []
    for key in ("dataset", "datasets"):
        if key in dataset:
            entries.extend(_dataset_pipelines(dataset[key], f"{path}.{key}"))
    return entries or [(None, path)]


def _validated_pipeline(candidate: Any, path: str) -> list[Mapping[str, Any]]:
    if (
        not isinstance(candidate, Sequence)
        or isinstance(candidate, (str, bytes))
        or not candidate
        or not all(isinstance(item, Mapping) for item in candidate)
    ):
        raise RuntimeError(
            f"Configured test pipeline at {path} must be a non-empty sequence "
            "of transform mappings"
        )
    return copy.deepcopy(list(candidate))


def _disable_network_pretraining(value: Any) -> None:
    """Disable constructor-time pretrained downloads; strict restore is the gate."""
    if isinstance(value, Mapping):
        for key, item in list(value.items()):
            if key in {"pretrained", "pre_trained", "pretrained_backbone", "weights"}:
                if isinstance(item, bool):
                    value[key] = False
                elif isinstance(item, str):
                    if item.startswith(("http://", "https://")):
                        value[key] = None
                    elif not _looks_like_weight_path(item):
                        # Named sources such as timm/open_clip's ``openai`` are
                        # download selectors. The exact checkpoint must carry
                        # those frozen weights for a strict native restore.
                        value[key] = None
            elif key == "init_cfg" and isinstance(item, Mapping):
                if str(item.get("type", "")).lower() == "pretrained":
                    checkpoint = item.get("checkpoint")
                    if checkpoint is None or str(checkpoint).startswith(("http://", "https://")):
                        value[key] = None
                    else:
                        _disable_network_pretraining(item)
            else:
                _disable_network_pretraining(item)
    elif isinstance(value, list):
        for item in value:
            _disable_network_pretraining(item)


def _disable_implicit_pretraining(
    value: Any,
    registry: Any,
    default_scope_type: Any,
    scope_name: str,
) -> None:
    """Disable constructor defaults that would fetch weights when omitted."""
    if isinstance(value, Mapping):
        module_type = value.get("type")
        target = None
        if module_type is not None:
            try:
                with default_scope_type.overwrite_default_scope(scope_name):
                    target = registry.get(module_type)
            except Exception:
                target = None
        if target is not None:
            constructor = target.__init__ if inspect.isclass(target) else target
            try:
                parameters = inspect.signature(constructor).parameters
            except (TypeError, ValueError):
                parameters = {}
            for name in ("pretrained", "pre_trained", "weights"):
                if name in value or name not in parameters:
                    continue
                default = parameters[name].default
                if default is inspect.Parameter.empty or default is None or default is False:
                    continue
                value[name] = False if isinstance(default, bool) else None
        for item in list(value.values()):
            _disable_implicit_pretraining(
                item,
                registry,
                default_scope_type,
                scope_name,
            )
    elif isinstance(value, list):
        for item in value:
            _disable_implicit_pretraining(
                item,
                registry,
                default_scope_type,
                scope_name,
            )


def _bind_native_device(model_cfg: Any, requested_device: str) -> str | None:
    """Bind lazy local VLM execution to the requested native device."""
    if not isinstance(model_cfg, Mapping):
        return requested_device
    model_type = model_cfg.get("type", "")
    if isinstance(model_type, str):
        model_type = model_type.rsplit(".", 1)[-1]
    else:
        model_type = getattr(model_type, "__name__", str(model_type))
    if model_type != "VLMADDetector":
        return requested_device
    backend = model_cfg.get("backend", "ollama")
    if backend == "huggingface-local":
        model_cfg["local_device"] = requested_device
        return requested_device
    if backend == "ollama":
        return None
    return requested_device


def _transform_name(config: Mapping[str, Any]) -> str:
    transform_type = config.get("type", "")
    if isinstance(transform_type, str):
        return transform_type.rsplit(".", 1)[-1]
    return getattr(transform_type, "__name__", "")


def _looks_like_weight_path(value: str) -> bool:
    path = Path(value).expanduser()
    return bool(
        path.is_absolute()
        or "/" in value
        or "\\" in value
        or path.suffix.lower() in {".bin", ".ckpt", ".pth", ".pt", ".safetensors"}
    )


def _predict_requires_grad(cfg: Any, model: Any) -> bool:
    explicit = cfg.get("native_predict_requires_grad")
    if explicit is not None:
        return bool(explicit)
    return bool(getattr(model, "tta_enabled", False))


def _requires_cls_name(cfg: Any, model: Any) -> bool:
    explicit = cfg.get("native_require_cls_name")
    if explicit is not None:
        return bool(explicit)
    model_type = str(cfg.get("model", {}).get("type", "")).rsplit(".", 1)[-1].lower()
    class_sensitive = {
        "aaclipdetector",
        "adaclipdetector",
        "anomalyclipdetector",
        "anomalyclipofficialdetector",
        "anovldetector",
        "muscdetector",
        "nsadetector",
        "saadetector",
        "winclipdetector",
    }
    return bool(
        getattr(model, "requires_full_test_postprocess", False)
        or model_type in class_sensitive
    )


def _bound_cls_name(cfg: Any) -> str | None:
    test_loader = cfg.get("test_dataloader")
    dataset = test_loader.get("dataset") if isinstance(test_loader, Mapping) else None
    while isinstance(dataset, Mapping):
        for key in ("target_cls", "cls_name", "category"):
            value = dataset.get(key)
            if isinstance(value, str) and value:
                return value
        cls_names = dataset.get("cls_names")
        if (
            isinstance(cls_names, Sequence)
            and not isinstance(cls_names, (str, bytes))
            and len(cls_names) == 1
            and isinstance(cls_names[0], str)
            and cls_names[0]
        ):
            return cls_names[0]
        dataset = dataset.get("dataset")
    model_cls_name = cfg.get("model", {}).get("class_name")
    if isinstance(model_cls_name, str) and model_cls_name.lower() not in {
        "",
        "object",
        "objects",
    }:
        return model_cls_name
    return None


def _expand_sources(source: Any) -> list[dict[str, Any]]:
    if isinstance(source, np.ndarray):
        return [{"img": source}]
    if isinstance(source, Mapping):
        if "img" not in source and "img_path" not in source:
            raise ValueError("Source mappings require `img` or `img_path`")
        return [dict(source)]
    if isinstance(source, (str, os.PathLike)):
        path = Path(source).expanduser()
        if path.is_file():
            return [{"img_path": str(path.resolve())}]
        if path.is_dir():
            return [
                {"img_path": str(item.resolve())}
                for item in sorted(
                    path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()
                )
                if item.is_file() and item.suffix.lower() in _IMAGE_SUFFIXES
            ]
        raise FileNotFoundError(f"Input source not found: {path}")
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        records: list[dict[str, Any]] = []
        for item in source:
            records.extend(_expand_sources(item))
        return records
    raise TypeError(
        "source must be an image path, directory, NumPy array, source mapping, "
        "or a sequence of those values"
    )


def _own_pending_fields(sample: Any) -> None:
    """Keep the sample for score_all() but detach its buffers before the next batch."""
    for key, value in _sample_fields(sample).items():
        if not key.startswith("pred_"):
            continue
        if isinstance(value, np.ndarray):
            owned = value.copy()
        elif callable(getattr(value, "detach", None)):
            owned = value.detach().clone()
        else:
            continue
        if isinstance(sample, MutableMapping):
            sample[key] = owned
        else:
            setattr(sample, key, owned)


def _pair_predictions(
    predictions: Sequence[Any], identities: Sequence[dict[str, Any]],
) -> list[tuple[Any, dict[str, Any]]]:
    """Restore input order when a model returns a complete set of unique keys."""
    for key in ("input_id", "img_path"):
        expected = [item.get(key) for item in identities]
        if not all(expected):
            continue
        actual = [p.get(key) if isinstance(p, Mapping) else getattr(p, key, None) for p in predictions]
        if not all(actual):
            continue
        if key == "img_path" and actual != expected:
            actual = [Path(path).expanduser().resolve() for path in actual]
            expected = [Path(path).expanduser().resolve() for path in expected]
        if actual != expected:
            by_key = dict(zip(actual, predictions))
            if len(by_key) != len(expected) or by_key.keys() != set(expected):
                raise ValueError(f"Model returned inconsistent or duplicate {key} values.")
            predictions = [by_key[value] for value in expected]
        break
    return list(zip(predictions, identities))


def _prediction_dict(prediction: Any, identity: Mapping[str, Any], *, preserve_scalar_dtype=False) -> dict[str, Any]:
    result = {key: value for key, value in identity.items() if not key.startswith("_")}
    fields = _sample_fields(prediction)
    if "input_id" in fields and fields["input_id"] != identity["input_id"]:
        raise ValueError("Model input_id differs from the source record.")
    path = fields.get("img_path")
    expected = identity.get("img_path")
    if path and path != expected:
        if not expected or Path(path).expanduser().resolve() != Path(expected).expanduser().resolve():
            raise ValueError("Model img_path differs from the source record.")
    for key, value in fields.items():
        if key.startswith("pred_"):
            result[key] = _encode_value(value, preserve_scalar_dtype=preserve_scalar_dtype)
    if "explanation" in fields:
        result["explanation"] = _encode_value(fields["explanation"])
    if not any(key.startswith("pred_") for key in result):
        raise RuntimeError("Model prediction did not provide any native `pred_*` field")
    for key in identity.get("_explicit_gt_fields", ()):
        if key in fields:
            result[key] = _encode_value(fields[key])
    return result


def _sample_fields(sample: Any) -> dict[str, Any]:
    if isinstance(sample, Mapping):
        return dict(sample)
    keys = getattr(sample, "all_keys", None)
    if callable(keys):
        return {key: getattr(sample, key) for key in keys() if hasattr(sample, key)}
    to_dict = getattr(sample, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
        if isinstance(value, Mapping):
            return dict(value)
    return {
        key: value
        for key, value in vars(sample).items()
        if key.startswith(("pred_", "gt_")) or key in {"input_id", "img_path"}
    }


def _encode_value(value: Any, *, preserve_scalar_dtype=False) -> Any:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        value = numpy_method()
    if isinstance(value, np.ndarray):
        # A CPU tensor's NumPy view may be overwritten by the next inference.
        return value.item() if value.ndim == 0 and not preserve_scalar_dtype else value.copy()
    if isinstance(value, np.generic):
        return value if preserve_scalar_dtype else value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {key: _encode_value(item, preserve_scalar_dtype=preserve_scalar_dtype) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(item, preserve_scalar_dtype=preserve_scalar_dtype) for item in value]
    return value


def configured_model_type(cfg: Any) -> str:
    """Return the exact configured detector type without its registry scope."""
    model = cfg.get("model")
    if not isinstance(model, Mapping) or not model.get("type"):
        raise ValueError("Config does not declare `model.type`")
    model_type = model["type"]
    if not isinstance(model_type, str):
        return getattr(model_type, "__name__", str(model_type))
    return model_type.rsplit(".", 1)[-1]


def canonical_method_slug(cfg: Any) -> str:
    """Map the configured detector identity to the deployment catalog slug."""
    model_type = configured_model_type(cfg)
    special = {
        "AnomalyCLIPOfficialDetector": "anomalyclip",
        "PaperShapedFREPCADetector": "fre",
        "ReverseDistillation": "rd",
        "SAADetector": "saaplus",
    }
    if model_type in special:
        return special[model_type]
    stem = model_type.removesuffix("Detector")
    return "".join(character for character in stem.lower() if character.isalnum())


__all__ = [
    "NativeModel",
    "build_native",
    "canonical_method_slug",
    "configured_model_type",
]
