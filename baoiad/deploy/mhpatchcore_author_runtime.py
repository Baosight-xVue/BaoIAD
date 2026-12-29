"""Deploy the pinned MH-PatchCore encoder with original CPU fitted scoring."""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import RLock

import cv2
from mmengine.model import BaseModel
import numpy as np
import torch
from torch import nn
from torchvision import tv_tensors

from baoiad.datasets.transforms.formatting import PackADInputs
from baoiad.deploy.bundle import file_sha256
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS


_COMMIT = "fecde8b1c76463041102d49d999050ffe17a02c6"
_MANIFEST = "121dd1d635ec1f98fda78adf24f811a4881f07b1ab81e369fd625bdf5f610d38"
_SCOPE = "2106660beced321409df162b16f547f264b6d3b687ffa3399c4e7c9752368bbf"
_RECIPE_PATH = "configs/mvtec/baselines/mvtec_streaming_mh_patchcore.yaml"
_WEIGHT_NAME = "wide_resnet50_2-9ba9bcbe.pth"
_STATE_NAMES = {"nnscorer_features.pkl", "nnscorer_search_index.faiss", "patchcore_params.pkl"}
_INPUT_SIZE = (224, 224)
_ENCODER_STAGES = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3")
_SOURCE_LOCK = RLock()
_IMPORTED_ROOT: Path | None = None


def _verify(path: Path, digest: str, size: int | None = None) -> Path:
    if file_sha256(path) != digest or (size is not None and path.stat().st_size != size):
        raise ValueError(f"MH-PatchCore artifact differs from its frozen identity: {path}")
    return path


def _verify_bound(path: Path, binding: dict) -> Path:
    return _verify(path, binding["sha256"], binding["bytes"])


def _load_author_modules(root: Path) -> None:
    global _IMPORTED_ROOT
    from baoiad.deploy.source_manifest import check_manifest
    manifest = check_manifest(root / "AUTHOR_SOURCE_MANIFEST.json", _MANIFEST)
    if manifest["commit"] != _COMMIT:
        raise ValueError("Unexpected MH-PatchCore source commit.")
    paths = {row["path"]: row for row in manifest["files"] if row["path"].startswith("mhpc/")}
    for relative, binding in paths.items():
        _verify_bound(root / relative, binding)
    if {str(path.relative_to(root)) for path in (root / "mhpc").rglob("*.py")} - paths.keys():
        raise ValueError("The MH-PatchCore source tree contains an unbound Python file.")

    with _SOURCE_LOCK:
        trusted_root = _IMPORTED_ROOT or root
        for name, module in tuple(sys.modules.items()):
            if name == "mhpc" or name.startswith("mhpc."):
                file = getattr(module, "__file__", None)
                locations = (file,) if file else getattr(module, "__path__", ())
                if not locations or any(
                    not Path(item).resolve().is_relative_to(trusted_root / "mhpc") for item in locations
                ):
                    raise RuntimeError(f"Foreign module in the MH-PatchCore namespace: {name}")
        sys.path.insert(0, str(trusted_root))
        try:
            import_module("mhpc.eval.pipeline")
        finally:
            sys.path.pop(0)
        _IMPORTED_ROOT = trusted_root


class MHPatchCoreAuthorEncoder(nn.Module):
    def __init__(self, extractor) -> None:
        super().__init__()
        stages = list(extractor.backbone.named_children())[:len(_ENCODER_STAGES)]
        if (extractor.dtype != torch.float32
                or extractor.layers_to_extract_from != ["layer2", "layer3"]
                or type(extractor._strategy).__name__ != "_SequentialChildrenStrategy"
                or tuple(name for name, _ in stages) != _ENCODER_STAGES
                or any(module.training for _, stage in stages for module in stage.modules())):
            raise ValueError("Unexpected MH-PatchCore author encoder topology or arithmetic contract.")
        blocks = deepcopy([stage for _, stage in stages])
        self.stem = nn.Sequential(*blocks[:5])
        self.layer2, self.layer3 = blocks[-2:]

    def forward(self, images):
        layer2 = self.layer2(self.stem(images.to(torch.float32)))
        return {"layer2": layer2, "layer3": self.layer3(layer2)}

    def close(self) -> None:
        """The extracted tensor path does not install feature hooks."""


@TRANSFORMS.register_module()
class MHPatchCoreAuthorInput(PackADInputs):
    """Read the frozen source image/mask and apply the author's joint transform."""

    def __init__(self) -> None:
        super().__init__()
        self._augmentor = None

    def transform(self, results: dict) -> dict:
        if self._augmentor is None:
            source = import_module("mhpc.core.plugins.dataloader.mvtec_dataloader_augment.augmentation_runtime")
            self._augmentor = source.JointAugmentor(
                source.build_transforms((256, 256), _INPUT_SIZE, False, None, torch.float32),
            )
        if "img" in results:
            if "img_path" in results:
                raise ValueError("Provide one image input for MH-PatchCore.")
            image = np.asarray(results["img"])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("MH-PatchCore array inputs require uint8 HWC RGB images.")
        else:
            bgr = cv2.imread(str(results["img_path"]))
            if bgr is None:
                raise FileNotFoundError(results["img_path"])
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask_path = results.get("gt_mask_path")
        if mask_path:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(mask_path)
        elif "gt_mask" in results:
            mask = np.asarray(results["gt_mask"])
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        frozen_label = int(results["gt_label"])
        if mask.shape != image.shape[:2] or int(mask.any()) != frozen_label:
            raise ValueError("MH-PatchCore source mask contradicts the supplied frozen label or image shape.")
        data = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        data, target = self._augmentor(image=data, mask=tv_tensors.Mask(mask), deterministic_seed=None)
        target = (target > 0).to(torch.float32)
        packed = super().transform(dict(results, img=data.to(torch.float32), gt_mask=target,
                                        gt_label=int(target.any())))
        packed["data_samples"].set_metainfo({"frozen_gt_label": frozen_label})
        return packed


@MODELS.register_module()
class MHPatchCoreAuthorDeployDetector(BaseModel):
    """Keep IPCA, covariance, memory and FAISS scoring in the verified author runtime."""

    def __init__(self, author_source, frozen_scope, backbone_checkpoint, fitted_root,
                 data_preprocessor=None, scope_sha256: str = _SCOPE) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        scope = json.loads(_verify(Path(frozen_scope), scope_sha256).read_text())["methods"]["MHPatchCore"]
        author_root = Path(author_source).resolve(strict=True)
        self._recipe = _verify_bound(author_root / _RECIPE_PATH, scope["author_config"])
        self._weight = _verify_bound(Path(backbone_checkpoint).resolve(strict=True), scope["backbone"])
        self._fitted_root = Path(fitted_root).resolve(strict=True)
        self._states = {row["category"]: row["source_state"] for row in scope["rows"]}
        _load_author_modules(author_root)
        self._lock = RLock()
        self._category = None
        source = self._build_author()
        extractor = source._create_feature_extractor()
        try:
            self.encoder = MHPatchCoreAuthorEncoder(extractor)
        finally:
            extractor.close()
        object.__setattr__(self, "_author", source)

    def _build_author(self):
        plugins_module = import_module("mhpc.core.plugins.plugin_chain")
        config_module = import_module("mhpc.eval.config")
        pipeline_module = import_module("mhpc.eval.pipeline")
        repro_module = import_module("mhpc.eval.reproducibility")
        bind_module = import_module("mhpc.util.param_binding")
        cfg = config_module.load_run_config(self._recipe)
        if (cfg.runtime.device != "cpu" or cfg.experiment.seed != 42
                or cfg.evaluation.calibration.mode != "none"
                or cfg.slot_params["dataloader"]["batch_size"] != 16):
            raise ValueError("MH-PatchCore deployment requires the frozen CPU streaming recipe.")
        import_module("mhpc.eval.pipeline_helpers")._validate_strict_streaming_pipeline_contract(cfg)
        device = torch.device("cpu")
        with _SOURCE_LOCK, TemporaryDirectory(prefix="baoiad-mhpc-hub-") as directory:
            # Author torchvision code still selects DEFAULT; its exact verified file
            # is already present under the filename consumed by that selector.
            checkpoints = Path(directory) / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / _WEIGHT_NAME).symlink_to(self._weight)
            original_hub = torch.hub.get_dir()
            torch.hub.set_dir(directory)
            try:
                preamble = repro_module.build_reproducibility_preamble(seed=cfg.experiment.seed, device=device)
                repro_module.apply_reproducibility_preamble(preamble)
                context = bind_module.build_plugin_bind_context(training_contract=cfg.training.contract, seed=preamble.seed)
                plugins = plugins_module.build_runtime_plugin_chain(
                    selection_map=cfg.plugins.as_selection_map(), bind_context=context, slot_params_map=cfg.slot_params,
                )
                return pipeline_module._build_model(config=cfg, device=device, plugin_bundle=plugins).eval()
            finally:
                torch.hub.set_dir(original_hub)

    def _select_category(self, category: str):
        if self._category == category:
            return self._author
        state = self._states[category]
        if set(state) != _STATE_NAMES:
            raise ValueError(f"Incomplete fitted state for MH-PatchCore {category}.")
        directory = self._fitted_root / category
        for name in sorted(state):
            _verify_bound(directory / name, state[name])
        author = self._author if self._category is None else self._build_author()
        author.load_from_path(str(directory))
        object.__setattr__(self, "_author", author)
        self._category = category
        return author

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode="predict"):
        if mode != "predict" or self.training or not data_samples:
            raise ValueError("MH-PatchCore author deployment requires eval mode and category metadata.")
        categories = {sample.cls_name for sample in data_samples}
        if len(categories) != 1 or not categories <= self._states.keys():
            raise ValueError("MH-PatchCore expects one frozen category per batch.")
        if not torch.is_tensor(inputs):
            inputs = torch.stack(inputs)
        if (inputs.device.type != "cpu" or inputs.dtype != torch.float32
                or inputs.shape[1:] != (3, *_INPUT_SIZE) or len(inputs) != len(data_samples)
                or len(inputs) > 16):
            raise ValueError("MH-PatchCore requires the author CPU FP32 224 × 224 batch contract.")
        with self._lock:
            author = self._select_category(categories.pop())
            author._create_feature_extractor = lambda: self.encoder
            try:
                prediction = author.infer_batch(inputs)
            finally:
                del author._create_feature_extractor
        scores = np.asarray(prediction.image_scores, dtype=np.float64)
        maps = np.asarray(prediction.pred_maps, dtype=np.float64).reshape(len(inputs), *_INPUT_SIZE)
        return build_predict_results(data_samples, scores, maps)
