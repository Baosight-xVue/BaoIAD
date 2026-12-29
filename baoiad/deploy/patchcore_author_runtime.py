"""Shared Amazon PatchCore encoder with the original per-category FAISS banks."""

from __future__ import annotations

from hashlib import sha256
from importlib import import_module
import io
import json
from pathlib import Path
import pickle
import sys
from threading import RLock

from mmengine.model import BaseModel
import torch
from torch import Tensor
from torchvision.models import wide_resnet50_2

from baoiad.checkpoint import load_checkpoint
from baoiad.deploy.patchcore_author_encoder import AmazonPatchCoreEncoder
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS


_SOURCE_COMMIT = "fcaa92f124fb1ad74a7acf56726decd4b27cbcad"
_SOURCE_MANIFEST = "eeaa80cfb5d0a554ae9735b3e62955db6ed4f2cc997776e2df9f8bde6342cff9"
# Portable manifest for the same release files.
_PORTABLE_SOURCE_MANIFEST = "e39c9aa2d7482e980b7dea6705f26d9f8d5f1cba7c8a5488f5cd7fa99a677ea4"
_ASSET_MANIFEST = "fe785bc219ca3d0cc754d858a85b619f97c9efe754bef15841991aaa3f7cf575"
_WEIGHT_SHA = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
_PARAMS_SHA = "3cddb4fe0c5b830a634abd810e36d7221c1d0d7743ff9920e8a3809545187bcb"
_RECIPE = "IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1"
_INDEX_NAME = "nnscorer_search_index.faiss"
_IMPORT_LOCK = RLock()
_IMPORTED_ROOT: Path | None = None


def _verify_file(path: Path, digest: str, expected_bytes: int | None = None) -> None:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    if h.hexdigest() != digest or (expected_bytes is not None and path.stat().st_size != expected_bytes):
        raise ValueError(f"Amazon PatchCore asset differs from the pinned release: {path}")


def _verified_json(path: Path, digest: str, *alternatives: str) -> dict:
    data = path.read_bytes()
    if sha256(data).hexdigest() not in (digest, *alternatives):
        from baoiad.deploy.source_manifest import check_manifest
        return check_manifest(path, alternatives[0] if alternatives else digest)
    return json.loads(data)


class _PrimitiveRecipeReader(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"Unexpected object in the Amazon PatchCore recipe: {module}.{name}")


def _author_recipe(path: Path) -> dict:
    data = path.read_bytes()
    if sha256(data).hexdigest() != _PARAMS_SHA:
        raise ValueError(f"Amazon PatchCore model recipe differs: {path}")
    recipe = _PrimitiveRecipeReader(io.BytesIO(data)).load()
    if (
        recipe.get("backbone.name") != "wideresnet50"
        or recipe.get("layers_to_extract_from") != ("layer2", "layer3")
        or recipe.get("input_shape") != (3, 224, 224)
    ):
        raise ValueError("Expected the Amazon WR50-224 release feature contract.")
    return recipe


def _author_modules(directory: Path, manifest: Path):
    global _IMPORTED_ROOT
    source = _verified_json(manifest, _SOURCE_MANIFEST, _PORTABLE_SOURCE_MANIFEST)
    if source["commit"] != _SOURCE_COMMIT:
        raise ValueError("Unexpected Amazon PatchCore source revision.")
    for item in source["files"]:
        if item["path"].startswith("src/patchcore/") and item["path"].endswith(".py"):
            _verify_file(directory/item["path"], item["sha256"])

    with _IMPORT_LOCK:
        root = (_IMPORTED_ROOT or directory)/"src"
        for name, module in tuple(sys.modules.items()):
            if name == "patchcore" or name.startswith("patchcore."):
                file = getattr(module, "__file__", None)
                locations = (file,) if file else getattr(module, "__path__", ())
                if not locations or any(
                    not Path(location).resolve().is_relative_to(root/"patchcore") for location in locations
                ):
                    raise RuntimeError(f"Foreign module in the Amazon PatchCore namespace: {name}")
        sys.path.insert(0, str(root))
        try:
            model = import_module("patchcore.patchcore")
            common = import_module("patchcore.common")
        finally:
            sys.path.pop(0)
        _IMPORTED_ROOT = root.parent
    return model, common


def _author_indexes(manifest: Path, paths: dict[str, str], expected: str = _ASSET_MANIFEST) -> dict[str, tuple[Path, str, int]]:
    data = _verified_json(manifest, expected)
    if data["author_release_commit"] != _SOURCE_COMMIT or data["archive_recipe"] != _RECIPE:
        raise ValueError("Unexpected Amazon PatchCore bank recipe or revision.")
    if set(paths) != set(data["categories"]) or len(paths) != 15:
        raise ValueError("Expected all 15 Amazon MVTec AD release banks.")
    entries = {}
    for item in data["files"]:
        name = Path(item["path"])
        if name.name == _INDEX_NAME:
            category = name.parent.name.removeprefix("mvtec_")
            if category in entries:
                raise ValueError(f"Duplicate Amazon PatchCore index: {category}")
            entries[category] = (Path(paths[category]), item["sha256"], item["bytes"])
    if entries.keys() != paths.keys():
        raise ValueError("Amazon PatchCore bank coverage differs from the manifest.")
    return entries


@MODELS.register_module()
class PatchCoreAmazonAuthorDeployDetector(BaseModel):
    """Expose the shared encoder and retain the original Amazon CPU estimator."""

    def __init__(
        self,
        author_source: str,
        author_manifest: str,
        index_manifest: str,
        backbone_checkpoint: str,
        release_params: str,
        release_indices: dict[str, str],
        data_preprocessor: dict | None = None,
        index_manifest_sha256: str = _ASSET_MANIFEST,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        recipe = _author_recipe(Path(release_params))
        self._indexes = _author_indexes(Path(index_manifest), release_indices, index_manifest_sha256)
        model, common = _author_modules(Path(author_source).resolve(strict=True), Path(author_manifest))
        weight = Path(backbone_checkpoint)
        _verify_file(weight, _WEIGHT_SHA)
        backbone = wide_resnet50_2(weights=None)
        backbone.load_state_dict(load_checkpoint(weight, trusted=False), strict=True)
        backbone.name = recipe.pop("backbone.name")
        device = torch.device("cpu")
        author = model.PatchCore(device)
        author.load(
            **recipe, backbone=backbone, device=device,
            # Avoid competing OpenMP runtimes in macOS PyTorch and FAISS wheels.
            nn_method=common.FaissNN(False, 1 if sys.platform == "darwin" else 2),
        )
        author.eval()
        self.encoder = AmazonPatchCoreEncoder.from_author_aggregator(
            author.forward_modules["feature_aggregator"],
        )
        author.forward_modules["feature_aggregator"] = self.encoder
        # The shared encoder is the only neural state in the BaoIAD checkpoint.
        # The original source keeps its tensor operators and active FAISS bank.
        del author.backbone
        object.__setattr__(self, "_author", author)
        self._index_lock = RLock()
        self._active_category = None

    def _select_bank(self, category: str) -> None:
        if self._active_category == category:
            return
        index, digest, size = self._indexes[category]
        _verify_file(index, digest, size)
        self._author.anomaly_scorer.nn_method.load(str(index))
        self._active_category = category

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training or not data_samples:
            raise ValueError("Amazon PatchCore release inference requires eval mode and category metadata.")
        categories = {sample.cls_name for sample in data_samples}
        if len(categories) != 1 or not categories <= self._indexes.keys():
            raise ValueError("Amazon PatchCore expects one of its released categories per batch.")
        if not isinstance(inputs, Tensor):
            inputs = torch.stack(inputs)
        if inputs.device.type != "cpu" or inputs.dtype != torch.float32 or inputs.shape[1:] != (3, 224, 224):
            raise ValueError("The Amazon CPU release expects FP32 inputs at 224 × 224.")

        with self._index_lock:
            self._select_bank(categories.pop())
            self._author.forward_modules["feature_aggregator"] = self.encoder
            scores, maps = self._author._predict(inputs)
        return build_predict_results(data_samples, scores, maps)
