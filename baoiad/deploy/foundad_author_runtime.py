"""Deploy the pinned FoundAD MVTec one-shot DINOv3 release."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from importlib.machinery import ModuleSpec
from pathlib import Path
import json
import sys
from threading import RLock
from types import ModuleType

from mmengine.model import BaseModel
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import transforms as T

from baoiad.checkpoint import load_checkpoint
from baoiad.registry import MODELS, TRANSFORMS


_FOUNDAD_SOURCE = (
    "89ca4dc3709ae517b47eba880a615cb032bcd7aa",
    "d95a29a1289a6681d345f4eaf5d54bc199585bef1ade01397a3c49755408cd21",
)
_DINO_SOURCE = (
    "6876159a11b4df116f30f667f8c9888617df0751",
    "018d568187e25b0e15bd424971c5f043acb32878f2eafd6555134b2afac1908d",
)
_BACKBONE_SHA = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
_RELEASE_SHA = "89bd5fa06c3a344a1cbf601dad517e5871d26f9e565298bdf0dc2af2d4ae1c5a"
_IMAGE_SIZE = 512
_TOKEN_GRID = 32
_IMPORT_LOCK = RLock()
_IMPORTED_SOURCE_ROOTS: dict[str, Path] = {}


def _check_file(path: Path, expected: str) -> None:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"FoundAD release asset hash differs: {path}")


def _check_source(root: Path, identity: tuple[str, str]) -> None:
    manifest = root / "AUTHOR_SOURCE_MANIFEST.json"
    commit, manifest_sha256 = identity
    _check_file(manifest, manifest_sha256)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata["commit"] != commit:
        raise ValueError(f"FoundAD source revision differs: {root}")
    for entry in metadata["files"]:
        relative = Path(entry["path"])
        if relative.suffix == ".py":
            _check_file(root / relative, entry["sha256"])


@contextmanager
def _pinned_import_directory(prefix: str, directory: Path):
    """Reuse verified module objects when two bundles carry identical source."""
    with _IMPORT_LOCK:
        known = _IMPORTED_SOURCE_ROOTS.get(prefix)
        root = directory if known is None else known
        for name, module in tuple(sys.modules.items()):
            if name == prefix or name.startswith(prefix + "."):
                locations = getattr(module, "__path__", ())
                file = getattr(module, "__file__", None)
                if file:
                    locations = (file,)
                expected = root / prefix
                if not locations or any(
                    not Path(location).resolve().is_relative_to(expected) for location in locations
                ):
                    raise RuntimeError(f"Conflicting module in FoundAD source namespace: {name}")
        if prefix == "src" and prefix not in sys.modules:
            # FoundAD's generic src package is a namespace directory. Bind its
            # search path so another installed src package cannot take priority.
            namespace = ModuleType(prefix)
            namespace.__spec__ = ModuleSpec(prefix, loader=None, is_package=True)
            namespace.__path__ = [str(root / prefix)]
            namespace.__spec__.submodule_search_locations = namespace.__path__
            sys.modules[prefix] = namespace
        sys.path.insert(0, str(root))
        try:
            yield
        finally:
            sys.path.pop(0)
        _IMPORTED_SOURCE_ROOTS[prefix] = root


class _FoundADDinoEncoder(nn.Module):
    """Expose the first of the last three official DINOv3 token taps."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, inputs: Tensor) -> Tensor:
        return self.backbone.get_intermediate_layers(
            inputs, n=3, return_class_token=False,
        )[0]


@TRANSFORMS.register_module()
class FoundADAuthorInput:
    """Apply the original square PIL resize and ImageNet normalization."""

    def __init__(self) -> None:
        self.image_transform = T.Compose([
            T.Resize((_IMAGE_SIZE, _IMAGE_SIZE)),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.Compose([
            T.Resize((_IMAGE_SIZE, _IMAGE_SIZE)),
            T.ToTensor(),
        ])

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as image:
            row["ori_shape"] = (image.height, image.width)
            row["img"] = self.image_transform(image.convert("RGB"))
        mask_path = row.get("gt_mask_path")
        if mask_path:
            with Image.open(mask_path) as mask:
                row["gt_mask"] = self.mask_transform(mask.convert("L"))
        else:
            row["gt_mask"] = torch.zeros((1, _IMAGE_SIZE, _IMAGE_SIZE))
        row["img_shape"] = (_IMAGE_SIZE, _IMAGE_SIZE)
        return row


@MODELS.register_module()
class FoundADAuthorDeployDetector(BaseModel):
    """Run the shared author release through explicit encoder and predictor calls."""

    requires_full_test_postprocess = True

    def __init__(
        self,
        foundad_source: str,
        dino_source: str,
        backbone_checkpoint: str,
        release_checkpoint: str,
        data_preprocessor: dict | None = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        foundad_root = Path(foundad_source).resolve(strict=True)
        dino_root = Path(dino_source).resolve(strict=True)
        backbone_path = Path(backbone_checkpoint).resolve(strict=True)
        release_path = Path(release_checkpoint).resolve(strict=True)
        _check_source(foundad_root, _FOUNDAD_SOURCE)
        _check_source(dino_root, _DINO_SOURCE)
        _check_file(backbone_path, _BACKBONE_SHA)
        _check_file(release_path, _RELEASE_SHA)

        with _pinned_import_directory("dinov3", dino_root):
            backbones = import_module("dinov3.hub.backbones")
            backbone = backbones.dinov3_vitb16(pretrained=False)
        backbone.load_state_dict(load_checkpoint(backbone_path, trusted=False), strict=True)
        backbone.requires_grad_(False).eval()
        self.encoder = _FoundADDinoEncoder(backbone)

        with _pinned_import_directory("src", foundad_root / "foundad"):
            vision = import_module("src.dinov2.models.vision_transformer")
            self.predictor = vision.vit_predictor(
                num_patches=backbone.patch_embed.num_patches,
                embed_dim=backbone.embed_dim,
                predictor_embed_dim=384,
                depth=6,
                if_pe=False,
                feat_normed=False,
            )
        state = load_checkpoint(release_path, trusted=False)
        if "projector" not in state or state["projector"] is not None:
            raise ValueError("The FoundAD DINOv3 release must have no projector state.")
        self.predictor.load_state_dict(state["predictor"], strict=True)
        self.predictor.requires_grad_(False).eval()
        self._pending: list[tuple[list, Tensor, Tensor]] = []

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training or not data_samples:
            raise ValueError("FoundAD author inference requires labeled sample metadata and eval mode.")
        classes = {sample.cls_name for sample in data_samples}
        if len(classes) != 1 or not next(iter(classes)):
            raise ValueError("FoundAD author normalization expects one named category.")
        if self._pending and self._pending[0][0][0].cls_name not in classes:
            raise ValueError("Finish scoring the previous FoundAD category first.")
        if not isinstance(inputs, Tensor):
            inputs = torch.stack(inputs)
        if inputs.shape[1:] != (3, _IMAGE_SIZE, _IMAGE_SIZE):
            raise ValueError("FoundAD author inference expects 512 × 512 RGB input.")

        encoded = self.encoder(inputs)
        predicted = self.predictor(encoded)
        errors = F.mse_loss(encoded, predicted, reduction="none").mean(dim=2)
        scores = torch.topk(errors, 10, dim=1).values.mean(dim=1)
        maps = F.interpolate(
            errors.reshape(-1, 1, _TOKEN_GRID, _TOKEN_GRID),
            size=inputs.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        self._pending.append((data_samples, scores.cpu(), maps.cpu()))
        return data_samples

    @torch.no_grad()
    def score_all(self) -> None:
        pending, self._pending = self._pending, []
        if not pending:
            raise ValueError("FoundAD needs the category predictions before normalization.")
        batches, scores, maps = zip(*pending)
        scores = torch.cat(scores).numpy()
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        maps = torch.cat(maps)
        low, high = maps.min(), maps.max()
        maps = (maps - low) / (high - low + 1e-8)
        for sample, score, anomaly_map in zip(
            (sample for batch in batches for sample in batch), scores, maps, strict=True,
        ):
            sample.pred_score = float(score)
            sample.pred_anomaly_map = anomaly_map
