"""Deploy the pinned L2BT VisA one-class author release."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import RLock

from mmengine.model import BaseModel
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import transforms as T
from torchvision.transforms import functional as TV

from baoiad.deploy.bundle import file_sha256
from baoiad.registry import MODELS, TRANSFORMS


_IMAGE_SIZE = 1036
_DINO_LAYERS = (7, 11)
_AUTHOR_STUDENTS_SHA = "e7bb3defe82be63b8110809d807305b560a316d03b78c9936a88fdf266085b57"
_DINO_SOURCE_SHA = "6e68654253a55f3ac62f42625549ad36028f800ce063b4a6f2bee0d5932bd4a6"
_DINO_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
_IMPORT_LOCK = RLock()
_DINO_IMPORTED_ROOT: Path | None = None


def _require_digest(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise ValueError(f"L2BT source hash differs: {path}")


def _check_origin(root: Path) -> None:
    expected = root / "dinov2"
    for name, module in tuple(sys.modules.items()):
        if name != "dinov2" and not name.startswith("dinov2."):
            continue
        file = getattr(module, "__file__", None)
        paths = (file,) if file else getattr(module, "__path__", ())
        if not paths or any(not Path(path).resolve().is_relative_to(expected) for path in paths):
            raise RuntimeError(f"Conflicting DINOv2 source module: {name}")


def _build_backbone(root: Path, manifest: Path) -> nn.Module:
    """Construct the exact official Hub architecture without resolving a URL."""
    global _DINO_IMPORTED_ROOT
    from baoiad.deploy.source_manifest import check_manifest
    metadata = check_manifest(manifest, _DINO_SOURCE_SHA)
    if metadata["commit"] != _DINO_COMMIT:
        raise ValueError("L2BT source DINOv2 revision differs")
    for name, entry in metadata["files"].items():
        if Path(name).suffix == ".py":
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"L2BT DINOv2 source escapes its root: {name}")
            _require_digest(path, entry["sha256"])
    with _IMPORT_LOCK:
        primary = _DINO_IMPORTED_ROOT or root
        _check_origin(primary)
        backbone = torch.hub.load(str(primary), "dinov2_vitb14_reg", source="local", pretrained=False)
        _check_origin(primary)
        _DINO_IMPORTED_ROOT = primary
    return backbone


def _author_students(source: Path) -> type[nn.Module]:
    _require_digest(source, _AUTHOR_STUDENTS_SHA)
    name = "_bao_l2bt_author_students_13ab1f193f98"
    with _IMPORT_LOCK:
        if name not in sys.modules:
            spec = spec_from_file_location(name, source)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load the author L2BT students: {source}")
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        return sys.modules[name].FeatureProjectionMLP


class _L2BTTeacher(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        middle, last = self.backbone.get_intermediate_layers(inputs, list(_DINO_LAYERS))
        return middle, last


@TRANSFORMS.register_module()
class L2BTAuthorDeployInput:
    """Apply the release's square padding, RGB normalization and binary mask."""

    def __init__(self) -> None:
        self.image_transform = T.Compose([
            T.Resize((_IMAGE_SIZE, _IMAGE_SIZE), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.ToTensor()

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as opened:
            image = opened.convert("RGB")
            width, height = image.size
            side = max(image.size)
            left, top = (side - width) // 2, (side - height) // 2
            padding = (left, top, side - width - left, side - height - top)
            row["img"] = self.image_transform(TV.pad(image, padding, padding_mode="edge"))
        mask_path = row.get("gt_mask_path")
        if mask_path:
            with Image.open(mask_path) as mask:
                row["gt_mask"] = torch.where(self.mask_transform(mask.convert("L")) > 0.5, 1., 0.)
        else:
            if row.get("gt_label", 0) != 0:
                raise ValueError("A labeled L2BT anomaly requires its original mask.")
            row["gt_mask"] = torch.zeros((1, height, width))
        row["img_shape"] = (_IMAGE_SIZE, _IMAGE_SIZE)
        row["ori_shape"] = (height, width)
        return row


@MODELS.register_module()
class L2BTAuthorDeployDetector(BaseModel):
    """Run the three author networks and keep image-space scoring in PyTorch."""

    def __init__(
        self,
        dino_source: str,
        dino_manifest: str,
        l2bt_students: str,
        category: str,
        source_max_side: int,
        data_preprocessor: dict | None = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        if not category or source_max_side <= 0:
            raise ValueError("L2BT requires a category and the frozen first-image maximum side.")
        root = Path(dino_source).resolve(strict=True)
        manifest = Path(dino_manifest).resolve(strict=True)
        backbone = _build_backbone(root, manifest)
        students = _author_students(Path(l2bt_students).resolve(strict=True))
        self.teacher = _L2BTTeacher(backbone)
        self.backward_net = students(in_features=backbone.embed_dim, out_features=backbone.embed_dim)
        self.forward_net = students(in_features=backbone.embed_dim, out_features=backbone.embed_dim)
        self.category = category
        self.source_max_side = source_max_side
        self.token_grid = _IMAGE_SIZE // backbone.patch_size
        self.register_buffer("weight_l", torch.ones((1, 1, 5, 5)) / 25, persistent=False)
        self.register_buffer("weight_u", torch.ones((1, 1, 7, 7)) / 49, persistent=False)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training or data_samples is None or len(data_samples) != 1:
            raise ValueError("The author L2BT VisA inference runs one image at a time.")
        sample = data_samples[0]
        if sample.cls_name != self.category:
            raise ValueError("The L2BT release checkpoint does not match the query category.")
        if not isinstance(inputs, Tensor):
            inputs = torch.stack(inputs)
        if inputs.shape != (1, 3, _IMAGE_SIZE, _IMAGE_SIZE):
            raise ValueError("L2BT author inference expects RGB at 1036 × 1036.")

        middle, last = self.teacher(inputs)
        predicted_middle = self.backward_net(last)
        predicted_last = self.forward_net(middle)
        middle_error = (F.normalize(predicted_middle, dim=-1) - F.normalize(middle, dim=-1)).pow(2).sum(-1).sqrt()
        last_error = (F.normalize(predicted_last, dim=-1) - F.normalize(last, dim=-1)).pow(2).sum(-1).sqrt()
        anomaly = (middle_error * last_error).reshape(1, 1, self.token_grid, self.token_grid)
        side = self.source_max_side
        anomaly = F.interpolate(anomaly, size=(side, side), mode="bilinear")
        for _ in range(5):
            anomaly = F.conv2d(anomaly, self.weight_l, padding=2)
        for _ in range(3):
            anomaly = F.conv2d(anomaly, self.weight_u, padding=3)
        anomaly = TV.center_crop(anomaly.reshape(side, side), sample.gt_mask.shape[-2:])
        top_k = int(anomaly.numel() * 0.001)
        sample.pred_score = float(torch.topk(anomaly.flatten(), k=top_k).values.mean().cpu())
        sample.pred_anomaly_map = anomaly.cpu()
        return [sample]
