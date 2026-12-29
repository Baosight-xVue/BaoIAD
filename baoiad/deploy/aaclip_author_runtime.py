"""Serve the two fixed AA-CLIP author-source MVTec inference states."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import sys
from threading import RLock

from mmengine.model import BaseModel
from PIL import Image
import torch
from torch import Tensor, nn
from torchvision import transforms as T

from baoiad.deploy.bundle import file_sha256
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS


AUTHOR_COMMIT = "53db195f230442aa118c246876c94ba1c76139cc"
AUTHOR_MANIFEST = "aaclip-pinned-source.json"
AUTHOR_MANIFEST_SHA256 = "0e5251b40e4681517203579de781a6e3ece1c97e75d47e1a93d037be08ea3c4d"
TOKENIZER_SHA256 = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
MVTec_CLASSES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "transistor", "toothbrush", "wood", "zipper",
)
IMAGE_SIZE = 518
_AUTHOR_NAMESPACES = ("model", "dataset", "utils", "forward_utils")
_SOURCE_LOCK = RLock()
_IMPORTED_SOURCE: Path | None = None


def _verify_file(path: Path, digest: str) -> None:
    if file_sha256(path) != digest:
        raise ValueError(f"AA-CLIP source identity differs: {path}")


def validate_author_source(root: Path) -> dict:
    manifest_path = root / AUTHOR_MANIFEST
    from baoiad.deploy.source_manifest import check_manifest
    manifest = check_manifest(manifest_path, AUTHOR_MANIFEST_SHA256)
    if manifest["commit"] != AUTHOR_COMMIT:
        raise ValueError("Unexpected AA-CLIP author revision.")
    for name, row in manifest["code_files"].items():
        _verify_file(root / name, row["sha256"])
    _verify_file(root / "model/bpe_simple_vocab_16e6.txt.gz", TOKENIZER_SHA256)
    return manifest


def _assert_author_imports(root: Path) -> None:
    for name, module in tuple(sys.modules.items()):
        namespace = name.split(".", 1)[0]
        if namespace not in _AUTHOR_NAMESPACES:
            continue
        file = getattr(module, "__file__", None)
        if file:
            valid = Path(file).resolve().is_relative_to(root)
        else:
            paths = tuple(getattr(module, "__path__", ()))
            valid = bool(paths) and all(Path(p).resolve().is_relative_to(root) for p in paths)
        if not valid:
            raise RuntimeError(f"Conflicting module in AA-CLIP source namespace: {name}")


@contextmanager
def author_imports(root: Path):
    """Load only the versioned author source, reusing earlier verified imports."""
    global _IMPORTED_SOURCE
    root = root.resolve(strict=True)
    validate_author_source(root)
    with _SOURCE_LOCK:
        source = _IMPORTED_SOURCE or root
        _assert_author_imports(source)
        sys.path.insert(0, str(source))
        try:
            clip = import_module("model.clip")
            adapter = import_module("model.adapter")
            forward = import_module("forward_utils")
            constants = import_module("dataset.constants")
            _assert_author_imports(source)
            if tuple(constants.CLASS_NAMES["MVTec"]) != MVTec_CLASSES or constants.DOMAINS["MVTec"] != "Industrial":
                raise ValueError("Unexpected author MVTec classes or domain.")
            _IMPORTED_SOURCE = source
            yield clip, adapter, forward
        finally:
            sys.path.pop(0)


@TRANSFORMS.register_module()
class AACLIPAuthorInput:
    """The original single-class RGB and mask preprocessing for MVTec."""

    def __init__(self) -> None:
        self.image = T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE), T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.mask = T.Compose([T.Resize((IMAGE_SIZE, IMAGE_SIZE), T.InterpolationMode.NEAREST), T.ToTensor()])

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as image:
            row["img"] = self.image(image.convert("RGB"))
        if row.get("gt_mask_path"):
            with Image.open(row["gt_mask_path"]) as mask:
                row["gt_mask"] = (self.mask(mask.convert("L")) != 0).float()
        elif "gt_mask" not in row:
            row["gt_mask"] = torch.zeros((1, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
        return row


class _AACLIPAuthorScoreGraph(nn.Module):
    def __init__(self, adapted: nn.Module, similarity_map) -> None:
        super().__init__()
        # The pinned AdaptedCLIP.forward uses these visual-only members.
        self.image_encoder = adapted.image_encoder
        self.image_adapter = adapted.image_adapter
        self.image_adapt_until = adapted.image_adapt_until
        self.i_w = adapted.i_w
        self.levels = adapted.levels
        self._author_visual = type(adapted).forward
        self._similarity_map = similarity_map
        self.register_buffer("text_embeddings", torch.zeros((len(MVTec_CLASSES), 768, 2)))

    def forward(self, packed: Tensor) -> tuple[Tensor, Tensor]:
        category = packed[0, 0, IMAGE_SIZE, :1].long()
        text = self.text_embeddings.index_select(0, category).squeeze(0)
        # A marker row transports the class through the single-tensor graph ABI.
        images = packed[:, :, :IMAGE_SIZE, :].contiguous()
        patch_features, det_feature = self._author_visual(self, images)
        scores = ((det_feature @ text)[:, 1] + 1) / 2
        maps = [
            self._similarity_map(features, text, IMAGE_SIZE, test=True, domain="Industrial")
            for features in patch_features
        ]
        return scores, torch.cat(maps, dim=1).sum(1)


@MODELS.register_module()
class AACLIPAuthorDeployDetector(BaseModel):
    """Restore the complete visual state and frozen class-prompt embeddings."""

    def __init__(self, author_source: str, data_preprocessor: dict | None = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        with author_imports(Path(author_source)) as (clip, adapter, forward):
            model_cfg = clip.get_model_config("ViT-L-14-336")
            model_cfg["vision_cfg"]["image_size"] = IMAGE_SIZE
            # Instantiate the author topology without allocating the discarded text tower.
            with torch.device("meta"):
                backbone = clip.CLIP(**model_cfg, cast_dtype=clip.get_cast_dtype("fp32"))
                adapted = adapter.AdaptedCLIP(backbone, relu=False)
            self.author_score = _AACLIPAuthorScoreGraph(adapted, forward.calculate_similarity_map)
            self.author_score.to_empty(device="cpu").requires_grad_(False)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training or not data_samples:
            raise ValueError("AA-CLIP requires inference mode and sample class metadata.")
        category = data_samples[0].cls_name
        if category not in MVTec_CLASSES or any(sample.cls_name != category for sample in data_samples):
            raise ValueError("AA-CLIP requires one declared MVTec class per inference batch.")
        images = inputs if isinstance(inputs, Tensor) else torch.stack(inputs)
        if (images.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE) or images.dtype != torch.float32
                or images.shape[0] != len(data_samples) or not 1 <= len(data_samples) <= 32):
            raise ValueError("AA-CLIP expects 1–32 float32 RGB images at 518 × 518.")
        marker = images.new_full((images.shape[0], 3, 1, IMAGE_SIZE), MVTec_CLASSES.index(category))
        scores, maps = self.author_score(torch.cat((images, marker), dim=2))
        return build_predict_results(data_samples, img_scores=scores, score_maps=maps)


@torch.no_grad()
def pack_author_state(
    source: Path, backbone_path: Path, text_path: Path, image_path: Path,
    image_epoch: int, device: torch.device,
) -> dict[str, Tensor]:
    """Materialize the visual state and prompt table directly from accepted fitted assets."""
    with author_imports(source) as (clip, adapter, forward):
        old_path = clip._MODEL_CKPT_PATHS["ViT-L-14-336"]
        clip._MODEL_CKPT_PATHS["ViT-L-14-336"] = backbone_path
        try:
            backbone = clip.create_model("ViT-L-14-336", img_size=IMAGE_SIZE, device=device,
                                         pretrained="openai", require_pretrained=True)
        finally:
            clip._MODEL_CKPT_PATHS["ViT-L-14-336"] = old_path
        adapted = adapter.AdaptedCLIP(backbone.eval(), relu=False).to(device).eval().requires_grad_(False)
        for name, path, expected_epoch in (("text", text_path, 5), ("image", image_path, image_epoch)):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["epoch"] != expected_epoch:
                raise ValueError(f"Unexpected AA-CLIP {name} adapter epoch.")
            getattr(adapted, name + "_adapter").load_state_dict(checkpoint[name + "_adapter"], strict=True)
        graph = _AACLIPAuthorScoreGraph(adapted, forward.calculate_similarity_map)
        for index, category in enumerate(MVTec_CLASSES):
            embedding = forward.get_adapted_single_class_text_embedding(adapted, "MVTec", category, device)
            graph.text_embeddings[index].copy_(embedding)
        if not torch.isfinite(graph.text_embeddings).all() or not graph.text_embeddings.any():
            raise ValueError("Invalid frozen author MVTec prompt embeddings.")
    return {f"author_score.{name}": tensor.cpu() for name, tensor in graph.state_dict().items()}
