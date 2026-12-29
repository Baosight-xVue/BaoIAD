"""Deploy the frozen AnomalyCLIP epoch-15 release with author DPAM scoring."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import RLock

from mmengine.model import BaseModel
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import transforms as T

from baoiad.deploy.bundle import file_sha256
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS


AUTHOR_COMMIT = "3911738c0867544f545a076ad78f3f11d9ecbfdf"
SOURCE_MANIFEST_SHA = "762a4ae85c4a11b4d4050261d17cbba4584662ab5843ab294bdbd0ce731d6ec1"
PROMPT_SHA = "94ce202da3e6486a864b904fdfed5057de75846c5834e446fd1d2fe7f97acb44"
BACKBONE_SHA = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
PROTOCOL = dict(image_size=518, features_list=[24], dpam=20, sigma=4)
_PROMPT_DESIGN = dict(Prompt_length=12, learnabel_text_embedding_depth=9, learnabel_text_embedding_length=4)
MVTec_CLASSES = (
    "carpet", "bottle", "hazelnut", "leather", "cable", "capsule", "grid", "pill",
    "transistor", "metal_nut", "screw", "toothbrush", "zipper", "tile", "wood",
)
_SOURCE_LOCK = RLock()
_IMPORTED_SOURCE: Path | None = None


def check_file(path: Path, expected: str) -> Path:
    if file_sha256(path) != expected:
        raise ValueError(f"AnomalyCLIP release identity differs at {path}.")
    return path


def source_entries(root: Path) -> dict:
    from baoiad.deploy.source_manifest import check_manifest
    manifest = check_manifest(root / "source-manifest.json", SOURCE_MANIFEST_SHA)
    if manifest["commit"] != AUTHOR_COMMIT or manifest["files"][manifest["prompt"]]["sha256"] != PROMPT_SHA:
        raise ValueError("The AnomalyCLIP source/prompt manifest differs from the release.")
    return {name: ref for name, ref in manifest["files"].items() if name != manifest["prompt"]}


@contextmanager
def author_source(root: Path):
    global _IMPORTED_SOURCE
    root = root.resolve(strict=True)
    for name, ref in source_entries(root).items():
        check_file(root / name, ref["sha256"])
    with _SOURCE_LOCK:
        primary = _IMPORTED_SOURCE or root
        for name, module in tuple(sys.modules.items()):
            if name == "AnomalyCLIP_lib" or name.startswith("AnomalyCLIP_lib."):
                file = getattr(module, "__file__", None)
                if not file or not Path(file).resolve().is_relative_to(primary / "AnomalyCLIP_lib"):
                    raise RuntimeError(f"Conflicting AnomalyCLIP author module: {name}")
        sys.path.insert(0, str(primary))
        try:
            lib = import_module("AnomalyCLIP_lib")
            implementation = import_module("AnomalyCLIP_lib.AnomalyCLIP")
            if Path(implementation.__file__).resolve().parent != primary / "AnomalyCLIP_lib":
                raise RuntimeError("AnomalyCLIP imports escaped the frozen author directory.")
            _IMPORTED_SOURCE = primary
            yield lib, implementation
        finally:
            sys.path.pop(0)


@TRANSFORMS.register_module()
class AnomalyCLIPAuthorInput:
    """PIL bicubic RGB and thresholded bilinear masks from author test.py."""

    def __init__(self) -> None:
        size = PROTOCOL["image_size"]
        self.image = T.Compose([
            T.Resize((size, size), T.InterpolationMode.BICUBIC, antialias=None),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.mask = T.Compose([T.Resize((size, size)), T.CenterCrop(size), T.ToTensor()])

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as image:
            row["img"] = self.image(image.convert("RGB"))
        expected = row.get("normalized_input_sha256")
        if expected and sha256(row["img"].contiguous().numpy().tobytes()).hexdigest() != expected:
            raise ValueError(f"AnomalyCLIP archived normalized input differs: {row['img_path']}")
        if row.get("gt_mask_path"):
            with Image.open(row["gt_mask_path"]) as image:
                mask = (np.asarray(image.convert("L")) > 0).astype(np.uint8) * 255
                row["gt_mask"] = (self.mask(Image.fromarray(mask)) > 0.5).float()
        elif "gt_mask" not in row:
            size = PROTOCOL["image_size"]
            row["gt_mask"] = torch.zeros((1, size, size), dtype=torch.float32)
        return row


class _AnomalyCLIPAuthorGraph(nn.Module):
    def __init__(self, visual: nn.Module, lib) -> None:
        super().__init__()
        self.visual = visual
        self.similarity = lib.compute_similarity
        self.similarity_map = lib.get_similarity_map
        self.register_buffer("released_prompt_features", torch.zeros((1, 2, 768)))

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        text = self.released_prompt_features
        features, patches = self.visual(image.type_as(self.visual.conv1.weight), [24], DPAM_layer=20)
        features = features / features.norm(dim=-1, keepdim=True)
        score = ((features @ text.permute(0, 2, 1)) / 0.07).softmax(-1)[:, 0, 1]
        patch = patches[0]
        patch = patch / patch.norm(dim=-1, keepdim=True)
        similarity, _ = self.similarity(patch, text[0])
        similarity_map = self.similarity_map(similarity[:, 1:, :], 518)
        anomaly = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
        return score, torch.stack([anomaly]).sum(dim=0)


@MODELS.register_module()
class AnomalyCLIPAuthorDeployDetector(BaseModel):
    """Restore DPAM visual weights and the released object-agnostic text prompt."""

    def __init__(self, reference_source: str, data_preprocessor: dict | None = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        with author_source(Path(reference_source)) as (lib, implementation):
            with torch.device("meta"):
                visual = implementation.VisionTransformer(518, 14, 1024, 24, 16, 768)
                visual.DAPM_replace(DPAM_layer=20)
            self.author_graph = _AnomalyCLIPAuthorGraph(visual, lib)
            self.author_graph.to_empty(device="cpu").requires_grad_(False)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training:
            raise ValueError("AnomalyCLIP deploy only supports evaluation prediction.")
        images = inputs if isinstance(inputs, Tensor) else torch.stack(inputs)
        if images.shape != (1, 3, 518, 518) or images.dtype != torch.float32:
            raise ValueError("The released AnomalyCLIP protocol requires batch-one 518 × 518 fp32 input.")
        scores, maps = self.author_graph(images)
        # SciPy's reflected boundary handling and float32 accumulation remain on the host.
        maps = torch.stack([torch.from_numpy(gaussian_filter(item, sigma=4)) for item in maps.detach().cpu()])
        return build_predict_results(data_samples, img_scores=scores, score_maps=maps)


def pack_released_state(
    source: Path, backbone_path: Path, prompt_path: Path, device: torch.device,
) -> dict[str, Tensor]:
    """Freeze the actual author visual and prompt computation into a deploy checkpoint."""
    check_file(backbone_path, BACKBONE_SHA)
    check_file(prompt_path, PROMPT_SHA)
    with author_source(source) as (lib, _):
        spec = spec_from_file_location("_bao_anomalyclip_author_prompt", source / "prompt_ensemble.py")
        prompt = module_from_spec(spec)
        spec.loader.exec_module(prompt)
        model, _ = lib.load(str(backbone_path), device=device, design_details=_PROMPT_DESIGN)
        model.eval()
        learner = prompt.AnomalyCLIP_PromptLearner(model.to("cpu"), _PROMPT_DESIGN)
        checkpoint = torch.load(prompt_path, map_location="cpu", weights_only=True)
        learner.load_state_dict(checkpoint["prompt_learner"], strict=True)
        learner.to(device)
        model.to(device)
        model.visual.DAPM_replace(DPAM_layer=20)
        with torch.enable_grad():
            prompts, tokens, compounds = learner(cls_id=None)
            text = model.encode_text_learn(prompts, tokens, compounds).float()
            text = torch.stack(torch.chunk(text, chunks=2, dim=0), dim=1)
            text = (text / text.norm(dim=-1, keepdim=True)).detach().cpu()
        if text.shape != (1, 2, 768) or not torch.isfinite(text).all():
            raise ValueError("Unexpected AnomalyCLIP released prompt feature tensor.")
        with torch.no_grad():
            position = model.visual.positional_embedding
            side = int((position.shape[0] - 1) ** 0.5)
            new_side = 518 // 14
            patch_pos = position[1:].reshape(-1, side, side, position.shape[-1]).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(patch_pos, (new_side, new_side), mode="bilinear")
            patch_pos = patch_pos.reshape(-1, position.shape[-1], new_side * new_side).transpose(1, 2)
            position.data = torch.cat([position[:1], patch_pos[0]], dim=0)
        graph = _AnomalyCLIPAuthorGraph(model.visual, lib)
        graph.released_prompt_features.copy_(text)
    return {f"author_graph.{name}": tensor.detach().cpu() for name, tensor in graph.state_dict().items()}
