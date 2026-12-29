"""Portable AdaCLIP release weights with author HSF and class-level RNG replay."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
import json
import os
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


COMMIT = "b762ac40c3f33c77e7e513e48cb436f059d456da"
SOURCE_SHA = "d0b2ec95b09c6a1d0dfbc408267b76a1b1662f7e02e023b654beff3f7b248c29"
BACKBONE_SHA = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
BPE = "method/bpe_simple_vocab_16e6.txt.gz"
BPE_SHA = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
WEIGHTS = {
    "mvtec": "3deabbbaf1e412cfdfcb42923a500b986f4b9ee96ccbc7a735d89dbc87df44c8",
    "visa": "be51a42c052bd4cf060e54f503a1f5d0b2a3b899bc8dc2e243042f18b215427e",
}
CLASSES = {
    "mvtec": tuple("bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()),
    "visa": tuple("candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum".split()),
}
SIZE = 518
_FITTED = ("text_prompter", "visual_prompter", "patch_token_layer", "cls_token_layer",
           "dynamic_visual_prompt_generator", "dynamic_text_prompt_generator")
_SOURCE_LOCK = RLock()
_RNG_LOCK = RLock()
_IMPORTED_SOURCE: Path | None = None


def require_digest(path: Path, digest: str) -> None:
    if file_sha256(path) != digest:
        raise ValueError(f"AdaCLIP source or release identity changed: {path}")


def source_files(manifest_path: Path) -> dict[str, str]:
    from baoiad.deploy.source_manifest import check_manifest
    source = check_manifest(manifest_path, SOURCE_SHA)
    if source["commit"] != COMMIT:
        raise ValueError("AdaCLIP author source pin changed.")
    return {key: BPE_SHA if key == BPE else value["sha256"] for key, value in source["files"].items()}


@contextmanager
def author_source(root: Path):
    global _IMPORTED_SOURCE
    root = root.resolve(strict=True)
    for name, digest in source_files(root / "source.json").items():
        require_digest(root / name, digest)
    with _SOURCE_LOCK:
        primary = _IMPORTED_SOURCE or root
        for name, mod in tuple(sys.modules.items()):
            if name == "method" or name.startswith("method."):
                location = getattr(mod, "__file__", None)
                if not location or not Path(location).resolve().is_relative_to(primary / "method"):
                    raise RuntimeError(f"Incompatible imported AdaCLIP namespace: {name}")
        sys.path.insert(0, str(primary))
        try:
            custom = import_module("method.custom_clip")
            impl = import_module("method.adaclip")
            if any(Path(mod.__file__).resolve().parent != primary / "method" for mod in (custom, impl)):
                raise RuntimeError("AdaCLIP source import escaped the frozen tree.")
            _IMPORTED_SOURCE = primary
            yield custom, impl
        finally:
            sys.path.pop(0)


@TRANSFORMS.register_module()
class AdaCLIPAuthorInput:
    """Apply the released input and mask transforms."""

    def __init__(self) -> None:
        self.image = T.Compose([T.Resize((SIZE, SIZE), T.InterpolationMode.BICUBIC), T.CenterCrop(SIZE),
                                T.ToTensor(), T.Normalize((0.48145466, 0.4578275, 0.40821073),
                                                          (0.26862954, 0.26130258, 0.27577711))])
        self.mask = T.Compose([T.Resize((SIZE, SIZE)), T.CenterCrop(SIZE), T.ToTensor()])

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as image:
            row["img"] = self.image(image.convert("RGB"))
        expected = row.get("normalized_input_sha256")
        if expected and sha256(row["img"].contiguous().numpy().tobytes()).hexdigest() != expected:
            raise ValueError(f"AdaCLIP historical input tensor differs: {row['img_path']}")
        if row.get("gt_mask_path"):
            with Image.open(row["gt_mask_path"]) as image:
                foreground = (np.asarray(image.convert("L")) > 0).astype(np.uint8) * 255
                row["gt_mask"] = (self.mask(Image.fromarray(foreground)) > .5).float()
        elif "gt_mask" not in row:
            row["gt_mask"] = torch.zeros((1, SIZE, SIZE), dtype=torch.float32)
        return row


def _detector(backbone, author, device):
    return author.AdaCLIP(freeze_clip=backbone.eval(), text_channel=768, visual_channel=1024,
                         prompting_length=5, prompting_depth=4, prompting_branch="VL", prompting_type="SD",
                         use_hsf=True, k_clusters=20, output_layers=[6, 12, 18, 24],
                         device=device, image_size=SIZE)


class _AdaCLIPAuthorExtract(nn.Module):
    def __init__(self, detector: nn.Module, category_count: int) -> None:
        super().__init__()
        self.detector = detector
        self.register_buffer("normal_tokens", torch.zeros(category_count, 28, 77, dtype=torch.int32))
        self.register_buffer("anomaly_tokens", torch.zeros(category_count, 20, 77, dtype=torch.int32))

    def _encode_prompt_group(self, tokens: Tensor) -> Tensor:
        embeddings = self.detector.encode_text(tokens)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        mean = embeddings.mean(dim=0)
        return mean / mean.norm()

    def forward(self, packed: Tensor) -> tuple[Tensor, list[Tensor], Tensor]:
        category_index = packed[0, 0, SIZE, :1].long()
        image = packed[:, :, :SIZE, :].contiguous()
        self.detector.attn_mask = self.detector.freeze_clip.attn_mask
        with torch.autocast(device_type="cuda", enabled=image.is_cuda):
            self.detector.generate_and_set_dynamic_promtps(image)
            cls_tokens, patch_tokens, _ = self.detector.encode_image(image)
            normal = self._encode_prompt_group(self.normal_tokens.index_select(0, category_index).squeeze(0))
            anomaly = self._encode_prompt_group(self.anomaly_tokens.index_select(0, category_index).squeeze(0))
            text = F.normalize(torch.stack([torch.stack([normal, anomaly], dim=1)], dim=0), dim=1)
            cls_tokens, patch_tokens = self.detector.proj_visual_tokens(cls_tokens, patch_tokens)
        return cls_tokens, patch_tokens, text


def _rng_state(value: dict) -> tuple:
    keys = np.asarray(value["keys"], dtype=np.uint32)
    if value["name"] != "MT19937" or keys.shape != (624,) or not 0 <= value["pos"] <= 624:
        raise ValueError("Invalid AdaCLIP historical RNG snapshot.")
    return (value["name"], keys, value["pos"], value["gauss"], value["cached"])


def _rng_equal(a, b) -> bool:
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


@MODELS.register_module()
class AdaCLIPAuthorDeployDetector(BaseModel):
    """Swap only tensor extraction. Keep the original HSF and Gaussian host scoring."""

    def __init__(self, reference_source: str, historical_rng: str | None = None, dataset: str = "mvtec",
                 data_preprocessor: dict | None = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        self.category_order = CLASSES[dataset]
        self.dataset = dataset
        self.snapshots = {}
        if historical_rng is not None:
            snapshots = json.loads(Path(historical_rng).read_bytes())
            if snapshots["dataset"] != dataset or tuple(snapshots["cases"]) != self.category_order:
                raise ValueError("AdaCLIP RNG states do not match the selected dataset.")
            self.snapshots = snapshots["cases"]
        with author_source(Path(reference_source)) as (clip, author):
            model_cfg = clip.get_model_config("ViT-L-14-336")
            model_cfg["vision_cfg"]["image_size"] = SIZE
            with torch.device("meta"):
                detector = _detector(clip.CLIP(**model_cfg, cast_dtype=clip.get_cast_dtype("fp32")), author, "cpu")
                self.author_graph = _AdaCLIPAuthorExtract(detector, len(self.category_order))
            self.author_graph.to_empty(device="cpu").requires_grad_(False)
        self.author_graph.detector.freeze_clip.attn_mask = torch.full((77, 77), -torch.inf).triu_(1)
        # Preserve detector access even when the graph component is replaced by a backend.
        self._host_score = detector.visual_text_similarity
        self._random = np.random.RandomState(111).get_state()
        self._seen = 0
        self._replay = None
        if category := os.environ.get("BAOIAD_ADACLIP_REPLAY_CATEGORY"):
            self.set_replay(category)

    def set_replay(self, category: str) -> None:
        if category not in self.snapshots:
            raise ValueError("Provide an RNG state for the requested AdaCLIP category.")
        self._replay = category
        self._random = _rng_state(self.snapshots[category]["before"])
        self._seen = 0

    def replay_complete(self) -> bool:
        return self._replay is not None and self._seen == self.snapshots[self._replay]["samples"]

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training or not data_samples or len(data_samples) != 1:
            raise ValueError("AdaCLIP requires author batch-one prediction and category metadata.")
        image = inputs if isinstance(inputs, Tensor) else torch.stack(inputs)
        category = data_samples[0].cls_name
        if category not in self.category_order or image.shape != (1, 3, SIZE, SIZE) or image.dtype != torch.float32:
            raise ValueError("AdaCLIP expects a declared class and one float32 RGB image at 518 × 518.")
        if self._replay is not None and (category != self._replay or self.replay_complete()):
            raise ValueError("AdaCLIP frozen category replay received an undeclared or extra row.")
        marker = image.new_full((1, 3, 1, SIZE), self.category_order.index(category))
        with torch.autocast(device_type="cuda", enabled=image.is_cuda):
            cls, patches, text = self.author_graph(torch.cat((image, marker), dim=2))
            with _RNG_LOCK:
                ambient = np.random.get_state()
                np.random.set_state(self._random)
                try:
                    anomaly_map, score = self._host_score(cls, patches, text, True)
                    self._random = np.random.get_state()
                finally:
                    np.random.set_state(ambient)
        self._seen += 1
        if self.replay_complete() and not _rng_equal(self._random, _rng_state(self.snapshots[category]["after"])):
            raise ValueError(f"AdaCLIP KMeans historical RNG consumption differs for {category}.")
        anomaly_map = torch.from_numpy(gaussian_filter(anomaly_map.detach().cpu().numpy()[0, 0], sigma=4))
        return build_predict_results(data_samples, img_scores=score, score_maps=anomaly_map[None])


@torch.no_grad()
def pack_released_state(source: Path, backbone_path: Path, prompt_path: Path, dataset: str) -> dict[str, Tensor]:
    """Materialize author backbone and fitted projections/prompts without training."""
    require_digest(backbone_path, BACKBONE_SHA)
    require_digest(prompt_path, WEIGHTS[dataset])
    with author_source(source) as (clip, author):
        if backbone_path.name != "ViT-L-14-336px.pt":
            raise ValueError("Keep the original OpenAI cache filename during AdaCLIP packing.")
        backbone, _, _ = clip.create_model_and_transforms(
            "ViT-L-14-336", SIZE, pretrained="openai", cache_dir=str(backbone_path.parent))
        detector = _detector(backbone, author, "cpu")
        raw = torch.load(prompt_path, weights_only=True, map_location="cpu")
        expected = {f"clip_model.{key}" for key in detector.state_dict()
                    if key.partition(".")[0] in _FITTED}
        if set(raw) != expected or len(raw) != 38:
            raise ValueError("AdaCLIP fitted release slots differ from the accepted 38 keys.")
        state = detector.state_dict()
        state.update({key.removeprefix("clip_model."): value for key, value in raw.items()})
        detector.load_state_dict(state, strict=True)
        graph = _AdaCLIPAuthorExtract(detector, len(CLASSES[dataset])).eval().requires_grad_(False)
        layer = detector.text_embedding_layer
        for index, category in enumerate(CLASSES[dataset]):
            for patterns, table in zip(layer.prompt_state, (graph.normal_tokens, graph.anomaly_tokens), strict=True):
                texts = [template.format(pattern.format(category.replace("-", " ")))
                         for pattern in patterns for template in layer.prompt_templates]
                table[index].copy_(layer.tokenize(texts, context_length=77))
    return {f"author_graph.{key}": tensor.detach().cpu() for key, tensor in graph.state_dict().items()}
