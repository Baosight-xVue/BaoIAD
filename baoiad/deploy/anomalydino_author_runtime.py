"""Author AnomalyDINO inference from an already sealed support bank."""
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
from mmengine.dist import get_world_size
from mmengine.model import BaseModel
import numpy as np
from PIL import Image
import torch

from baoiad.registry import MODELS, TRANSFORMS
from baoiad.structures import ADDataSample


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed AnomalyDINO artifact: {path}")
    return Path(path)


def author_module(root, name):
    path = root / "src" / (name + ".py")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("src." + name)
    checked(module.__file__, digest(path))
    return module


def restored_rng(receipt):
    rows, dimensions = receipt["bank_shape"]
    view_rows = receipt["view_row_counts"]
    if (receipt["view_order_degrees"] != list(range(0, 360, 45)) or len(view_rows) != 8
            or rows != sum(view_rows) or any(n < dimensions for n in view_rows)):
        raise ValueError("Unexpected AnomalyDINO original support PCA dimensions.")
    # sklearn 1.6.1 randomized PCA draws its only random matrix with shape
    # (input width, components + default oversampling). Preserve the legacy
    # global MT19937 stream after the support mask and plot PCA of each view.
    rng = np.random.RandomState(0)
    for _ in view_rows:
        rng.normal(size=(dimensions, 11))
        rng.normal(size=(dimensions, 13))
    return rng.get_state()


class AnomalyDINOTokenGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.get_intermediate_layers(image)[0].squeeze()


@TRANSFORMS.register_module()
class AnomalyDINOAuthorInput:
    def __call__(self, row):
        if "img" in row or not row.get("img_path") or not row.get("image_sha256"):
            raise ValueError("AnomalyDINO requires a hash-bound original image file.")
        sample = ADDataSample(metainfo={
            key: row[key] for key in ("img_path", "image_sha256", "cls_name", "defect_type",
                                      "gt_mask_path", "mask_sha256") if key in row
        })
        if not row.get("defect_type"):
            raise ValueError("AnomalyDINO requires defect_type to preserve group order.")
        sample.gt_label = int(row["gt_label"])
        return dict(inputs=torch.empty(0, dtype=torch.uint8), data_samples=sample)


@MODELS.register_module()
class AnomalyDINOAuthorDeployDetector(BaseModel):
    """Use the original preprocessing/scoring and reload the exact GPU FAISS bank."""

    requires_full_test_postprocess = True

    def __init__(self, asset_root, category, model_name, bank_receipt_sha256):
        super().__init__()
        root = Path(asset_root).resolve(strict=True)
        self.author_path = root / "author"
        backbones = author_module(self.author_path, "backbones")
        utils = author_module(self.author_path, "utils")
        post = author_module(self.author_path, "post_eval")
        _, _, masks, rotations = utils.get_dataset_info("MVTec", "agnostic")
        if not rotations[category]:
            raise ValueError("The accepted support policy requires all eight author rotations.")
        self.mask = masks[category]
        self.map = utils.dists2map
        self.score = post.mean_top1p
        self.category = category
        self.asset_root = root
        self.receipt = json.loads(checked(root / "receipt.json", bank_receipt_sha256).read_bytes())
        if self.receipt["category"] != category or self.receipt["model"] != model_name:
            raise ValueError("Bank category/backbone mismatch.")
        self.initial_rng = restored_rng(self.receipt)
        self.rng = self.initial_rng
        self.pending = []
        self.defect_counts = {}
        self.index = None
        real_hub_load = torch.hub.load

        def pinned(repo, requested):
            if repo != "facebookresearch/dinov2" or requested != model_name:
                raise ValueError("Attempted a load outside the pinned DINOv2 source.")
            return real_hub_load(str(root / "dinov2"), requested, source="local", pretrained=False)

        with patch.object(torch.hub, "load", side_effect=pinned):
            self.encoder = backbones.get_model(model_name, "cpu", smaller_edge_size=448)
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self.backbone = AnomalyDINOTokenGraph(self.encoder.model)
        self.backbone.eval().requires_grad_(False)

        index_path = checked(root / "bank.faiss", self.receipt["artifacts"]["index"]["sha256"])
        self.bank = np.load(checked(root / "bank.npy", self.receipt["artifacts"]["array"]["sha256"]), allow_pickle=False)
        import faiss
        self.cpu_index = faiss.read_index(str(index_path))
        self._verify_index(self.cpu_index)

    def _verify_index(self, index):
        import faiss
        if (type(index) is not faiss.IndexFlatL2 or index.metric_type != faiss.METRIC_L2
                or (index.ntotal, index.d) != tuple(self.receipt["bank_shape"])
                or (index.ntotal, index.d) != self.bank.shape or self.bank.dtype != np.float32
                or index.reconstruct_n(0, index.ntotal).tobytes() != self.bank.tobytes()):
            raise ValueError("Reloaded author index differs from the sealed float32 vectors.")

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if not strict:
            raise ValueError("AnomalyDINO requires a strict DINOv2 weight load.")
        return self.backbone.model.load_state_dict(state_dict, strict=True, **kwargs)

    def _gpu_index(self, device):
        import faiss
        if device.type != "cuda" or torch.cuda.device_count() != 1:
            raise RuntimeError("AnomalyDINO author graph qualification requires one FAISS GPU.")
        if self.index is None:
            self.resources = faiss.StandardGpuResources()
            config = faiss.GpuIndexFlatConfig()
            config.device = device.index or 0
            config.useFloat16 = False
            self.index = faiss.GpuIndexFlatL2(self.resources, self.cpu_index.d, config)
            self.index.copyFrom(self.cpu_index)
            if type(self.index) is not faiss.GpuIndexFlatL2 or self.index.getDevice() != (device.index or 0):
                raise RuntimeError("A different FAISS GPU index was installed.")
            audited = faiss.IndexFlatL2(self.cpu_index.d)
            self.index.copyTo(audited)
            self._verify_index(audited)
        return self.index

    @torch.inference_mode()
    def forward(self, inputs, data_samples=None, mode="predict"):
        if mode != "predict" or self.training or get_world_size() != 1 or len(data_samples or []) != 1:
            raise ValueError("AnomalyDINO requires author eval, one process and batch1.")
        sample, = data_samples
        if sample.cls_name != self.category:
            raise ValueError("Category identity differs from the fitted bank.")
        path = checked(sample.img_path, sample.image_sha256)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode {path}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x, grid = self.encoder.prepare_image(rgb)
        if tuple(x.shape) != (3, 448, 448) or tuple(grid) != (32, 32):
            raise ValueError(f"Input shape outside the frozen fixed graph: {path}")
        device = self._device_anchor.device
        index = self._gpu_index(device)
        features = self.backbone(x.unsqueeze(0).to(device)).cpu().numpy()
        caller_rng = np.random.get_state()
        np.random.set_state(self.rng)
        try:
            keep = np.ones(len(features), dtype=bool)
            if self.mask:
                keep = self.encoder.compute_background_mask(features, grid, threshold=10, masking_type=True)
            position = self.defect_counts.get(sample.defect_type, 0)
            if position < 3:
                self.encoder.get_embedding_visualization(features, grid, keep)
            self.defect_counts[sample.defect_type] = position + 1
            self.rng = np.random.get_state()
        finally:
            np.random.set_state(caller_rng)
        query = features[keep]
        import faiss
        faiss.normalize_L2(query)
        distances, _ = index.search(query, 1)
        patch_distances = np.zeros_like(keep, dtype=float)
        patch_distances[keep] = (distances / 2).reshape(-1)
        patch_distances = patch_distances.reshape(grid)
        pred_map = self.map(patch_distances, rgb.shape)
        sample.pred_score = float(self.score(patch_distances.ravel()))
        sample.pred_anomaly_map = torch.from_numpy(pred_map).unsqueeze(0)
        sample.pred_patch_distances = torch.from_numpy(patch_distances)
        sample.pred_author_input = x
        if getattr(sample, "gt_mask_path", None):
            with Image.open(checked(sample.gt_mask_path, sample.mask_sha256)) as mask:
                sample.gt_mask = torch.from_numpy(np.array(mask))
        self.pending.append(sample)
        return [sample]

    def score_all(self):
        predictions, self.pending = self.pending, []
        self.rng = self.initial_rng
        self.defect_counts.clear()
        return predictions
