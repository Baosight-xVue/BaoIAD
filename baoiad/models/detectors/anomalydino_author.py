"""Author AnomalyDINO evaluation for MVTec AD, 1-shot and agnostic."""

from importlib import import_module
from pathlib import Path
import sys

import cv2
from mmengine.dist import get_world_size
from mmengine.model import BaseModel
import numpy as np
import torch
from torchvision import transforms as T

from baoiad.checkpoint import load_checkpoint
from baoiad.datasets.mvtec_ad import MVTecADDataset
from baoiad.registry import DATASETS, MODELS


def _author_module(source_root, name):
    root = Path(source_root).resolve()
    if not (root / 'src/backbones.py').is_file():
        raise FileNotFoundError(f'AnomalyDINO author checkout is missing at {root}.')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = import_module(f'src.{name}')
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ImportError(f'AnomalyDINO loaded a different src.{name} package.')
    return module


@DATASETS.register_module()
class AnomalyDINOAuthorDataset(MVTecADDataset):
    """Keep the author's defect-group order for stateful PCA inference."""

    def __init__(self, author_source, **kwargs):
        self.author_source = author_source
        super().__init__(**kwargs)

    def load_data_list(self):
        rows = super().load_data_list()
        if self.split != 'test':
            return rows
        if len(self.cls_names) != 1:
            raise ValueError('AnomalyDINO author inference requires one MVTec category.')
        _, defect_types, _, _ = _author_module(self.author_source, 'utils').get_dataset_info(
            'MVTec', 'agnostic',
        )
        category, = self.cls_names
        defects = [*defect_types[category], 'good']
        order = {defect: index for index, defect in enumerate(set(defects))}
        return sorted(rows, key=lambda row: (order[row['defect_type']], row['img_path']))


@MODELS.register_module()
class AnomalyDINOAuthorDetector(BaseModel):
    """Bind a released DINOv2 encoder and fit the original normalized FAISS bank."""

    def __init__(self, author_source, backbone_source, backbone_weights,
                 model_name='dinov2_vits14', faiss_on_cpu=False, few_shot_seed=0,
                 save_examples=True):
        super().__init__()
        if model_name not in {'dinov2_vits14', 'dinov2_vitb14'}:
            raise ValueError(f'Unsupported author backbone: {model_name}')
        import faiss

        backbones = _author_module(author_source, 'backbones')
        utils = _author_module(author_source, 'utils')
        scores = _author_module(author_source, 'post_eval')
        self._augment = utils.augment_image
        self._map = utils.dists2map
        self._score = scores.mean_top1p
        _, _, self._masking, self._rotations = utils.get_dataset_info('MVTec', 'agnostic')
        self._faiss = faiss
        self.faiss_on_cpu = faiss_on_cpu
        self.few_shot_seed = few_shot_seed
        self.save_examples = save_examples

        class LocalEncoder(backbones.DINOv2Wrapper):
            def load_model(self):
                model = torch.hub.load(backbone_source, model_name, source='local', pretrained=False)
                model.load_state_dict(load_checkpoint(backbone_weights, trusted=False), strict=True)
                self.transform = T.Compose([
                    T.Resize(448, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                    T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                ])
                return model.eval().requires_grad_(False)

        self.encoder = LocalEncoder(model_name, 'cpu', smaller_edge_size=448)
        self.backbone = self.encoder.model
        self._index = None
        self._category_path = None
        self._defect_counts = {}

    def _fit_support(self, category_path, device):
        supports = sorted((category_path / 'train/good').iterdir())
        if not 0 <= self.few_shot_seed < len(supports):
            raise ValueError('The 1-shot seed does not identify an available normal training image.')
        path = supports[self.few_shot_seed]
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f'Cannot decode the AnomalyDINO support image {path}.')
        image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        bank = []
        for view in self._augment(image) if self._rotations[category_path.name] else [image]:
            x, grid = self.encoder.prepare_image(view)
            features = self.encoder.extract_features(x)
            keep = self.encoder.compute_background_mask(features, grid, threshold=10, masking_type=False)
            bank.append(features[keep])
            if self.save_examples:
                self.encoder.get_embedding_visualization(features, grid, keep)
        bank = np.concatenate(bank).astype(np.float32)
        self._faiss.normalize_L2(bank)
        if self.faiss_on_cpu:
            self._index = self._faiss.IndexFlatL2(bank.shape[1])
        else:
            if device.type != 'cuda':
                raise ValueError('Use faiss_on_cpu=True for AnomalyDINO CPU evaluation.')
            self._faiss_resources = self._faiss.StandardGpuResources()
            config = self._faiss.GpuIndexFlatConfig()
            config.device = device.index or 0
            self._index = self._faiss.GpuIndexFlatL2(self._faiss_resources, bank.shape[1], config)
        self._index.add(bank)
        self._category_path = category_path

    @torch.inference_mode()
    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or self.training or get_world_size() != 1:
            raise ValueError('AnomalyDINO author inference requires single-process eval mode.')
        if len(inputs) != 1 or not data_samples or len(data_samples) != 1:
            raise ValueError('AnomalyDINO author evaluation processes one query image per batch.')
        sample, = data_samples
        image, = inputs
        path = Path(sample.img_path).absolute()
        category_path = path.parents[2]
        if category_path.name != sample.cls_name:
            raise ValueError('AnomalyDINO category and image path disagree.')
        device = next(self.backbone.parameters()).device
        self.encoder.device = device
        if self._index is None:
            self._fit_support(category_path, device)
        elif self._category_path != category_path:
            raise ValueError('AnomalyDINO author evaluation expects a single bound category.')

        rgb = image.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        x, grid = self.encoder.prepare_image(rgb)
        features = self.encoder.extract_features(x)
        keep = np.ones(len(features), dtype=bool)
        if self._masking[sample.cls_name]:
            keep = self.encoder.compute_background_mask(features, grid, threshold=10, masking_type=True)
        defect = path.parent.name
        position = self._defect_counts.get(defect, 0)
        if self.save_examples and position < 3:
            self.encoder.get_embedding_visualization(features, grid, keep)
        self._defect_counts[defect] = position + 1

        query = features[keep]
        self._faiss.normalize_L2(query)
        distances, _ = self._index.search(query, 1)
        patch = np.zeros_like(keep, dtype=float)
        patch[keep] = (distances / 2).reshape(-1)
        patch = patch.reshape(grid)
        sample.pred_score = float(self._score(patch.ravel()))
        sample.pred_anomaly_map = torch.from_numpy(self._map(patch, rgb.shape)).unsqueeze(0)
        sample.pred_patch_distances = torch.from_numpy(patch)
        return [sample]
