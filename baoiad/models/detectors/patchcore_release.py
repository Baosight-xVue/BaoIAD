"""Inference using the released Amazon PatchCore WR50-224 FAISS bank."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from baoiad.models.base_ad_model import BaseADModel
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS


@torch.no_grad()
def amazon_coreset_indices(features: torch.Tensor, device: torch.device) -> np.ndarray:
    """Sample the original 10% WR50-224 coreset using the caller's seed streams."""
    count = len(features) // 10
    if count == 0:
        raise ValueError('Amazon PatchCore fitting requires at least 10 patch vectors.')
    projected = features.to(device)
    if features.shape[1] != 128:
        mapper = torch.nn.Linear(features.shape[1], 128, bias=False).to(device)
        projected = mapper(projected)

    squared_rows = projected.unsqueeze(1).bmm(projected.unsqueeze(2)).reshape(-1, 1)

    def distances(anchors):
        squared_anchors = anchors.unsqueeze(1).bmm(anchors.unsqueeze(2)).reshape(1, -1)
        return (-2 * projected.mm(anchors.T) + squared_rows + squared_anchors).clamp_min(0).sqrt()

    starting_points = np.random.choice(len(features), min(10, len(features)), replace=False).tolist()
    closest = distances(projected[starting_points]).mean(dim=-1).reshape(-1, 1)
    selected = []
    for _ in range(count):
        index = int(closest.argmax())
        selected.append(index)
        closest = torch.minimum(closest, distances(projected[index:index + 1]))
    return np.asarray(selected, dtype=np.int64)


@MODELS.register_module()
class PatchCoreReleaseDetector(BaseADModel):
    """Reproduce the IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1 scoring recipe."""

    def __init__(self, index_path, category, faiss_threads=1, data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if not category:
            raise ValueError('Set the PatchCore release category.')
        import faiss

        self.category = category
        self.faiss_threads = faiss_threads
        self._cpu_index = faiss.read_index(str(index_path)) if index_path else None
        if index_path and (not isinstance(self._cpu_index, faiss.IndexFlat)
                or self._cpu_index.metric_type != faiss.METRIC_L2
                or self._cpu_index.d != 1024 or self._cpu_index.ntotal == 0):
            raise ValueError('Expected a nonempty 1024-dimensional flat L2 PatchCore index.')
        self._gpu_indices = {}
        self.encoder = MODELS.build(dict(
            type='RawBackbone', backbone_name='wide_resnet50_2', pretrained=True, frozen=True,
        ))
        self.register_buffer('_release_backbone_initialized', torch.tensor(False))

    def _index_for(self, device):
        import faiss

        if self._cpu_index is None:
            raise RuntimeError('Set model.index_path to a PatchCore FAISS index before scoring.')
        faiss.omp_set_num_threads(self.faiss_threads)
        if device.type == 'cpu':
            return self._cpu_index
        if device.type != 'cuda' or not hasattr(faiss, 'index_cpu_to_gpu'):
            raise RuntimeError('PatchCore CUDA release scoring requires GPU-enabled FAISS.')
        device_id = device.index
        if device_id not in self._gpu_indices:
            resources = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(resources, device_id, self._cpu_index, faiss.GpuClonerOptions())
            self._gpu_indices[device_id] = (resources, index)
        return self._gpu_indices[device_id][1]

    @torch.no_grad()
    def extract_release_features(self, images):
        if not self._release_backbone_initialized:
            # Amazon's shape probe runs an all-ones input in training mode
            # before eval(), updating BatchNorm up to and including layer3.
            for module in (self.encoder.bn1, self.encoder.layer1, self.encoder.layer2, self.encoder.layer3):
                module.train()
            self._encoder_layers(images.new_ones((1, 3, 224, 224)))
            self._release_backbone_initialized.fill_(True)
        self.encoder.eval()
        return self._encoder_layers(images)

    def _encoder_layers(self, images):
        encoder = self.encoder
        stem = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(images))))
        layer2 = encoder.layer2(encoder.layer1(stem))
        return layer2, encoder.layer3(layer2)

    @staticmethod
    def embed_layers(features):
        """Align patch grids and mean-pool each layer before the final projection."""
        target = features[0].shape[-2:]
        projected = []
        for feature in features:
            batch, channels, height, width = feature.shape
            patches = F.unfold(feature, kernel_size=3, padding=1)
            if (height, width) != target:
                patches = F.interpolate(
                    patches.reshape(batch * channels * 9, 1, height, width),
                    size=target, mode='bilinear', align_corners=False,
                ).reshape(batch, channels * 9, -1)
            patches = patches.transpose(1, 2).reshape(-1, 1, channels * 9)
            projected.append(F.adaptive_avg_pool1d(patches, 1024).squeeze(1))
        combined = torch.stack(projected, dim=1).reshape(len(projected[0]), 1, -1)
        return F.adaptive_avg_pool1d(combined, 1024).squeeze(1), target

    @torch.no_grad()
    def fit_normal_index(self, dataloader):
        """Fit one category from ordered normal inputs using the Amazon recipe."""
        import faiss

        if self._cpu_index is not None:
            raise RuntimeError('Create a fresh PatchCore model to fit a new index.')
        patches = []
        for batch in dataloader:
            processed = self.data_preprocessor(batch, training=False)
            if any(sample.gt_label != 0 or sample.cls_name != self.category
                   for sample in processed['data_samples']):
                raise ValueError('PatchCore fitting expects only normals from the configured category.')
            features, _ = self.embed_layers(self.extract_release_features(processed['inputs']))
            patches.append(features.cpu())
        if not patches:
            raise ValueError('No normal training images were found for PatchCore fitting.')
        features = torch.cat(patches)
        selection = amazon_coreset_indices(features, self.data_preprocessor.device)
        index = faiss.IndexFlatL2(features.shape[1])
        index.add(np.ascontiguousarray(features.numpy()[selection]))
        self._cpu_index = index
        return len(features), index

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict':
            raise ValueError('The PatchCore release index is configured for prediction.')
        if isinstance(inputs, (list, tuple)):
            inputs = torch.stack(inputs)
        if inputs.ndim != 4 or inputs.shape[1:] != (3, 224, 224):
            raise ValueError('PatchCore release scoring expects 224×224 RGB inputs.')
        if data_samples and any(sample.cls_name != self.category for sample in data_samples):
            raise ValueError(f'PatchCore release index is for category {self.category!r}.')

        index = self._index_for(inputs.device)
        embeddings, grid = self.embed_layers(self.extract_release_features(inputs))
        matrix = np.ascontiguousarray(embeddings.detach().cpu().numpy(), dtype=np.float32)
        distances, _ = index.search(matrix, 1)
        patch_scores = torch.from_numpy(distances).reshape(inputs.shape[0], 1, *grid)
        image_scores = patch_scores.flatten(1).amax(dim=1)
        maps = F.interpolate(patch_scores.to(inputs.device), size=(224, 224),
                             mode='bilinear', align_corners=False).squeeze(1).cpu().numpy()
        masks = [gaussian_filter(anomaly_map, sigma=4) for anomaly_map in maps]
        return build_predict_results(data_samples, image_scores, masks)
