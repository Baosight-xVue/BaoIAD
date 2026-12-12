"""CFA inference under the fixed WRN50-2 author evaluation protocol."""

from PIL import Image
from mmengine.dist import get_world_size
from mmengine.model import BaseModel
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.models.resnet import Bottleneck, ResNet

from baoiad.checkpoint import load_checkpoint
from baoiad.models.detectors.cfa import CoordConv2d
from baoiad.registry import MODELS, TRANSFORMS


@TRANSFORMS.register_module()
class CFAAuthorInput:
    """Resize the short edge to 256 and center crop the image and mask to 224."""

    def __init__(self):
        self.image_transform = T.Compose([
            T.Resize(256, T.InterpolationMode.LANCZOS),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.Compose([
            T.Resize(256, T.InterpolationMode.NEAREST),
            T.CenterCrop(224),
            T.ToTensor(),
        ])

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['ori_shape'] = (image.height, image.width)
            row['img'] = self.image_transform(image.convert('RGB'))
        if row['gt_label']:
            with Image.open(row['gt_mask_path']) as mask:
                row['gt_mask'] = self.mask_transform(mask)
        else:
            row['gt_mask'] = torch.zeros(1, 224, 224)
        row['img_shape'] = (224, 224)
        return row


class _CFAAuthorBottleneck(Bottleneck):
    """Apply the author ReLU before the residual split."""

    def forward(self, inputs):
        x = F.relu(inputs)
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return out + identity


@MODELS.register_module()
class CFAAuthorDetector(BaseModel):
    """Restore the author centroid and descriptor, then score one category."""

    requires_full_test_postprocess = True

    def __init__(self, category, task_checkpoint):
        super().__init__()
        if not category or not task_checkpoint:
            raise ValueError('Specify a CFA category and its fitted author-layout checkpoint.')
        state = load_checkpoint(task_checkpoint, trusted=False)
        self.backbone = ResNet(_CFAAuthorBottleneck, [3, 4, 6, 3], width_per_group=128)
        self.backbone.fc = None
        self.backbone.load_state_dict(state['model'], strict=True)
        self.backbone.requires_grad_(False)

        descriptor = state['loss_fn']
        centroid = descriptor['C']
        if centroid.shape != (1792, 56 * 56):
            raise ValueError('Expected the author WRN50-2 gamma_c=1, gamma_d=1 centroid.')
        self.register_buffer('centroid', centroid)
        self.descriptor = CoordConv2d(1792, 1792, kernel_size=1)
        self.descriptor.conv.load_state_dict({
            name: descriptor[f'Descriptor.layer.conv.{name}']
            for name in ('weight', 'bias')
        }, strict=True)
        self.category = category
        self._pending = []

    def _descriptor_features(self, inputs):
        features = []
        backbone = self.backbone
        x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(inputs))))
        for layer in (backbone.layer1, backbone.layer2, backbone.layer3):
            x = layer(x)
            features.append(F.avg_pool2d(F.leaky_relu(x), 3, 1, 1))
        first, *remaining = features
        aligned = [first] + [
            F.interpolate(feature, size=first.shape[-2:], mode='bilinear', align_corners=False)
            for feature in remaining
        ]
        return self.descriptor(torch.cat(aligned, dim=1))

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or self.training:
            raise ValueError('CFA author inference requires eval mode.')
        if get_world_size() != 1:
            raise ValueError('CFA author scoring requires the full category in a single process.')
        if not data_samples or any(s.cls_name != self.category for s in data_samples):
            raise ValueError('CFA author inference expects one bound category.')
        if not isinstance(inputs, torch.Tensor):
            inputs = torch.stack(inputs)
        if inputs.shape[-2:] != (224, 224):
            raise ValueError('CFA author inference expects 224 × 224 inputs.')

        target = self._descriptor_features(inputs)
        batch, channels, height, width = target.shape
        flat = target.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        features = flat.square().sum(dim=2, keepdim=True)
        centers = self.centroid.square().sum(dim=0, keepdim=True)
        distance = (features + centers - 2 * (flat @ self.centroid)).sqrt()
        top = distance.topk(3, largest=False).values
        raw = (F.softmin(top, dim=-1)[:, :, 0] * top[:, :, 0]).reshape(batch, 1, height, width)
        self._pending.append((data_samples, raw.cpu().mean(dim=1)))
        return data_samples

    @torch.no_grad()
    def score_all(self):
        pending, self._pending = self._pending, []
        if not pending:
            raise ValueError('CFA needs at least one image before scoring.')
        samples, maps = zip(*pending)
        maps = F.interpolate(torch.cat(maps).unsqueeze(1), size=224, mode='bilinear',
                             align_corners=False).squeeze(1).numpy()
        for index, anomaly_map in enumerate(maps):
            maps[index] = gaussian_filter(anomaly_map, sigma=4)
        minimum, maximum = maps.min(), maps.max()
        maps = (maps - minimum) / (maximum - minimum)
        for sample, anomaly_map in zip((s for batch in samples for s in batch), maps, strict=True):
            sample.pred_score = float(anomaly_map.max())
            sample.pred_anomaly_map = torch.from_numpy(anomaly_map[None])
