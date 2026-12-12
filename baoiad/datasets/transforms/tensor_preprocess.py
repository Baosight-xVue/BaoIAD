"""Tensor resize and normalization for Anomalib-compatible image inputs."""
import torch
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2

from baoiad.registry import TRANSFORMS


@TRANSFORMS.register_module()
class TensorResizeNormalizeAD:
    """Resize float RGB tensors with torchvision v2 and preserve binary masks."""

    def __init__(self, size, mean, std, interpolation='bilinear'):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.resize = v2.Resize(self.size, interpolation=InterpolationMode(interpolation),
                                antialias=True)
        self.normalize = v2.Normalize(mean, std)

    def __call__(self, row):
        image = v2.functional.to_dtype(v2.functional.to_image(row['img'].copy()),
                                        torch.float32, scale=True)
        row['img'] = self.normalize(self.resize(image)).as_subclass(torch.Tensor)
        if 'gt_mask' in row:
            mask = tv_tensors.Mask(torch.from_numpy(row['gt_mask']))
            row['gt_mask'] = self.resize(mask).as_subclass(torch.Tensor)
        row['img_shape'] = self.size
        return row
