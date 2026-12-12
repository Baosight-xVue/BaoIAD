"""RD4AD's original MVTec input and ground-truth preprocessing."""

from PIL import Image
import torch
from torchvision import transforms as T

from baoiad.registry import TRANSFORMS


@TRANSFORMS.register_module()
class RD4ADInput:
    """Use PIL bilinear resize and threshold the transformed mask at 0.5."""

    def __init__(self):
        resize = T.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR)
        crop = T.CenterCrop(256)
        self.image_transform = T.Compose([
            resize, T.ToTensor(), crop,
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.Compose([resize, crop, T.ToTensor()])

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['ori_shape'] = (image.height, image.width)
            row['img'] = self.image_transform(image.convert('RGB'))
        mask_path = row.get('gt_mask_path')
        if mask_path:
            with Image.open(mask_path) as mask:
                gt = (self.mask_transform(mask) > 0.5).float()[0]
        else:
            gt = torch.zeros((256, 256))
        row['gt_mask'] = gt
        row['gt_label'] = int(gt.max().item())
        row['img_shape'] = (256, 256)
        return row
