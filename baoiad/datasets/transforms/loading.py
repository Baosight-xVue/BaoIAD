"""Image and mask loading transforms."""

from typing import Dict

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from PIL import Image

from baoiad.registry import TRANSFORMS


@TRANSFORMS.register_module(force=True)
class LoadImage(BaseTransform):
    """Load image from file path.

    Required keys: img_path
    Added keys: img, img_shape, ori_shape
    """

    def __init__(
        self,
        color_type: str = 'color',
        to_float32: bool = False,
        to_rgb: bool = True,
        keep_bgr_copy: bool = False,
        backend: str = 'cv2',
    ) -> None:
        self.color_type = color_type
        self.to_float32 = to_float32
        self.to_rgb = to_rgb
        self.keep_bgr_copy = keep_bgr_copy
        self.backend = backend

    def transform(self, results: Dict) -> Dict:
        img_path = results['img_path']
        if self.backend == 'pil':
            if self.color_type == 'color':
                pil_img = Image.open(img_path).convert('RGB')
                img = np.asarray(pil_img)
                if not self.to_rgb:
                    img = img[..., ::-1]
                if self.keep_bgr_copy:
                    results['ori_img_bgr'] = img[..., ::-1].copy() if self.to_rgb else img.copy()
            else:
                pil_img = Image.open(img_path).convert('L')
                img = np.asarray(pil_img)
        else:
            flag = cv2.IMREAD_COLOR if self.color_type == 'color' else cv2.IMREAD_GRAYSCALE
            img = cv2.imread(img_path, flag)
            if img is None:
                raise FileNotFoundError(f'Failed to load image: {img_path}')
            if self.color_type == 'color':
                if self.keep_bgr_copy:
                    results['ori_img_bgr'] = img.copy()
                if self.to_rgb:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if img is None:
            raise FileNotFoundError(f'Failed to load image: {img_path}')
        if self.to_float32:
            img = img.astype(np.float32)

        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        return results


@TRANSFORMS.register_module()
class DRAEMReleaseTestInput(BaseTransform):
    """Match VitjanZ/DRAEM test inputs, including BGR and mask interpolation."""

    def transform(self, results: Dict) -> Dict:
        image = cv2.imread(results['img_path'], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(results['img_path'])
        mask_path = results.get('gt_mask_path')
        if results['gt_label'] == 1:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if mask_path else None
            if mask is None:
                raise FileNotFoundError(f"Missing DRAEM anomaly mask for {results['img_path']}")
        else:
            mask = np.zeros(image.shape[:2])
        results['ori_shape'] = image.shape[:2]
        # The source resizes the uint8 anomaly mask before converting it to [0, 1].
        results['img'] = (cv2.resize(image, (256, 256)) / 255.0).astype(np.float32)
        results['gt_mask'] = (cv2.resize(mask, (256, 256)) / 255.0).astype(np.float32)
        results['img_shape'] = results['img'].shape[:2]
        return results


@TRANSFORMS.register_module()
class DSRAuthorTestInput(DRAEMReleaseTestInput):
    """Use the release's 256px BGR input and 224px evaluation mask."""

    def transform(self, results: Dict) -> Dict:
        results = super().transform(results)
        results['gt_mask'] = np.ascontiguousarray(results['gt_mask'][None, 16:240, 16:240])
        return results


@TRANSFORMS.register_module(force=True)
class LoadMask(BaseTransform):
    """Load ground truth mask for anomaly segmentation.

    Required keys: gt_mask_path
    Added keys: gt_mask
    """

    def __init__(self, backend: str = 'cv2', to_binary: bool = True) -> None:
        self.backend = backend
        self.to_binary = to_binary

    def transform(self, results: Dict) -> Dict:
        mask_path = results.get('gt_mask_path', '')
        if mask_path:
            if self.backend == 'pil':
                mask = np.asarray(Image.open(mask_path).convert('L'))
            else:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                if self.to_binary:
                    mask = (mask > 0).astype(np.float32)
                else:
                    mask = mask.astype(np.float32) / 255.0
            else:
                mask = np.zeros(results['img_shape'][:2], dtype=np.float32)
        else:
            # Normal image: all-zero mask
            shape = results['img_shape'] if 'img_shape' in results else results['img'].shape[:2]
            mask = np.zeros(shape, dtype=np.float32)

        results['gt_mask'] = mask
        return results
