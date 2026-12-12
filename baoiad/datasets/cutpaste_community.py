"""MVTec data and image preprocessing for the Runinho CutPaste scorer."""
from pathlib import Path

from PIL import Image
from torchvision.transforms import functional as TF

from baoiad.datasets.base_ad_dataset import BaseADDataset
from baoiad.datasets.mvtec_ad import MVTecADDataset
from baoiad.registry import DATASETS, TRANSFORMS


@DATASETS.register_module()
class CutPasteCommunityMVTec(BaseADDataset):
    """Use the reference's PNG roster in filesystem traversal order."""

    ALL_CATEGORIES = MVTecADDataset.ALL_CATEGORIES

    def load_data_list(self):
        pattern = 'good/*.png' if self.split == 'train' else '*/*.png'
        return [
            dict(img_path=str(path), gt_label=int(path.parent.name != 'good'),
                 cls_name=category, defect_type=path.parent.name)
            for category in self.cls_names
            for path in (Path(self.data_root) / category / self.split).glob(pattern)
        ]


@TRANSFORMS.register_module()
class CutPasteCommunityInput:
    """Resize the original PIL image before RGB conversion."""

    def __init__(self, size=256):
        self.size = size

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            resized = image.resize((self.size, self.size)).convert('RGB')
        row['img'] = TF.normalize(TF.to_tensor(resized), (0.485, 0.456, 0.406),
                                  (0.229, 0.224, 0.225))
        return row
