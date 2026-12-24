"""WinCLIP's fixed-resolution Anomalib image and mask transform."""
from baoiad.datasets.transforms.tensor_preprocess import TensorResizeNormalizeAD
from baoiad.registry import TRANSFORMS


@TRANSFORMS.register_module()
class WinClipCommunityInput(TensorResizeNormalizeAD):
    """Apply the 240px CLIP tensor preprocessing and resize the binary mask."""

    def __init__(self):
        super().__init__(
            size=240, interpolation='bicubic',
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
