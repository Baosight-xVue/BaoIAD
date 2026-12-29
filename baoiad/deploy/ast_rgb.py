"""AST RGB student with the activation slope used for the published weights."""
from torch import nn

from baoiad.models.detectors.ast import ASTDetector
from baoiad.registry import MODELS


@MODELS.register_module()
class ASTPaperRGBDetector(ASTDetector):
    def __init__(self, **kwargs):
        if (kwargs.get("channels_hidden_teacher") != 1024 or kwargs.get("clamp") != 3.0
                or not kwargs.get("author_rgb_training") or kwargs.get("training_phase") != "student"):
            raise ValueError("Expected the RGB student configuration with teacher width 1024 and clamp 3.")
        super().__init__(**kwargs)
        activations = [m for m in self.student.modules() if isinstance(m, nn.LeakyReLU)]
        if len(activations) != 5:
            raise ValueError("Unexpected AST student layout.")
        for activation in activations:
            activation.negative_slope = 0.2
