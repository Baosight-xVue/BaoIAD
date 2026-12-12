"""Deploy the published STFPM ResNet-18 teacher and student with source scoring."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from baoiad.models.base_ad_model import BaseADModel
from baoiad.registry import MODELS
from baoiad.structures import ADDataSample


class STFPMReleasePyramid(nn.Module):
    """Preserve the published checkpoint keys and feature-stage order."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(*list(resnet18(weights=None).children())[:-2])

    def forward(self, image):
        features = []
        for index, layer in enumerate(self.model):
            image = layer(image)
            if index in (4, 5, 6):
                features.append(image)
        return tuple(features)


@MODELS.register_module()
class STFPMAuthorReleaseDetector(BaseADModel):
    """Inference-only variant of the author's released STFPM implementation."""

    def __init__(self, data_preprocessor=None):
        super().__init__(data_preprocessor=data_preprocessor)
        self.teacher = STFPMReleasePyramid()
        self.student = STFPMReleasePyramid()
        self._freeze_module(self.teacher)
        self._freeze_module(self.student)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode="predict"):
        if mode not in {"predict", "tensor"}:
            raise ValueError("The STFPM author-release variant supports inference only")
        inputs = self._stack_inputs(inputs)
        predictions = []
        maps = []
        for index, image in enumerate(inputs):
            image = image.unsqueeze(0)
            teachers = self.teacher(image)
            students = self.student(image)
            product = 1.0
            for teacher, student in zip(teachers, students, strict=True):
                teacher = F.normalize(teacher, dim=1)
                student = F.normalize(student, dim=1)
                distance = torch.sum((teacher - student) ** 2, dim=1, keepdim=True)
                product = product * F.interpolate(
                    distance, size=(64, 64), mode="bilinear", align_corners=False,
                )
            # The author stores the 64px predictions in a float64 NumPy
            # buffer before resizing with OpenCV and taking the image maximum.
            raw_map = product[0, 0].double().cpu().numpy()
            score_map = cv2.resize(raw_map, (256, 256))
            output = torch.from_numpy(score_map)
            if mode == "tensor":
                maps.append(output)
                continue
            sample = ADDataSample() if data_samples is None else data_samples[index]
            sample.pred_anomaly_map = output.unsqueeze(0)
            sample.pred_score = float(np.max(score_map))
            predictions.append(sample)
        return torch.stack(maps) if mode == "tensor" else predictions
