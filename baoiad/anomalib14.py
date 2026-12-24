# SPDX-License-Identifier: Apache-2.0
"""Explicit opt-in registrations; the public 37-method inventory is unchanged."""
from baoiad.models.detectors.anomalib14_memory import (
    MHPatchCoreDetector, RADDetector, SuperADDDetector,
)
from baoiad.models.detectors.anomalib14_trainable import (
    CSFlowDetector, FREDetector, STFPMDetector,
)
from baoiad.engine.loops.anomalib14_fit_loop import Anomalib14FitLoop
from baoiad.engine.anomalib14_fit_runner import Anomalib14FitRunner
from baoiad.models.detectors.anomalib14_transformer import (
    FoundADDetector, GeneralADDetector, InpFormerDetector, L2BTDetector,
    PatchFlowDetector,
)
from baoiad.models.detectors.anomalib14_special import (
    AnomalyVFMDetector, CFMDetector, VLMADDetector,
)
from baoiad.evaluation.vlm_classification_metric import VLMClassificationMetric
from baoiad.datasets.transforms.anomalib14 import Anomalib14Preprocess
from baoiad.datasets.anomalib14_fewshot import Anomalib14FewShotDataset

__all__ = [
    "MHPatchCoreDetector", "RADDetector", "SuperADDDetector",
    "CSFlowDetector", "FREDetector", "STFPMDetector", "Anomalib14FitLoop",
    "Anomalib14FitRunner", "FoundADDetector", "GeneralADDetector",
    "InpFormerDetector", "L2BTDetector", "PatchFlowDetector",
    "AnomalyVFMDetector", "CFMDetector", "VLMADDetector",
    "VLMClassificationMetric", "Anomalib14Preprocess", "Anomalib14FewShotDataset",
]
