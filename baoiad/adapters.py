# SPDX-License-Identifier: Apache-2.0
"""Register the optional Anomalib adapters and their training components."""
from baoiad.models.detectors.adapter_memory import (
    MHPatchCoreDetector, RADDetector, SuperADDDetector,
)
from baoiad.models.detectors.adapter_trainable import (
    CSFlowDetector, FREDetector, STFPMDetector,
)
from baoiad.engine.loops.fit_loop import FitLoop
from baoiad.engine.fit_runner import FitRunner
from baoiad.models.detectors.adapter_transformer import (
    FoundADDetector, GeneralADDetector, InpFormerDetector, L2BTDetector,
    PatchFlowDetector,
)
from baoiad.models.detectors.adapter_special import (
    AnomalyVFMDetector, CFMDetector, VLMADDetector,
)
from baoiad.evaluation.vlm_classification_metric import VLMClassificationMetric
from baoiad.datasets.transforms.adapter_preprocess import AdapterPreprocess
from baoiad.datasets.fewshot import AdapterFewShotDataset

__all__ = [
    "MHPatchCoreDetector", "RADDetector", "SuperADDDetector",
    "CSFlowDetector", "FREDetector", "STFPMDetector", "FitLoop",
    "FitRunner", "FoundADDetector", "GeneralADDetector",
    "InpFormerDetector", "L2BTDetector", "PatchFlowDetector",
    "AnomalyVFMDetector", "CFMDetector", "VLMADDetector",
    "VLMClassificationMetric", "AdapterPreprocess", "AdapterFewShotDataset",
]
