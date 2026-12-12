# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.statistical_detector import StatisticalDetector
from baoiad.registry import MODELS


@MODELS.register_module()
class RADDetector(StatisticalDetector):
    """RAD per-image class-token and patch-token retrieval banks."""

    def __init__(self, data_preprocessor=None, init_cfg=None, **core_args):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = anomalib_core.require_core("rad.torch_model", "RadModel")(**core_args)
        self._freeze_feature_modules(required=True)

    def _finalize(self):
        self.core.build_memory_bank()
