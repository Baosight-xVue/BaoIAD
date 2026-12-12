# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.statistical_detector import StatisticalDetector
from baoiad.registry import MODELS


@MODELS.register_module()
class SuperADDDetector(StatisticalDetector):
    """SuperADD's actual exported memory-bank implementation (not supervised)."""

    def __init__(self, data_preprocessor=None, init_cfg=None, **core_args):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = anomalib_core.require_core("super_add.torch_model", "SuperADDModel")(**core_args)
        self._freeze_feature_modules(required=True)

    def _finalize(self):
        self.core.subsample_embedding()
