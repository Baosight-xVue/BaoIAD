# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.statistical_detector import StatisticalDetector
from baoiad.registry import MODELS


@MODELS.register_module()
class MHPatchCoreDetector(StatisticalDetector):
    """MH-PatchCore: PCA, covariance whitening, then merge-reduce memory."""

    fit_passes = 3

    def __init__(self, data_preprocessor=None, init_cfg=None, **core_args):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = anomalib_core.require_core("mh_patchcore.torch_model", "MHPatchcoreModel")(**core_args)
        self._freeze_feature_modules(required=True)

    def _collect(self, embeddings):
        stage = int(self.fit_stage)
        if stage == 0:
            self.core.pca.update(embeddings)
        elif stage == 1:
            self.core.covariance.update(self.core.pca(embeddings))
        else:
            self.core.memory_bank.update(self.core.covariance(self.core.pca(embeddings)))

    def _finalize(self):
        (self.core.pca, self.core.covariance, self.core.memory_bank)[int(self.fit_stage)].finalize()
