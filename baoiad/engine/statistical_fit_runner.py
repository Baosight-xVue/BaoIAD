# SPDX-License-Identifier: Apache-2.0
"""MMEngine runner for statistical fitting without an optimizer."""

from mmengine.registry import RUNNERS as MMENGINE_RUNNERS
from mmengine.runner import Runner

from baoiad.registry import RUNNERS


@RUNNERS.register_module()
@MMENGINE_RUNNERS.register_module()
class StatisticalFitRunner(Runner):
    """Use native hooks, model, loaders and checkpoints for statistical fitting.

    MMEngine's ordinary Runner.train requires an OptimWrapper, including for
    custom loops. This runner deliberately skips that gradient-only contract.
    """

    def __init__(self, train_dataloader, train_cfg=None, **kwargs):
        if kwargs.pop("optim_wrapper", None) is not None:
            raise ValueError("Statistical fitting does not accept an optimizer.")
        if kwargs.pop("param_scheduler", None) not in (None, []):
            raise ValueError("Statistical fitting does not accept a parameter scheduler.")
        if kwargs.get("resume", False):
            raise ValueError(
                "Use load_from with a pass-boundary checkpoint; optimizer resume is inapplicable."
            )
        super().__init__(
            train_dataloader=None, train_cfg=None, optim_wrapper=None, param_scheduler=None, **kwargs
        )
        self._train_dataloader = train_dataloader
        self._train_loop = train_cfg or {"type": "StatisticalFitLoop"}

    def train(self):
        self._train_loop = self.build_train_loop(self._train_loop)
        self.call_hook("before_run")
        self._init_model_weights()
        self.load_or_resume()
        # Stage counters must be read after loading the model's persisted state.
        self._train_loop._epoch = int(self.model.fit_stage)
        self._train_loop._iter = self._train_loop._epoch * len(self._train_loop.dataloader)
        model = self._train_loop.run()
        self.call_hook("after_run")
        return model
