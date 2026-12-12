# SPDX-License-Identifier: Apache-2.0
"""MMEngine fit loop for gradient-free, multi-pass statistical methods."""

import torch
from mmengine.registry import LOOPS as MMENGINE_LOOPS
from mmengine.runner import BaseLoop

from baoiad.registry import LOOPS


@LOOPS.register_module()
@MMENGINE_LOOPS.register_module()
class StatisticalFitLoop(BaseLoop):
    """Consume the normal training loader once per native fitting stage."""

    def __init__(self, runner, dataloader):
        super().__init__(runner, dataloader)
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        self._epoch = int(model.fit_stage)
        self._iter = self._epoch * len(self.dataloader)
        self._max_epochs = model.fit_passes
        self._max_iters = self._max_epochs * len(self.dataloader)
        self.stop_training = False

    @property
    def epoch(self):
        return self._epoch

    @property
    def iter(self):
        return self._iter

    @property
    def max_epochs(self):
        return self._max_epochs

    @property
    def max_iters(self):
        return self._max_iters

    def run(self):
        runner = self.runner
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        if not callable(getattr(model, "collect_fit_batch", None)):
            raise TypeError("StatisticalFitLoop requires a statistical-fit detector.")
        runner.call_hook("before_train")
        for stage in range(int(model.fit_stage), model.fit_passes):
            runner.call_hook("before_train_epoch")
            with torch.no_grad():
                for idx, batch in enumerate(self.dataloader):
                    runner.call_hook("before_train_iter", batch_idx=idx, data_batch=batch)
                    batch = model.data_preprocessor(batch, training=True)
                    model.collect_fit_batch(**batch)
                    runner.call_hook("after_train_iter", batch_idx=idx, data_batch=batch, outputs={})
                    self._iter += 1
            model.finalize_fit_pass()
            runner.call_hook("after_train_epoch")
            self._epoch = stage + 1
        runner.call_hook("after_train")
        return runner.model
