"""Runtime hooks for the pinned PyramidFlow training and scoring recipe."""

import os
import random
from pathlib import Path

import numpy as np
import torch
from mmengine.dist import master_only
from mmengine.fileio import dump
from mmengine.hooks import Hook

from baoiad.engine.hooks.memory_bank_hook import MemoryBankHook
from baoiad.engine.hooks.safe_logging_checkpoint_hook import SafeLoggingCheckpointHook
from baoiad.registry import HOOKS


def _seed_pyramidflow_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


@HOOKS.register_module()
class PyramidFlowAuthorLoaderHook(Hook):
    """Keep sampler draws and persistent worker seeds in the author order."""

    def before_run(self, runner) -> None:
        self.generator = torch.Generator().manual_seed(runner.seed)
        self._cublas_workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    def after_run(self, runner) -> None:
        if self._cublas_workspace is None:
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        else:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = self._cublas_workspace

    def _configure_loader(self, loader) -> None:
        loader.generator = self.generator
        loader.worker_init_fn = _seed_pyramidflow_worker

    def before_train(self, runner) -> None:
        loader = runner.train_dataloader
        self._configure_loader(loader)
        loader.sampler.generator = self.generator

    def before_val(self, runner) -> None:
        self._configure_loader(runner.val_dataloader)

    def before_test(self, runner) -> None:
        self._configure_loader(runner.test_dataloader)
        if runner.train_loop is not None:
            self._configure_loader(runner.train_dataloader)


@HOOKS.register_module()
class PyramidFlowAuthorTemplateHook(MemoryBankHook):
    """Build one template after each training epoch that is scored."""

    def after_train_epoch(self, runner, metrics=None) -> None:
        # Validation must build from the updated weights immediately before scoring.
        pass

    def before_val_epoch(self, runner) -> None:
        self._built = False
        super().before_val_epoch(runner)


@HOOKS.register_module()
class PyramidFlowAuthorCheckpointHook(SafeLoggingCheckpointHook):
    """Save independent pixel AUROC and full-range PRO winners."""

    criteria = ('ad/pixel_auroc', 'ad/pyramidflow_pro')
    init_value_map = {**SafeLoggingCheckpointHook.init_value_map, 'greater': 0.0}
    selection_key = 'pyramidflow_author_selection'

    def __init__(self, **kwargs) -> None:
        super().__init__(save_best=list(self.criteria), rule='greater', **kwargs)

    def _save_best_checkpoint(self, runner, metrics) -> None:
        state = runner.message_hub.runtime_info
        previous = {key: state.get(f'best_score_{key}', 0.0) for key in self.criteria}
        super()._save_best_checkpoint(runner, metrics)
        selection = dict(state.get(self.selection_key, {}))
        for key in self.criteria:
            if state.get(f'best_score_{key}', 0.0) > previous[key]:
                selection[key] = dict(
                    epoch=runner.epoch,
                    checkpoint=state[f'best_ckpt_{key}'],
                    metrics={name.removeprefix('ad/'): float(value) for name, value in metrics.items()},
                )
        runner.message_hub.update_info(self.selection_key, selection)

    @master_only
    def after_train(self, runner) -> None:
        dump(
            runner.message_hub.runtime_info.get(self.selection_key, {}),
            Path(runner.work_dir) / 'pyramidflow_selection.json',
        )
