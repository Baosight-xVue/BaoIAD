"""Runtime hooks for the author GANomaly protocol."""

from functools import partial

import numpy as np
import torch
from mmengine.hooks import Hook

from baoiad.engine.hooks.safe_logging_checkpoint_hook import SafeLoggingCheckpointHook
from baoiad.registry import HOOKS


def _seed_worker_numpy(_worker_id: int, *, seed: int) -> None:
    np.random.seed(seed)


@HOOKS.register_module()
class GanomalyAuthorSeedHook(Hook):
    """Apply the release's explicit manual-seed branch to the MVTec adapter."""

    def before_run(self, runner) -> None:
        self._cudnn_deterministic = torch.backends.cudnn.deterministic
        torch.backends.cudnn.deterministic = True

    def after_run(self, runner) -> None:
        torch.backends.cudnn.deterministic = self._cudnn_deterministic

    @staticmethod
    def _configure_workers(loader, seed: int) -> None:
        # PyTorch has already prepared Python and Torch; the author resets NumPy only.
        loader.worker_init_fn = partial(_seed_worker_numpy, seed=seed)

    def before_train(self, runner) -> None:
        self._configure_workers(runner.train_dataloader, runner.seed)

    def before_val(self, runner) -> None:
        self._configure_workers(runner.val_dataloader, runner.seed)

    def before_test(self, runner) -> None:
        self._configure_workers(runner.test_dataloader, runner.seed)


@HOOKS.register_module()
class GanomalyAuthorPreviewHook(Hook):
    """Track the original preview cadence during training and epoch scoring."""

    def __init__(self, interval: int = 100):
        if interval <= 0:
            raise ValueError('GANomaly author preview interval must be positive.')
        self.interval = interval

    def before_train(self, runner) -> None:
        model = getattr(runner.model, 'module', runner.model)
        model.start_author_preview(self.interval, runner.train_dataloader.batch_size)

    def before_val_epoch(self, runner) -> None:
        model = getattr(runner.model, 'module', runner.model)
        model.begin_author_validation(runner.val_dataloader.batch_size)

    def after_train(self, runner) -> None:
        model = getattr(runner.model, 'module', runner.model)
        model.stop_author_preview()


@HOOKS.register_module()
class GanomalyAuthorCheckpointHook(SafeLoggingCheckpointHook):
    """Use the release's initial best AUROC of zero."""

    init_value_map = {**SafeLoggingCheckpointHook.init_value_map, 'greater': 0.0}
