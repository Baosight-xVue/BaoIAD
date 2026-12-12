"""The released NSA training preview uses a fresh training iterator."""

import torch
from mmengine.hooks import Hook

from baoiad.engine.hooks.safe_logging_checkpoint_hook import normalize_checkpoint_eta
from baoiad.registry import HOOKS


@HOOKS.register_module()
class NSAAuthorPreviewHook(Hook):
    """Preserve preview consumption and keep the terminal archive safely loadable."""

    def __init__(self, interval: int = 80):
        if interval <= 0:
            raise ValueError('NSA preview interval must be positive.')
        self.interval = interval

    @torch.no_grad()
    def after_train_epoch(self, runner) -> None:
        epoch = runner.epoch + 1
        if epoch != 1 and epoch % self.interval:
            return
        model = getattr(runner.model, 'module', runner.model)
        data = next(iter(runner.train_dataloader), None)
        if data is None:
            return
        was_training = model.training
        try:
            model.eval()
            prepared = model.data_preprocessor(data, training=False)
            model(**prepared, mode='tensor')
        finally:
            model.train(was_training)

    def before_save_checkpoint(self, runner, checkpoint: dict) -> None:
        normalize_checkpoint_eta(checkpoint)
