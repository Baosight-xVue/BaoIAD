"""Preserve numeric logging values in checkpoints accepted by safe loading."""

import numpy as np
from mmengine.hooks import CheckpointHook

from baoiad.registry import HOOKS


def normalize_checkpoint_eta(checkpoint: dict) -> None:
    runtime_info = checkpoint.get('message_hub', {}).get('runtime_info', {})
    eta = runtime_info.get('eta')
    if isinstance(eta, np.generic):
        runtime_info['eta'] = eta.item()


@HOOKS.register_module()
class SafeLoggingCheckpointHook(CheckpointHook):
    """Write MMEngine timer ETA as a Python scalar."""

    def before_save_checkpoint(self, runner, checkpoint: dict) -> None:
        super().before_save_checkpoint(runner, checkpoint)
        normalize_checkpoint_eta(checkpoint)
