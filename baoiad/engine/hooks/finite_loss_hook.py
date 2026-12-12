# SPDX-License-Identifier: Apache-2.0
"""Check training loss and save the latest iteration atomically."""

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from mmengine.hooks import Hook

from baoiad.registry import HOOKS


@HOOKS.register_module()
class FiniteLossHook(Hook):
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        value = outputs.get("loss") if isinstance(outputs, dict) else None
        if value is None or not bool(torch.isfinite(torch.as_tensor(value)).all()):
            raise FloatingPointError("The training step must return a finite loss.")
        progress = {
            "epoch": runner.epoch + 1,
            "iteration": runner.iter + 1,
            "max_epochs": runner.max_epochs,
            "max_iters": runner.max_iters,
            "loss": float(value),
            "utc": datetime.now(timezone.utc).isoformat(),
        }
        target = self.output_dir / "progress.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress, indent=2) + "\n")
        temporary.replace(target)
