# SPDX-License-Identifier: Apache-2.0
"""STFPM's normal-only feature-error selection, separate from anomaly Test."""

import json
from pathlib import Path

import torch
from mmengine.registry import LOOPS as MM_LOOPS
from mmengine.runner import BaseLoop

from baoiad.registry import LOOPS


@LOOPS.register_module()
@MM_LOOPS.register_module()
class STFPMFeatureValLoop(BaseLoop):
    def __init__(self, runner, dataloader, evaluator=None):
        super().__init__(runner, dataloader)
        self.best_loss = float("inf")
        self.best_epoch = None
        self.best_path = None
        self.history = []

    @torch.no_grad()
    def run(self):
        runner = self.runner
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        if not hasattr(model.core, "teacher_model") or not hasattr(model.core, "student_model"):
            raise TypeError("Feature validation is defined for the STFPM teacher/student pair only.")
        runner.call_hook("before_val")
        runner.call_hook("before_val_epoch")
        model.eval()
        total = 0.0
        count = 0
        for idx, batch in enumerate(self.dataloader):
            runner.call_hook("before_val_iter", batch_idx=idx, data_batch=batch)
            prepared = model.data_preprocessor(batch, training=False)
            samples = prepared["data_samples"]
            if any(int(s.gt_label) != 0 for s in samples):
                raise RuntimeError("Only normal training-pool validation images may select STFPM.")
            if any("/train/good/" not in str(s.img_path).replace("\\", "/") for s in samples):
                raise RuntimeError(
                    "STFPM selection cannot consume Test images, including normal Test images."
                )
            inputs = model._stack_inputs(prepared["inputs"])
            loss = model.loss_fn(model.core.teacher_model(inputs), model.core.student_model(inputs))
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation feature loss.")
            # Pinned STFPMLoss sums over the batch. Weighting by batch size
            # again would bias checkpoint selection for an incomplete batch.
            total += float(loss)
            count += len(samples)
            runner.call_hook(
                "after_val_iter", batch_idx=idx, data_batch=batch, outputs={"val_feature_loss": float(loss)}
            )
        if not count:
            raise RuntimeError("Normal validation split is empty.")
        value = total / count
        epoch = runner.epoch
        record = {"epoch": epoch, "normal_validation_count": count, "feature_loss": value}
        self.history.append(record)
        folder = Path(runner.work_dir).parent
        if value < self.best_loss:
            name = f"selected-epoch-{epoch:03d}.pth"
            runner.save_checkpoint(
                str(folder), filename=name, save_optimizer=False, save_param_scheduler=False
            )
            self.best_loss = value
            self.best_epoch = epoch
            self.best_path = str(folder / name)
        (folder / "normal-validation-history.json").write_text(json.dumps(self.history, indent=2) + "\n")
        (folder / "best-selection.json").write_text(
            json.dumps(
                {
                    "rule": "minimum normal validation feature loss; strict improvement; earliest tie",
                    "best_epoch": self.best_epoch,
                    "best_loss": self.best_loss,
                    "checkpoint": self.best_path,
                },
                indent=2,
            )
            + "\n"
        )
        metrics = {"val_feature_loss": value}
        runner.call_hook("after_val_epoch", metrics=metrics)
        runner.call_hook("after_val")
        return metrics
