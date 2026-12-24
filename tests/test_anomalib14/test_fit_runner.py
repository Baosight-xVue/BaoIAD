"""Real MMEngine lifecycle contract for the optimizer-free fit runner."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from mmengine import Config
from mmengine.hooks import Hook
from torch import nn
from torch.utils.data import Dataset

import baoiad.anomalib14  # noqa: F401
from baoiad.engine.anomalib14_fit_runner import Anomalib14FitRunner
from baoiad.models.detectors.anomalib14_memory import _FitDetector
from baoiad.registry import DATASETS, HOOKS, MODELS


@DATASETS.register_module(force=True)
class TinyFitContractDataset(Dataset):
    """Two deterministic items consumed once in each statistical pass."""

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict:
        return {"inputs": torch.tensor([index], dtype=torch.float32)}


class _TinyCore(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


@MODELS.register_module(force=True)
class TinyThreePassFitDetector(_FitDetector):
    """Small checkpointable detector with observable three-pass state."""

    fit_passes = 3

    def __init__(self, data_preprocessor=None, init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = _TinyCore()
        self.register_buffer("observed", torch.full((6,), -1, dtype=torch.int64))
        self.register_buffer("cursor", torch.zeros((), dtype=torch.int64))
        self.register_buffer("finalize_count", torch.zeros((), dtype=torch.int64))

    def _collect(self, embeddings: torch.Tensor) -> None:
        values = embeddings.reshape(-1)
        if values.numel() != 1:
            raise AssertionError(f"Expected one item per batch, got {values.numel()}.")
        position = int(self.cursor)
        self.observed[position] = int(self.fit_stage) * 10 + int(values.item())
        self.cursor.add_(1)

    def _finalize(self) -> None:
        self.finalize_count.add_(1)


@HOOKS.register_module(force=True)
class FitBoundaryContractHook(Hook):
    """Record hook order and save the latest completed pass boundary."""

    events: list[str] = []
    saved_stages: list[int] = []

    @classmethod
    def reset(cls) -> None:
        cls.events = []
        cls.saved_stages = []

    def before_train(self, runner) -> None:
        self.events.append("before_train")

    def before_train_epoch(self, runner) -> None:
        self.events.append(f"before_epoch:{int(runner.model.fit_stage)}")

    def before_train_iter(self, runner, batch_idx: int, data_batch=None) -> None:
        del data_batch
        self.events.append(f"before_iter:{int(runner.model.fit_stage)}:{batch_idx}")

    def after_train_iter(self, runner, batch_idx: int, data_batch=None, outputs=None) -> None:
        del data_batch, outputs
        self.events.append(f"after_iter:{int(runner.model.fit_stage)}:{batch_idx}")

    def after_train_epoch(self, runner) -> None:
        stage = int(runner.model.fit_stage)
        if int(runner.model.fit_batch_count) != 0:
            raise AssertionError("Checkpoint hook ran before the pass boundary was finalized.")
        self.events.append(f"after_epoch:{stage}")
        self.saved_stages.append(stage)
        runner.save_checkpoint(
            runner.work_dir,
            filename="last.pth",
            save_optimizer=False,
            save_param_scheduler=False,
            meta={"fit_stage": stage, "pass_boundary": True},
            by_epoch=True,
        )

    def after_train(self, runner) -> None:
        self.events.append("after_train")


def _runner_cfg(work_dir: Path, load_from: Path | None = None) -> Config:
    # RuntimeInfoHook and LoggerHook assume an optimizer during train-iter
    # callbacks, so optimizer-free fit configs must disable all default hooks.
    disabled_default_hooks = {
        "runtime_info": None,
        "timer": None,
        "sampler_seed": None,
        "logger": None,
        "param_scheduler": None,
        "checkpoint": None,
    }
    return Config(
        dict(
            default_scope="baoiad",
            runner_type="Anomalib14FitRunner",
            model=dict(type="TinyThreePassFitDetector"),
            work_dir=str(work_dir),
            train_dataloader=dict(
                batch_size=1,
                num_workers=0,
                persistent_workers=False,
                sampler=dict(type="DefaultSampler", shuffle=False),
                dataset=dict(type="TinyFitContractDataset"),
            ),
            train_cfg=dict(type="Anomalib14FitLoop"),
            optim_wrapper=None,
            param_scheduler=None,
            val_dataloader=None,
            val_cfg=None,
            val_evaluator=None,
            test_dataloader=None,
            test_cfg=None,
            test_evaluator=None,
            default_hooks=disabled_default_hooks,
            custom_hooks=[dict(type="FitBoundaryContractHook")],
            env_cfg=dict(
                cudnn_benchmark=False,
                mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
                dist_cfg=dict(backend="gloo"),
            ),
            log_processor=dict(by_epoch=True),
            log_level="WARNING",
            launcher="none",
            randomness=dict(seed=42, deterministic=True),
            load_from=str(load_from) if load_from is not None else None,
            resume=False,
        )
    )


def test_fit_runner_three_pass_checkpoint_and_reload_without_refit(tmp_path):
    FitBoundaryContractHook.reset()
    runner = Anomalib14FitRunner.from_cfg(_runner_cfg(tmp_path))
    assert runner.optim_wrapper is None
    assert [type(hook).__name__ for hook in runner.hooks] == ["FitBoundaryContractHook"]
    runner.train()

    model = runner.model
    assert int(model.fit_stage) == 3
    assert int(model.fit_batch_count) == 0
    assert int(model.finalize_count) == 3
    assert int(model.cursor) == 6
    assert model.observed.tolist() == [0, 1, 10, 11, 20, 21]
    assert runner.train_loop.epoch == 3
    assert runner.train_loop.iter == 6
    assert FitBoundaryContractHook.saved_stages == [1, 2, 3]

    counts = Counter(event.split(":", 1)[0] for event in FitBoundaryContractHook.events)
    assert counts == {
        "before_train": 1,
        "before_epoch": 3,
        "before_iter": 6,
        "after_iter": 6,
        "after_epoch": 3,
        "after_train": 1,
    }
    expected_events = ["before_train"]
    for stage in range(3):
        expected_events.extend(
            [
                f"before_epoch:{stage}",
                f"before_iter:{stage}:0",
                f"after_iter:{stage}:0",
                f"before_iter:{stage}:1",
                f"after_iter:{stage}:1",
                f"after_epoch:{stage + 1}",
            ]
        )
    expected_events.append("after_train")
    assert FitBoundaryContractHook.events == expected_events

    checkpoint = tmp_path / "last.pth"
    assert checkpoint.is_file()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["meta"]["fit_stage"] == 3
    assert saved["meta"]["pass_boundary"] is True
    assert int(saved["state_dict"]["fit_stage"]) == 3
    assert int(saved["state_dict"]["fit_batch_count"]) == 0

    original_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if torch.is_tensor(value)
    }
    FitBoundaryContractHook.reset()
    restored_runner = Anomalib14FitRunner.from_cfg(
        _runner_cfg(tmp_path / "reload", load_from=checkpoint)
    )
    restored_runner.train()
    restored = restored_runner.model
    assert int(restored.fit_stage) == 3
    assert int(restored.finalize_count) == 3
    assert int(restored.cursor) == 6
    assert restored.observed.tolist() == [0, 1, 10, 11, 20, 21]
    assert restored_runner.train_loop.epoch == 3
    assert restored_runner.train_loop.iter == 6
    assert FitBoundaryContractHook.saved_stages == []
    assert FitBoundaryContractHook.events == ["before_train", "after_train"]
    for name, expected in original_state.items():
        torch.testing.assert_close(restored.state_dict()[name], expected, atol=0, rtol=0)
