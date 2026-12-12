"""Normal-only checkpoint selection cannot use anomalous or normal Test images."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from baoiad.engine.loops.stfpm_val_loop import STFPMFeatureValLoop


class _Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return x * self.scale


class _Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Module()
        self.core.teacher_model = nn.Identity()
        self.core.student_model = _Student()
        # Like STFPMLoss: sum over batch, average over spatial/features.
        self.loss_fn = lambda teacher, student: (teacher - student).square().flatten(1).mean(1).sum()

    def data_preprocessor(self, batch, training=False):
        return batch

    def _stack_inputs(self, x):
        return x


def _loop(tmp_path, label=0, path="/data/carpet/train/good/000.png"):
    saved = []
    model = _Pair()
    runner = SimpleNamespace(
        model=model,
        work_dir=str(tmp_path / "mmengine"),
        epoch=1,
        iter=7,
        call_hook=lambda *args, **kwargs: None,
        save_checkpoint=lambda folder, **kwargs: saved.append(kwargs["filename"]),
    )
    batch = {
        "inputs": torch.ones(1, 3, 2, 2),
        "data_samples": [SimpleNamespace(gt_label=label, img_path=path)],
    }
    return STFPMFeatureValLoop(runner, [batch]), model, saved


def test_lowest_normal_feature_loss_and_earliest_tie(tmp_path):
    loop, model, saved = _loop(tmp_path)
    assert loop.run()["val_feature_loss"] == 1.0
    assert loop.best_epoch == 1 and saved == ["selected-epoch-001.pth"]
    loop.runner.epoch = 2
    loop.run()
    assert loop.best_epoch == 1 and len(saved) == 1
    with torch.no_grad():
        model.core.student_model.scale.fill_(1)
    loop.runner.epoch = 3
    assert loop.run()["val_feature_loss"] == 0.0
    assert loop.best_epoch == 3 and saved[-1] == "selected-epoch-003.pth"


def test_unequal_batch_sizes_match_direct_per_image_mean(tmp_path):
    loop, _, _ = _loop(tmp_path)
    values = [1.0, 2.0, 4.0]
    loop.dataloader = []
    for offset, chunk in [(0, values[:2]), (2, values[2:])]:
        loop.dataloader.append(
            {
                "inputs": torch.tensor(chunk).view(-1, 1, 1, 1).expand(-1, 3, 2, 2),
                "data_samples": [
                    SimpleNamespace(gt_label=0, img_path=f"/data/carpet/train/good/{offset + i:03d}.png")
                    for i in range(len(chunk))
                ],
            }
        )
    assert loop.run()["val_feature_loss"] == pytest.approx(sum(x * x for x in values) / len(values))
    assert loop.history[-1]["normal_validation_count"] == 3


@pytest.mark.parametrize(
    "label,path", [(1, "/data/carpet/train/good/000.png"), (0, "/data/carpet/test/good/000.png")]
)
def test_selection_rejects_test_or_anomalous_images(tmp_path, label, path):
    loop, _, saved = _loop(tmp_path, label, path)
    with pytest.raises(RuntimeError):
        loop.run()
    assert not saved
