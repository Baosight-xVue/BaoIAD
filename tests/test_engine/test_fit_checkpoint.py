"""Regression: statistical state retains its numerical buffer layout."""

import pytest
import torch
from torch import nn

from baoiad.models.detectors.statistical_detector import StatisticalDetector


class _Fitted(StatisticalDetector):
    def __init__(self):
        super().__init__()
        self.core = nn.Module()
        self.core.register_buffer("bank", torch.empty(0))


def test_noncontiguous_fitted_buffer_roundtrip_preserves_values_and_stride():
    source = _Fitted()
    source.core.bank = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    source.fit_stage.fill_(1)
    target = _Fitted()
    target.load_state_dict(source.state_dict())
    torch.testing.assert_close(target.core.bank, source.core.bank, atol=0, rtol=0)
    assert target.core.bank.stride() == source.core.bank.stride()
    assert target.is_fitted


def test_mid_pass_checkpoint_refused():
    model = _Fitted()
    model.fit_batch_count.fill_(1)
    with pytest.raises(RuntimeError, match="Mid-pass"):
        model.state_dict()
