"""MMEngine should optimize each detector's total exactly once."""

import pytest
import torch
from mmengine.model import BaseModel

from baoiad.models.detectors.adaclip import AdaCLIPDetector
from baoiad.models.detectors.anomalyclip_official import AnomalyCLIPOfficialDetector
from baoiad.models.detectors.ast import ASTDetector
from baoiad.models.detectors.memseg import MemSegDetector


@pytest.mark.parametrize('detector_type,names,weights', [
    (MemSegDetector, ('l1_loss', 'focal_loss'), (0.6, 0.4)),
    (AdaCLIPDetector, ('loss_cls', 'loss_seg'), (1., 1.)),
    (AnomalyCLIPOfficialDetector, ('loss_cls', 'loss_seg'), (1., 1.)),
    (ASTDetector, ('loss_teacher', 'loss_student'), (0.3, 0.7)),
])
def test_total_is_used_once_for_optimization_and_logging(detector_type, names, weights):
    detector = detector_type.__new__(detector_type)
    BaseModel.__init__(detector)
    terms = torch.tensor([1., 2.], requires_grad=True)
    expected_grad = torch.tensor(weights)
    total = terms @ expected_grad
    components = terms.detach() if detector_type is ASTDetector else terms
    losses = dict(zip(names, components), loss=total)

    objective, logs = detector.parse_losses(losses)
    objective.backward()

    torch.testing.assert_close(terms.grad, expected_grad)
    torch.testing.assert_close(logs['loss'], total)
    for key, value in zip(names, components):
        metric = key.removeprefix('loss_').removesuffix('_loss') + '_component'
        torch.testing.assert_close(logs[metric], value)
        assert not logs[metric].requires_grad
