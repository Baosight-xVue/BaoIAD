"""CFA author PRO regression with ties, holes, and diagonal contact."""
import numpy as np
import pytest

from baoiad.evaluation.cfa_author_metric import compute_cfa_author_pro


def test_cfa_author_pro_rescales_both_retained_axes():
    masks = np.zeros((2, 9, 9), dtype=bool)
    masks[0, 1:4, 1:4] = True
    masks[0, 2, 2] = False
    masks[0, 4, 4] = True
    masks[1, 5:7, 6:8] = True
    scores = np.random.default_rng(42).integers(0, 32, size=masks.shape).astype(np.float32) / 31

    assert compute_cfa_author_pro(masks, scores) == pytest.approx(0.9545454545454546, abs=1e-12)
