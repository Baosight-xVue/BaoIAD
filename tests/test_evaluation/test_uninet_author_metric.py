"""Regression for the UniNet author's PRO threshold and component rules."""
import numpy as np
import pytest

from baoiad.evaluation.uninet_author_metric import compute_uninet_pro


def test_uninet_pro_matches_native_tied_scores_with_diagonal_contact_and_a_hole():
    masks = np.zeros((2, 11, 10), dtype=bool)
    masks[0, 1:4, 1:4] = True
    masks[0, 2, 2] = False
    masks[0, 4, 4] = True
    masks[1, 3:5, 6:9] = True
    scores = np.random.default_rng(1203).integers(0, 32, size=masks.shape).astype(np.float32) / 31

    assert compute_uninet_pro(masks, scores) == pytest.approx(0.23317307692307693, abs=1e-12)
