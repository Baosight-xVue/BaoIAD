"""Tests for the generic and release-specific AUPRO implementations."""

import numpy as np
import pytest

from baoiad.evaluation.aupro import compute_aupro, compute_cflow_release_pro, compute_nsa_release_pro


class TestAUPRO:
    def test_matches_manual_reference_curve(self):
        """Simple 1-region example with hand-computed AUPRO = 0.75."""
        gt = np.array([[[1, 1, 0, 0]]], dtype=np.float32)
        pred = np.array([[[0.9, 0.8, 0.85, 0.1]]], dtype=np.float32)
        result = compute_aupro(gt, pred, max_fpr=1.0)
        assert result == pytest.approx(0.75)

    def test_tied_scores_enter_the_curve_together(self):
        """A tie shared by foreground/background has one threshold endpoint."""
        gt = np.array([[[1, 0]]], dtype=np.uint8)
        pred = np.array([[[0.5, 0.5]]], dtype=np.float32)

        # The curve goes directly from (FPR=0, PRO=0) to (1, 1).
        assert compute_aupro(gt, pred, max_fpr=1.0) == pytest.approx(0.5)
        assert compute_aupro(gt[..., ::-1], pred[..., ::-1], max_fpr=1.0) == pytest.approx(0.5)

    def test_retains_foreground_only_zero_fpr_endpoint(self):
        gt = np.array([[[1, 0, 0]]], dtype=np.uint8)
        pred = np.array([[[1.0, 0.5, 0.4]]], dtype=np.float32)

        # Selecting the top-scoring pixel gives PRO=1 at FPR=0, so the
        # normalized partial area remains one through the first background hit.
        assert compute_aupro(gt, pred, max_fpr=0.3) == pytest.approx(1.0)

    def test_interpolates_at_requested_fpr_limit(self):
        gt = np.array([[[1, 1, 0, 0]]], dtype=np.uint8)
        pred = np.array([[[0.9, 0.4, 0.8, 0.1]]], dtype=np.float32)

        # At FPR 0 the overlap is 1/2; the next point is (1/2, 1/2).
        assert compute_aupro(gt, pred, max_fpr=0.25) == pytest.approx(0.5)

    def test_uses_four_connected_ground_truth_regions(self):
        gt = np.array([[[1, 1, 0], [0, 0, 1], [0, 0, 0]]], dtype=np.uint8)
        pred = np.array([[[0.9, 0.1, 0.8], [0.7, 0.6, 0.05], [0.5, 0.4, 0.3]]])

        # The diagonal foreground groups are separate regions of sizes two and
        # one. Only half of the first region is found before all backgrounds,
        # giving PRO=1/4 over FPR [0, 1].
        assert compute_aupro(gt, pred, max_fpr=1.0) == pytest.approx(0.25)

    def test_perfect_segmentation(self):
        """Perfect segmentation should yield high AUPRO."""
        np.random.seed(42)
        gt = np.zeros((4, 32, 32), dtype=np.float32)
        gt[2:, 8:24, 8:24] = 1.0
        pred = np.random.rand(4, 32, 32).astype(np.float32) * 0.3
        pred[2:, 8:24, 8:24] += 0.7
        result = compute_aupro(gt, pred)
        assert result > 0.5

    def test_empty_masks(self):
        """Empty masks (no anomaly regions) should return 0."""
        gt = np.zeros((4, 32, 32), dtype=np.float32)
        pred = np.random.rand(4, 32, 32).astype(np.float32)
        result = compute_aupro(gt, pred)
        assert result == 0.0

    def test_no_background(self):
        """All anomaly (no background) should return 0."""
        gt = np.ones((2, 16, 16), dtype=np.float32)
        pred = np.random.rand(2, 16, 16).astype(np.float32)
        result = compute_aupro(gt, pred)
        assert result == 0.0

    def test_single_region(self):
        """Single region with perfect prediction."""
        gt = np.zeros((1, 32, 32), dtype=np.float32)
        gt[0, 8:24, 8:24] = 1.0
        pred = np.zeros((1, 32, 32), dtype=np.float32)
        pred[0, 8:24, 8:24] = 1.0
        result = compute_aupro(gt, pred)
        assert result > 0.9  # Should be close to 1.0

    def test_max_fpr_parameter(self):
        """Higher max_fpr should give higher or equal AUPRO."""
        np.random.seed(42)
        gt = np.zeros((4, 32, 32), dtype=np.float32)
        gt[2:, 8:24, 8:24] = 1.0
        pred = np.random.rand(4, 32, 32).astype(np.float32) * 0.3
        pred[2:, 8:24, 8:24] += 0.7

        result_03 = compute_aupro(gt, pred, max_fpr=0.3)
        result_05 = compute_aupro(gt, pred, max_fpr=0.5)
        # Allow small tolerance for floating point comparison
        assert result_05 >= result_03 - 1e-6

    def test_multiple_regions_per_image(self):
        """Multiple disconnected regions in same image."""
        gt = np.zeros((1, 32, 32), dtype=np.float32)
        gt[0, 4:10, 4:10] = 1.0
        gt[0, 20:28, 20:28] = 1.0
        pred = np.zeros((1, 32, 32), dtype=np.float32)
        pred[0, 4:10, 4:10] = 0.9
        pred[0, 20:28, 20:28] = 0.9
        result = compute_aupro(gt, pred)
        assert result > 0.5

    def test_multiple_images_with_regions(self):
        """Multiple images, each with anomaly regions."""
        np.random.seed(42)
        gt = np.zeros((3, 32, 32), dtype=np.float32)
        gt[0, 4:12, 4:12] = 1.0
        gt[1, 16:24, 8:16] = 1.0
        gt[2, 8:20, 16:28] = 1.0

        pred = np.random.rand(3, 32, 32).astype(np.float32) * 0.3
        pred[0, 4:12, 4:12] = 0.8
        pred[1, 16:24, 8:16] = 0.9
        pred[2, 8:20, 16:28] = 0.85

        result = compute_aupro(gt, pred)
        assert result > 0.5

    def test_shape_mismatch(self):
        """Shape mismatch should raise ValueError."""
        gt = np.zeros((2, 16, 16), dtype=np.float32)
        pred = np.zeros((2, 32, 32), dtype=np.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_aupro(gt, pred)

    def test_result_in_valid_range(self):
        """Result should always be in [0, 1]."""
        np.random.seed(42)
        gt = np.random.randint(0, 2, (4, 32, 32)).astype(np.float32)
        pred = np.random.rand(4, 32, 32).astype(np.float32)
        result = compute_aupro(gt, pred)
        assert 0.0 <= result <= 1.0

    @pytest.mark.parametrize("max_fpr", [0.0, -0.1, 1.1, np.nan])
    def test_rejects_invalid_fpr_limit(self, max_fpr):
        with pytest.raises(ValueError, match="max_fpr"):
            compute_aupro(np.array([[[1, 0]]]), np.array([[[1.0, 0.0]]]), max_fpr=max_fpr)

    def test_rejects_nonfinite_prediction(self):
        with pytest.raises(ValueError, match="finite"):
            compute_aupro(np.array([[[1, 0]]]), np.array([[[1.0, np.nan]]]))


def test_cflow_release_pro_uses_filled_eight_connected_regions():
    mask = np.zeros((3, 16, 17), dtype=np.uint8)
    mask[0, 2:11, 2:11] = 255
    mask[0, 4:9, 4:9] = 0
    mask[1, 4:7, 4:7] = 128
    mask[1, 7:9, 7:9] = 255
    mask[1, 12:14, 14:16] = 255
    scores = np.random.default_rng(23).random(mask.shape) + 0.3 * (mask > 0)
    # Fixed author train.py AUPRO block on the same scores and targets.
    assert compute_cflow_release_pro(mask, scores) == pytest.approx(0.4157550407550408, abs=1e-15)


def test_cflow_release_pro_includes_the_thirty_percent_fpr_point():
    mask = np.zeros((1, 3, 4), dtype=bool)
    mask[0, 0, :2] = True
    scores = np.array([[[0.82, 0.52, 0.1, 0.2], [0.3, 0.4, 0.5, 0.6], [0.7, 0.8, 0.9, 1.0]]])
    assert compute_cflow_release_pro(mask, scores) == pytest.approx(1 / 6)
    assert np.isnan(compute_cflow_release_pro(mask, np.ones_like(scores)))



def test_nsa_pro_joins_diagonal_regions_and_interpolates_at_fpr_limit():
    masks = np.zeros((2, 5, 5), dtype=np.uint8)
    masks[0, 0, 0] = masks[0, 1, 1] = masks[0, 1, 2] = masks[0, 4, 4] = 1
    scores = np.linspace(0.0, 1.0, 50, dtype=np.float32).reshape(2, 5, 5)
    scores[0, 0, 0] = scores[0, 1, 1] = 0.98
    scores[0, 1, 2] = scores[0, 4, 4] = 0.91
    original = scores.copy()

    assert compute_nsa_release_pro(masks, scores) == 0.7342995169082126
    np.testing.assert_array_equal(scores, original)


def test_nsa_pro_rejects_masks_exceeding_the_author_component_limit():
    masks = np.zeros((1, 10, 10), dtype=np.uint8)
    masks[:, ::2, ::2] = 1
    scores = np.ones_like(masks, dtype=np.float32)

    with pytest.raises(ValueError, match='too many components'):
        compute_nsa_release_pro(masks, scores)
