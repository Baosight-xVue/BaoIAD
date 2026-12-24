"""AUPRO metric: Area Under the Per-Region Overlap curve.

The generic implementation evaluates every distinct score threshold exactly.
Method-specific release protocols remain separate functions in this module.
"""

from typing import Sequence

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import auc, roc_curve


def _make_global_region_labels(cca: np.ndarray) -> np.ndarray:
    """Offset connected component labels across batch to make them unique.

    Args:
        cca: (N, H, W) integer labels, starting at 0 for each image.

    Returns:
        (N, H, W) labels where 0 is background, positive labels are unique across batch.
    """
    cca_off = cca.copy()
    current_offset = 0

    for i in range(len(cca)):
        img_labels = cca_off[i]
        unique_fg = np.unique(img_labels[img_labels > 0])
        if len(unique_fg) == 0:
            continue
        # Shift foreground labels
        fg_mask = img_labels > 0
        img_labels[fg_mask] = img_labels[fg_mask] + current_offset
        cca_off[i] = img_labels
        current_offset += int(len(unique_fg))

    return cca_off


def _coerce_mask_map_sequence(
    gt_masks: np.ndarray | Sequence[np.ndarray],
    pred_maps: np.ndarray | Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Normalize batched or per-sample mask/map inputs into aligned lists."""
    if isinstance(gt_masks, np.ndarray) and gt_masks.ndim == 3:
        gt_list = [np.asarray(mask) for mask in gt_masks]
    else:
        gt_list = [np.asarray(mask) for mask in gt_masks]

    if isinstance(pred_maps, np.ndarray) and pred_maps.ndim == 3:
        pred_list = [np.asarray(pred_map, dtype=np.float64) for pred_map in pred_maps]
    else:
        pred_list = [np.asarray(pred_map, dtype=np.float64) for pred_map in pred_maps]

    if len(gt_list) != len(pred_list):
        raise ValueError(f'Length mismatch: {len(gt_list)} gt masks vs {len(pred_list)} pred maps')
    for gt_mask, pred_map in zip(gt_list, pred_list):
        if gt_mask.shape != pred_map.shape:
            raise ValueError(f'Shape mismatch: gt_mask {gt_mask.shape} vs pred_map {pred_map.shape}')
        if gt_mask.ndim != 2:
            raise ValueError(f'AUPRO expects 2D per-image masks, got gt_mask.ndim={gt_mask.ndim}.')
    return gt_list, pred_list


def compute_aupro(gt_masks: np.ndarray | Sequence[np.ndarray], pred_maps: np.ndarray | Sequence[np.ndarray], max_fpr: float = 0.3) -> float:
    """Compute the normalized area under the exact PRO-versus-FPR curve.

    Every connected ground-truth region receives equal weight. Pixels with the
    same score enter the thresholded prediction together, so the result does
    not depend on their array order. Ground-truth components use SciPy's
    default 2-D cross-shaped structure, i.e. four-connectivity. The curve is
    linearly interpolated at ``max_fpr`` and normalized by that limit.

    Args:
        gt_masks: (N, H, W) binary ground truth masks.
        pred_maps: (N, H, W) anomaly score maps.
        max_fpr: Maximum false positive rate for AUC integration.

    Returns:
        AUPRO value (normalized to [0, 1]).
    """
    if not np.isfinite(max_fpr) or not 0 < max_fpr <= 1:
        raise ValueError('max_fpr must be finite and in the interval (0, 1].')

    gt_list, pred_list = _coerce_mask_map_sequence(gt_masks, pred_maps)
    if any(not np.isfinite(pred_map).all() for pred_map in pred_list):
        raise ValueError('AUPRO prediction maps must contain only finite values.')

    # Step 1: Connected Component Analysis
    cca = []
    for gt_mask in gt_list:
        labeled = np.zeros_like(gt_mask, dtype=np.int32)
        if gt_mask.max() > 0:
            labeled, _ = connected_components(gt_mask)
        cca.append(labeled)

    # Make labels unique across batch
    cca = _make_global_region_labels(np.asarray(cca, dtype=object))

    # Step 2: Flatten
    labels = np.concatenate([np.asarray(item, dtype=np.int64).reshape(-1) for item in cca])
    preds_flat = np.concatenate([pred_map.reshape(-1).astype(np.float64) for pred_map in pred_list])

    # Step 3: Compute contributions
    background = (labels == 0)
    fp_change = background.astype(np.float64)
    num_bg = fp_change.sum()

    if num_bg == 0:
        return 0.0

    max_label = int(labels.max())
    if max_label == 0:
        return 0.0

    # Step 4: Compute region sizes and PRO contribution per pixel
    region_sizes = np.bincount(labels, minlength=max_label + 1).astype(np.float64)
    num_regions = (region_sizes[1:] > 0).sum()

    if num_regions == 0:
        return 0.0

    fg_mask = labels > 0
    pro_change = np.zeros_like(preds_flat)
    pro_change[fg_mask] = 1.0 / region_sizes[labels[fg_mask]]

    # Step 5: Globally sort scores. A stable descending order is useful for
    # debugging, while the grouped reductions below make ties order-invariant.
    idx = np.argsort(-preds_flat, kind='stable')
    fp_sorted = fp_change[idx]
    pro_sorted = pro_change[idx]
    preds_sorted = preds_flat[idx]

    # Step 6: Evaluate one curve point after each complete score group. This is
    # equivalent to sweeping thresholds just below every distinct score.
    group_starts = np.r_[0, np.flatnonzero(preds_sorted[1:] != preds_sorted[:-1]) + 1]
    fp_by_score = np.add.reduceat(fp_sorted, group_starts)
    pro_by_score = np.add.reduceat(pro_sorted, group_starts)
    fpr = np.cumsum(fp_by_score) / num_bg
    pro = np.cumsum(pro_by_score) / num_regions

    fpr = np.clip(fpr, 0.0, 1.0)
    pro = np.clip(pro, 0.0, 1.0)

    # Step 7: The threshold above the largest score selects no pixels. Retain
    # subsequent duplicate-FPR points because foreground-only score groups form
    # vertical PRO-curve segments at zero or another fixed FPR.
    fpr = np.concatenate([[0.0], fpr])
    pro = np.concatenate([[0.0], pro])

    # Step 8: FPR limit clipping with linear interpolation
    mask = fpr <= max_fpr
    if mask.any():
        i = np.where(mask)[0][-1]
        if fpr[i] < max_fpr and i + 1 < len(fpr):
            f1, f2 = fpr[i], fpr[i + 1]
            p1, p2 = pro[i], pro[i + 1]
            # Linear interpolation
            p_lim = p1 + (p2 - p1) * (max_fpr - f1) / (f2 - f1)
            fpr = np.concatenate([fpr[:i + 1], [max_fpr]])
            pro = np.concatenate([pro[:i + 1], [p_lim]])
        else:
            fpr = fpr[:i + 1]
            pro = pro[:i + 1]
    else:
        return 0.0

    # Step 9: Compute AUC and normalize
    if len(fpr) < 2:
        return 0.0

    aupro = auc(fpr, pro) / max_fpr
    return float(np.clip(aupro, 0.0, 1.0))
def compute_simplenet_release_pro(gt_masks, pred_maps) -> float:
    """Reproduce the released SimpleNet threshold and dilation protocol."""
    import cv2
    from sklearn.metrics import auc, roc_curve
    from skimage.measure import label, regionprops

    masks = np.stack(gt_masks)
    maps = np.stack(pred_maps)
    regions = [[region.coords for region in regionprops(label(mask))] for mask in masks]
    inverse = 1 - masks
    background = inverse.sum()
    lower, upper = maps.min(), maps.max()
    if background <= 0 or upper <= lower or not any(regions):
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    fprs, overlaps = [], []
    for threshold in np.arange(lower, upper, (upper - lower) / 200):
        active = maps > threshold
        fpr = np.logical_and(inverse, active).sum() / background
        if fpr >= 0.3:
            continue
        hits = []
        for active_map, image_regions in zip(active, regions):
            if image_regions:
                dilated = cv2.dilate(active_map.astype(np.uint8), kernel)
                hits.extend(dilated[coords[:, 0], coords[:, 1]].sum() / len(coords)
                            for coords in image_regions)
        fprs.append(fpr)
        overlaps.append(np.mean(hits))
    if len(fprs) < 2 or max(fprs) == 0:
        return 0.0
    return float(auc(np.asarray(fprs) / max(fprs), overlaps))


def compute_cflow_release_pro(gt_masks, pred_maps) -> float:
    """Reproduce CFlow's descending 1,000-threshold PRO integral."""
    from skimage.measure import label, regionprops

    masks, maps = _coerce_mask_map_sequence(gt_masks, pred_maps)
    if not maps:
        return float('nan')
    upper = max(score.max() for score in maps)
    lower = min(score.min() for score in maps)
    thresholds = upper - np.arange(1000) * ((upper - lower) / 1000)
    false_positives = np.zeros(1000, dtype=np.int64)
    background_count = 0
    region_overlaps = []
    for mask, scores in zip(masks, maps, strict=True):
        mask = mask.astype(bool)
        background = np.sort(scores[~mask])
        background_count += background.size
        false_positives += background.size - np.searchsorted(background, thresholds, side='right')
        for region in regionprops(label(mask, connectivity=2)):
            min_row, min_col, max_row, max_col = region.bbox
            region_scores = np.sort(scores[min_row:max_row, min_col:max_col][region.filled_image])
            hits = region_scores.size - np.searchsorted(region_scores, thresholds, side='right')
            # Upstream counts in float32, then divides scalar counts by float64 areas.
            region_overlaps.append(hits.astype(np.float32).astype(np.float64) / region.area)

    if not background_count or not region_overlaps:
        return float('nan')
    fpr = false_positives / background_count
    keep = fpr <= 0.3
    fpr = fpr[keep]
    if fpr.size < 2 or fpr[-1] == fpr[0]:
        return float('nan')
    per_threshold = np.ascontiguousarray(np.asarray(region_overlaps).T)
    pro = per_threshold.mean(axis=1)[keep]
    return float(auc((fpr - fpr[0]) / (fpr[-1] - fpr[0]), pro))



def compute_nsa_release_pro(gt_masks, pred_maps) -> float:
    """NSA author's global ROC thresholds and interpolated PRO at FPR 0.30."""
    import cv2

    masks, maps = _coerce_mask_map_sequence(gt_masks, pred_maps)
    pixel_labels = np.concatenate([mask.ravel() for mask in masks])
    pixel_scores = np.concatenate([score.ravel() for score in maps])
    if not np.any(pixel_labels == 1) or not np.any(pixel_labels == 0):
        raise ValueError('NSA PRO requires both anomalous and normal pixels.')

    max_fpr = 0.3
    fpr, _, thresholds = roc_curve(pixel_labels, pixel_scores)
    end = np.searchsorted(fpr, max_fpr, side='left') + 1
    fpr = fpr[:end]
    thresholds = thresholds[:end]
    cutoff = thresholds[-1]
    pro = np.zeros_like(fpr)
    total_components = 0
    for mask, score in zip(masks, maps, strict=True):
        num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
        if num_labels > 25:
            raise ValueError(f'NSA PRO label map has too many components ({num_labels}).')
        total_components += num_labels - 1
        for label in range(1, num_labels):
            region_scores = score[labels == label]
            region_scores = np.sort(np.where(region_scores < cutoff, 0, region_scores))
            overlap = region_scores.size - np.searchsorted(region_scores, thresholds, side='left')
            pro += overlap / region_scores.size
    pro /= total_components

    if fpr[-1] > max_fpr:
        pro[-1] = (
            (max_fpr - fpr[-2]) * pro[-1] + (fpr[-1] - max_fpr) * pro[-2]
        ) / (fpr[-1] - fpr[-2])
        fpr[-1] = max_fpr
    return float(auc(fpr, pro) / max_fpr)


def compute_ascending_rescaled_pro(masks, maps, *, steps, background_count=None):
    """Calculate PRO with ascending thresholds and scaling on the retained FPR range."""
    from skimage.measure import label, regionprops

    lo, hi = maps.min(), maps.max()
    if lo == hi:
        return float('nan')
    thresholds = np.arange(lo, hi, (hi - lo) / steps).astype(maps.dtype)
    background_hits = np.zeros(thresholds.size, dtype=np.int64)
    background_size = 0
    overlaps = []
    for mask, scores in zip(masks, maps, strict=True):
        background = np.sort(scores[~mask])
        background_size += background.size
        background_hits += background.size - np.searchsorted(background, thresholds, side='right')
        for region in regionprops(label(mask)):
            y, x = region.coords.T
            region_scores = np.sort(scores[y, x])
            hits = region_scores.size - np.searchsorted(region_scores, thresholds, side='right')
            overlaps.append(hits / region.area)
    if not background_size or not overlaps:
        return float('nan')
    fpr = background_hits / (background_size if background_count is None else background_count)
    keep = fpr < 0.3
    retained = fpr[keep]
    if len(retained) < 2 or retained.min() == retained.max():
        return float('nan')
    scaled_fpr = (retained - retained.min()) / (retained.max() - retained.min())
    pro = np.ascontiguousarray(np.asarray(overlaps).T).mean(axis=1)[keep]
    return float(auc(scaled_fpr, pro))
