"""Evaluation metrics (MSE, PSNR, IoU, Count Error) with hand-worked unit tests."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def compute_mse(ref: np.ndarray, test: np.ndarray) -> float:
    """Compute Mean Squared Error between two images."""
    diff = ref.astype(np.float64) - test.astype(np.float64)
    return float(np.mean(diff**2))


def compute_psnr(ref: np.ndarray, test: np.ndarray, max_val: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio in decibels (dB)."""
    mse = compute_mse(ref, test)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val**2) / mse))


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary Intersection over Union |A n B| / |A u B|."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def compute_count_error(pred_mask: np.ndarray, gt_count: int) -> Tuple[int, int]:
    """Return (predicted_count, absolute_count_error) via 8-connected components."""
    num_labels, _ = cv2.connectedComponents((pred_mask > 0).astype(np.uint8), connectivity=8)
    pred_count = int(num_labels - 1)
    return pred_count, abs(pred_count - int(gt_count))


def _relabel(labels: np.ndarray) -> Tuple[np.ndarray, int]:
    """Map arbitrary positive ids to 1..n (background 0 stays 0)."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.int64)
    lookup[ids] = np.arange(1, len(ids) + 1)
    return lookup[labels], len(ids)


def compute_dsb_map(gt_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Kaggle DSB 2018 score: mean over IoU thresholds 0.50..0.95 of TP/(TP+FP+FN).

    Both inputs are instance label images (0 = background, 1..n = nuclei). Unlike
    the pixel IoU of the union mask, this score drops when nuclei are merged,
    split, or missed, which is exactly what the count error measures.
    """
    true_seq, n_true = _relabel(gt_labels)
    pred_seq, n_pred = _relabel(pred_labels)
    if n_true == 0 and n_pred == 0:
        return 1.0
    if n_true == 0 or n_pred == 0:
        return 0.0
    code = true_seq.ravel() * (n_pred + 1) + pred_seq.ravel()
    table = np.bincount(code, minlength=(n_true + 1) * (n_pred + 1))
    inter = table.reshape(n_true + 1, n_pred + 1)[1:, 1:].astype(np.float64)
    area_t = np.bincount(true_seq.ravel(), minlength=n_true + 1)[1:, None]
    area_p = np.bincount(pred_seq.ravel(), minlength=n_pred + 1)[None, 1:]
    iou = inter / np.maximum(area_t + area_p - inter, 1)
    scores = []
    for thr in np.arange(0.50, 0.96, 0.05):
        hits = iou > thr
        tp = int(np.sum(np.any(hits, axis=1)))
        fp = n_pred - int(np.sum(np.any(hits, axis=0)))
        fn = n_true - tp
        scores.append(tp / (tp + fp + fn))
    return float(np.mean(scores))


def verify_hand_worked_examples() -> None:
    """Verify NumPy metric functions against exact hand-calculated 2x2 arrays."""
    ref = np.array([[100, 100], [100, 100]], dtype=np.uint8)
    test = np.array([[102, 98], [100, 100]], dtype=np.uint8)
    mse = compute_mse(ref, test)
    psnr = compute_psnr(ref, test)
    assert np.isclose(mse, 2.0), f"Expected MSE=2.0, got {mse}"
    assert np.isclose(psnr, 10.0 * np.log10(65025.0 / 2.0)), f"Unexpected PSNR={psnr}"

    gt_m = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    pr_m = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    iou = compute_iou(pr_m, gt_m)
    assert np.isclose(iou, 1.0 / 3.0), f"Expected IoU=1/3, got {iou}"
    # mAP by hand: a 4-pixel nucleus predicted with 3 pixels has IoU 3/4. The
    # thresholds 0.50..0.70 (5 of 10) match -> score 1; 0.75..0.95 do not -> 0.
    gt = np.zeros((4, 4), dtype=np.int32)
    gt[0:2, 0:2] = 1
    pred = np.zeros((4, 4), dtype=np.int32)
    pred[0:2, 0] = 7
    pred[0, 1] = 7
    assert np.isclose(compute_dsb_map(gt, pred), 0.5)
    assert compute_dsb_map(gt, gt) == 1.0
    assert compute_dsb_map(gt, np.zeros_like(gt)) == 0.0
    print(
        f"[PASS] metrics hand-worked checks: MSE={mse:.4f}, PSNR={psnr:.4f} dB, IoU={iou:.4f}"
    )


if __name__ == "__main__":
    verify_hand_worked_examples()
