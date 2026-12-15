"""Spatial restoration filters: mean-type and order-statistic filters."""

from __future__ import annotations

import cv2
import numpy as np


def _sliding_windows(gray: np.ndarray, ksize: int) -> np.ndarray:
    """Extract (H, W, ksize*ksize) neighborhood windows with replicate padding."""
    pad = ksize // 2
    padded = np.pad(gray, ((pad, pad), (pad, pad)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
    return windows.reshape(gray.shape[0], gray.shape[1], ksize * ksize)


def median_filter_numpy(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Order-statistic median filter implemented in NumPy (replicate border)."""
    flat = _sliding_windows(gray, ksize)
    med = np.median(flat, axis=-1)
    return np.rint(med).astype(np.uint8)


def min_filter_numpy(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Order-statistic minimum filter (suppresses salt noise)."""
    return np.min(_sliding_windows(gray, ksize), axis=-1).astype(np.uint8)


def max_filter_numpy(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Order-statistic maximum filter (suppresses pepper noise)."""
    return np.max(_sliding_windows(gray, ksize), axis=-1).astype(np.uint8)


def midpoint_filter_numpy(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Order-statistic midpoint filter: 0.5 * (max + min)."""
    flat = _sliding_windows(gray, ksize).astype(np.float64)
    mid = 0.5 * (np.max(flat, axis=-1) + np.min(flat, axis=-1))
    return np.rint(mid).astype(np.uint8)


def alpha_trimmed_mean_numpy(gray: np.ndarray, ksize: int = 3, d: int = 2) -> np.ndarray:
    """Alpha-trimmed mean filter removing d/2 lowest and d/2 highest values."""
    flat = np.sort(_sliding_windows(gray, ksize).astype(np.float64), axis=-1)
    trim = d // 2
    n = flat.shape[-1]
    if 2 * trim >= n:
        raise ValueError("Trim parameter d is too large for kernel size.")
    trimmed = flat[:, :, trim : n - trim]
    return np.rint(np.mean(trimmed, axis=-1)).astype(np.uint8)


def arithmetic_mean_filter(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Arithmetic mean restoration filter."""
    return cv2.blur(gray, (ksize, ksize), borderType=cv2.BORDER_REPLICATE)


def harmonic_mean_filter_numpy(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Harmonic mean filter: mn / sum(1 / (g + eps))."""
    flat = _sliding_windows(gray, ksize).astype(np.float64) + 1e-6
    n = float(ksize * ksize)
    hm = n / np.sum(1.0 / flat, axis=-1)
    return np.clip(np.rint(hm), 0, 255).astype(np.uint8)


def verify_restoration_numpy() -> None:
    """Verify NumPy median and alpha-trimmed mean on 3x3 patch and against OpenCV."""
    patch = np.array([[10, 12, 14], [11, 255, 13], [15, 10, 12]], dtype=np.uint8)
    med = median_filter_numpy(patch, ksize=3)
    atm = alpha_trimmed_mean_numpy(patch, ksize=3, d=2)
    assert med[1, 1] == 12
    assert atm[1, 1] == 12

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    med_np = median_filter_numpy(img, ksize=3)
    med_cv = cv2.medianBlur(img, 3)
    assert np.array_equal(med_np, med_cv)
    print("[PASS] restoration NumPy vs OpenCV & 3x3 hand-worked checks passed.")


if __name__ == "__main__":
    verify_restoration_numpy()
