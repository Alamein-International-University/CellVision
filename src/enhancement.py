"""Spatial enhancement: point ops, histogram equalization, smoothing & sharpening."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def negative_transform(gray: np.ndarray) -> np.ndarray:
    """Invert intensity values: s = 255 - r."""
    return (255 - gray).astype(np.uint8)


def log_transform(gray: np.ndarray) -> np.ndarray:
    """Apply logarithmic dynamic range compression: s = c * log(1 + r)."""
    c = 255.0 / np.log(1.0 + float(np.max(gray)) + 1e-8)
    out = c * np.log1p(gray.astype(np.float64))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gamma_transform(gray: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Apply power-law (gamma) transformation: s = 255 * (r / 255)^gamma."""
    norm = gray.astype(np.float64) / 255.0
    out = 255.0 * np.power(norm, gamma)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def contrast_stretch(
    gray: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0
) -> np.ndarray:
    """Linear piecewise contrast stretching between low and high percentiles."""
    lo, hi = np.percentile(gray, (low_pct, high_pct))
    if hi <= lo:
        return gray.copy()
    stretched = (gray.astype(np.float64) - lo) * (255.0 / (hi - lo))
    return np.clip(np.rint(stretched), 0, 255).astype(np.uint8)


def hist_equalize_numpy(gray: np.ndarray) -> np.ndarray:
    """Global histogram equalization implemented from scratch in NumPy."""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_norm = (
        (cdf_masked - cdf_masked.min()) * 255.0 / max(1, (cdf_masked.max() - cdf_masked.min()))
    )
    lut = np.ma.filled(cdf_norm, 0)
    return np.rint(lut[gray]).astype(np.uint8)


def apply_clahe(
    gray: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def convolve2d_numpy(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D correlation with replicate border padding (= cv2.BORDER_REPLICATE)."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(gray.astype(np.float64), ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    out = np.einsum("ijkl,kl->ij", windows, kernel.astype(np.float64))
    return out


def smooth_mean(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Box mean smoothing with replicate padding."""
    kernel = np.ones((ksize, ksize), dtype=np.float64) / (ksize * ksize)
    return np.clip(np.rint(convolve2d_numpy(gray, kernel)), 0, 255).astype(np.uint8)


def smooth_gaussian(gray: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Gaussian smoothing with replicate border padding."""
    return cv2.GaussianBlur(
        gray, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE
    )


def sharpen_laplacian(gray: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Sharpen details using a 3x3 4-neighbor Laplacian kernel."""
    lap_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
    lap = convolve2d_numpy(gray, lap_kernel)
    sharpened = gray.astype(np.float64) + alpha * lap
    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)


def sharpen_gradient(gray: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Sharpen by adding the Sobel gradient magnitude: g = f + alpha * |grad f| / 4."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    gx = convolve2d_numpy(gray, kx)
    gy = convolve2d_numpy(gray, kx.T)
    sharpened = gray.astype(np.float64) + alpha * np.hypot(gx, gy) / 4.0
    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)


def verify_enhancement_numpy() -> None:
    """Check NumPy convolution & histogram equalization against OpenCV + 3x3 hand example."""
    patch = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    np_out = smooth_mean(patch, ksize=3)
    cv_out = cv2.blur(patch, (3, 3), borderType=cv2.BORDER_REPLICATE)
    assert np_out[1, 1] == 50 and np_out[0, 0] == 23
    assert np.max(np.abs(np_out.astype(int) - cv_out.astype(int))) <= 1

    rng = np.random.default_rng(42)
    sample = rng.integers(20, 220, size=(32, 32), dtype=np.uint8)
    he_np = hist_equalize_numpy(sample)
    he_cv = cv2.equalizeHist(sample)
    assert np.max(np.abs(he_np.astype(int) - he_cv.astype(int))) <= 1
    print("[PASS] enhancement NumPy vs OpenCV & 3x3 hand-worked checks passed.")


if __name__ == "__main__":
    verify_enhancement_numpy()
