"""Edge detectors (Sobel, Prewitt, Roberts, LoG) and thresholding (Global, Otsu, Adaptive)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from src.enhancement import convolve2d_numpy


def sobel_gradient_numpy(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude in NumPy with replicate border handling."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = convolve2d_numpy(gray, kx)
    gy = convolve2d_numpy(gray, ky)
    mag = np.sqrt(gx**2 + gy**2)
    return mag


def prewitt_gradient_numpy(gray: np.ndarray) -> np.ndarray:
    """Compute Prewitt gradient magnitude in NumPy."""
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    gx = convolve2d_numpy(gray, kx)
    gy = convolve2d_numpy(gray, ky)
    return np.sqrt(gx**2 + gy**2)


def roberts_gradient_numpy(gray: np.ndarray) -> np.ndarray:
    """Roberts cross-gradient magnitude in NumPy (same size as the input).

    The 2x2 kernels [[1, 0], [0, -1]] and [[0, 1], [-1, 0]] are applied with
    replicate padding on the bottom and right edge only, so the output keeps the
    input size: g1 = f(r, c) - f(r+1, c+1) and g2 = f(r, c+1) - f(r+1, c).
    """
    padded = np.pad(gray.astype(np.float64), ((0, 1), (0, 1)), mode="edge")
    h, w = gray.shape
    g1 = padded[:h, :w] - padded[1 : h + 1, 1 : w + 1]
    g2 = padded[:h, 1 : w + 1] - padded[1 : h + 1, :w]
    return np.sqrt(g1**2 + g2**2)


def laplacian_numpy(gray: np.ndarray) -> np.ndarray:
    """Absolute 4-neighbour Laplacian response (NumPy, replicate border)."""
    from src.enhancement import convolve2d_numpy

    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return np.abs(convolve2d_numpy(gray, kernel))


def log_edge_detector(gray: np.ndarray, ksize: int = 5, sigma: float = 1.2) -> np.ndarray:
    """Laplacian of Gaussian (LoG) response magnitude."""
    blurred = cv2.GaussianBlur(
        gray, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE
    )
    lap = cv2.Laplacian(blurred, cv2.CV_64F, ksize=3, borderType=cv2.BORDER_REPLICATE)
    return np.abs(lap)


def otsu_threshold_numpy(gray: np.ndarray) -> Tuple[int, np.ndarray]:
    """Compute optimal Otsu threshold maximizing between-class variance in NumPy."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]

    thresh = int(np.argmax(sigma_b2))
    binary = (gray > thresh).astype(np.uint8)
    return thresh, binary


def global_threshold(gray: np.ndarray, thresh: int = 127) -> np.ndarray:
    """Fixed global binary thresholding."""
    return (gray > thresh).astype(np.uint8)


def adaptive_gaussian_threshold(
    gray: np.ndarray, block_size: int = 35, c: int = -5
) -> np.ndarray:
    """Local Gaussian adaptive thresholding for uneven microscopy illumination."""
    if block_size % 2 == 0:
        block_size += 1
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )
    return (binary > 0).astype(np.uint8)


def watershed_split(binary: np.ndarray, min_distance: int = 5) -> np.ndarray:
    """Split touching nuclei: distance-transform peaks as markers, then watershed.

    Returns an int32 label image (0 = background, 1..n = nuclei). ``min_distance``
    is the smallest allowed spacing between two nucleus centres in pixels.
    """
    from scipy import ndimage
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    mask = binary > 0
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)
    distance = ndimage.distance_transform_edt(mask)
    smooth = ndimage.gaussian_filter(distance, sigma=1.0)
    peaks = peak_local_max(smooth, min_distance=min_distance, labels=mask)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for idx, (row, col) in enumerate(peaks, start=1):
        markers[row, col] = idx
    if markers.max() == 0:
        return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]
    return watershed(-smooth, markers, mask=mask).astype(np.int32)


def verify_segmentation_numpy() -> None:
    """Verify NumPy Sobel and Otsu against OpenCV + 3x3 hand-worked patch."""
    step = np.array([[0, 0, 100], [0, 0, 100], [0, 0, 100]], dtype=np.uint8)
    mag = sobel_gradient_numpy(step)
    assert np.isclose(mag[1, 1], 400.0)

    gx_cv = cv2.Sobel(step, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy_cv = cv2.Sobel(step, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    mag_cv = np.sqrt(gx_cv**2 + gy_cv**2)
    assert np.allclose(mag, mag_cv)

    rng = np.random.default_rng(12)
    bimodal = (
        np.concatenate([rng.integers(20, 60, 512), rng.integers(180, 220, 512)])
        .reshape(32, 32)
        .astype(np.uint8)
    )
    t_np, bin_np = otsu_threshold_numpy(bimodal)
    t_cv, bin_cv = cv2.threshold(bimodal, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert t_np == int(t_cv)
    assert np.array_equal(bin_np, bin_cv)
    # Two touching discs: connected components see 1 object, watershed sees 2.
    yy, xx = np.mgrid[:40, :60]
    discs = (((yy - 20) ** 2 + (xx - 18) ** 2) <= 110) | (
        ((yy - 20) ** 2 + (xx - 38) ** 2) <= 110
    )
    assert cv2.connectedComponents(discs.astype(np.uint8))[0] - 1 == 1
    assert watershed_split(discs, min_distance=5).max() == 2
    print("[PASS] segmentation NumPy Sobel & Otsu vs OpenCV & hand-worked checks passed.")


if __name__ == "__main__":
    verify_segmentation_numpy()
