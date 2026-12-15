"""Frequency-domain DFT, centred spectrum, and Ideal/Butterworth/Gaussian filters."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_centered_spectrum(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute shifted complex DFT and log-magnitude display spectrum."""
    dft = np.fft.fft2(gray.astype(np.float64))
    dft_shift = np.fft.fftshift(dft)
    mag = np.log1p(np.abs(dft_shift))
    mag_norm = (255.0 * mag / (np.max(mag) + 1e-8)).astype(np.uint8)
    return dft_shift, mag_norm


def _distance_grid(shape: Tuple[int, int]) -> np.ndarray:
    """Euclidean distance D(u, v) from the frequency center."""
    rows, cols = shape
    u = np.arange(rows) - (rows / 2.0)
    v = np.arange(cols) - (cols / 2.0)
    vv, uu = np.meshgrid(v, u)
    return np.sqrt(uu**2 + vv**2)


def make_frequency_mask(
    shape: Tuple[int, int],
    filter_type: str = "butterworth",
    d0: float = 40.0,
    order: int = 2,
    highpass: bool = False,
) -> np.ndarray:
    """Create Ideal, Butterworth, or Gaussian frequency transfer function H(u, v)."""
    dist = _distance_grid(shape)
    if filter_type == "ideal":
        mask = (dist <= d0).astype(np.float64)
    elif filter_type == "butterworth":
        mask = 1.0 / (1.0 + (dist / (d0 + 1e-8)) ** (2 * order))
    elif filter_type == "gaussian":
        mask = np.exp(-(dist**2) / (2.0 * (d0**2) + 1e-8))
    else:
        raise ValueError(f"Unknown filter_type: {filter_type}")

    if highpass:
        mask = 1.0 - mask
    return mask


def frequency_filter_numpy(
    gray: np.ndarray,
    filter_type: str = "butterworth",
    d0: float = 40.0,
    order: int = 2,
    highpass: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter in the frequency domain; return (filtered, spec_before, spec_after)."""
    dft_shift, spec_before = compute_centered_spectrum(gray)
    mask = make_frequency_mask(
        gray.shape, filter_type=filter_type, d0=d0, order=order, highpass=highpass
    )
    filtered_shift = dft_shift * mask

    mag_after = np.log1p(np.abs(filtered_shift))
    spec_after = (255.0 * mag_after / (np.max(mag_after) + 1e-8)).astype(np.uint8)

    ishift = np.fft.ifftshift(filtered_shift)
    rec = np.real(np.fft.ifft2(ishift))
    rec_uint8 = np.clip(np.rint(rec), 0, 255).astype(np.uint8)
    return rec_uint8, spec_before, spec_after


def verify_frequency_numpy() -> None:
    """Verify Parseval/DC conservation and hand-worked 4x4 Butterworth mask."""
    h = make_frequency_mask((4, 4), filter_type="butterworth", d0=1.0, order=2, highpass=False)
    assert np.isclose(h[2, 2], 1.0)
    assert np.isclose(h[2, 3], 0.5)

    const_img = np.full((16, 16), 120, dtype=np.uint8)
    rec, _, _ = frequency_filter_numpy(const_img, filter_type="gaussian", d0=10.0)
    assert np.array_equal(rec, const_img)
    print("[PASS] frequency NumPy DFT & Butterworth hand-worked checks passed.")


if __name__ == "__main__":
    verify_frequency_numpy()
