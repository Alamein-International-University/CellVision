"""Method-comparison studies required by the course spec (development split only).

Each study returns a table and is logged row by row in the experiment CSV:

* enhancement  - point operations, histogram processing, filters, sharpening
* smoothing    - mean vs Gaussian vs median under every noise type
* restoration  - mean-type and order-statistic filters, MSE and PSNR per noise type,
                 noise level and filter
* frequency    - ideal / Butterworth / Gaussian low-pass at three cutoffs D0,
                 ringing, and the equivalent spatial Gaussian filter
* edges        - Roberts, Prewitt, Sobel, Laplacian and LoG against the ground truth
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from src import enhancement as enh
from src import restoration as rest
from src import segmentation as seg
from src.data import add_controlled_noise
from src.frequency import make_frequency_mask
from src.metrics import compute_iou, compute_mse, compute_psnr
from src.pipeline import normalize_polarity

Sample = Dict[str, Any]

DEFECT_CORRECTED = {
    "identity": "none (reference)",
    "negative": "none for segmentation; it only inverts polarity",
    "log": "dim nuclei on a dark background (stretches low intensities)",
    "gamma<1": "dim nuclei (brightens mid-tones)",
    "gamma>1": "washed-out bright background (darkens mid-tones)",
    "stretch": "narrow histogram / low contrast",
    "hist_eq": "low global contrast (but amplifies background noise)",
    "clahe": "uneven illumination and local low contrast",
    "mean_3x3": "mild Gaussian noise (blurs edges)",
    "gaussian_5x5": "Gaussian-like grain with less edge blur than the mean",
    "median_3x3": "salt-and-pepper noise, keeps edges",
    "sharpen_laplacian": "blurred boundaries (also amplifies noise)",
    "sharpen_gradient": "blurred boundaries (edge emphasis)",
}

RESTORATION_FILTERS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "arithmetic_mean": lambda g: rest.arithmetic_mean_filter(g, 3),
    "harmonic_mean": lambda g: rest.harmonic_mean_filter_numpy(g, 3),
    "median": lambda g: rest.median_filter_numpy(g, 3),
    "max": lambda g: rest.max_filter_numpy(g, 3),
    "min": lambda g: rest.min_filter_numpy(g, 3),
    "midpoint": lambda g: rest.midpoint_filter_numpy(g, 3),
    "alpha_trimmed": lambda g: rest.alpha_trimmed_mean_numpy(g, 3, 4),
}


def _otsu_iou(gray_u8: np.ndarray, gt_mask: np.ndarray) -> float:
    """IoU of an Otsu threshold of a (polarity-normalised) image with the ground truth."""
    _, binary = seg.otsu_threshold_numpy(gray_u8)
    return compute_iou(binary, gt_mask)


def enhancement_methods() -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """The spatial-enhancement methods compared on the data."""
    return {
        "identity": lambda g: g,
        "negative": enh.negative_transform,
        "log": enh.log_transform,
        "gamma<1": lambda g: enh.gamma_transform(g, 0.6),
        "gamma>1": lambda g: enh.gamma_transform(g, 1.6),
        "stretch": enh.contrast_stretch,
        "hist_eq": enh.hist_equalize_numpy,
        "clahe": enh.apply_clahe,
        "mean_3x3": lambda g: enh.smooth_mean(g, 3),
        "gaussian_5x5": lambda g: enh.smooth_gaussian(g, 5, 1.0),
        "median_3x3": lambda g: rest.median_filter_numpy(g, 3),
        "sharpen_laplacian": enh.sharpen_laplacian,
        "sharpen_gradient": enh.sharpen_gradient,
    }


def enhancement_study(samples: List[Sample]) -> pd.DataFrame:
    """Each method on the polarity-normalised image, then Otsu; IoU vs ground truth."""
    rows = []
    for name, func in enhancement_methods().items():
        ious, spreads = [], []
        for s in samples:
            out = func(normalize_polarity(s["gray"]))
            ious.append(_otsu_iou(out, s["mask"]))
            spreads.append(float(out.std()))
        rows.append(
            {
                "method": name,
                "mean_iou": float(np.mean(ious)),
                "std_after": float(np.mean(spreads)),
                "defect_corrected": DEFECT_CORRECTED[name],
            }
        )
    return pd.DataFrame(rows)


def smoothing_noise_study(
    samples: List[Sample], levels: Dict[str, List[float]], seed: int = 42
) -> pd.DataFrame:
    """Mean vs Gaussian vs median under every noise type (middle level)."""
    filters = {
        "mean_3x3": lambda g: enh.smooth_mean(g, 3),
        "gaussian_5x5": lambda g: enh.smooth_gaussian(g, 5, 1.0),
        "median_3x3": lambda g: rest.median_filter_numpy(g, 3),
    }
    rows = []
    for noise, vals in levels.items():
        level = vals[1]
        stats: Dict[str, Dict[str, List[float]]] = {
            k: {"mse": [], "psnr": [], "iou": []} for k in ["none", *filters]
        }
        for i, s in enumerate(samples):
            noisy = add_controlled_noise(s["gray"], noise, level, seed + i)
            candidates = {"none": noisy, **{k: f(noisy) for k, f in filters.items()}}
            for name, img in candidates.items():
                stats[name]["mse"].append(compute_mse(s["gray"], img))
                stats[name]["psnr"].append(compute_psnr(s["gray"], img))
                stats[name]["iou"].append(_otsu_iou(normalize_polarity(img), s["mask"]))
        for name, vals_ in stats.items():
            rows.append(
                {
                    "noise": noise,
                    "level": level,
                    "filter": name,
                    "mse": float(np.mean(vals_["mse"])),
                    "psnr": float(np.mean(vals_["psnr"])),
                    "otsu_iou": float(np.mean(vals_["iou"])),
                }
            )
    return pd.DataFrame(rows)


def restoration_study(
    samples: List[Sample], levels: Dict[str, List[float]], seed: int = 42
) -> pd.DataFrame:
    """MSE and PSNR per noise type, noise level and restoration filter."""
    rows = []
    for noise, vals in levels.items():
        for level in vals:
            noisy = [
                add_controlled_noise(s["gray"], noise, level, seed + i)
                for i, s in enumerate(samples)
            ]
            variants = {"input (unprocessed)": lambda g: g, **RESTORATION_FILTERS}
            for name, func in variants.items():
                outs = [func(n) for n in noisy]
                rows.append(
                    {
                        "noise": noise,
                        "level": level,
                        "filter": name,
                        "mse": float(
                            np.mean([compute_mse(s["gray"], o) for s, o in zip(samples, outs)])
                        ),
                        "psnr": float(
                            np.mean(
                                [compute_psnr(s["gray"], o) for s, o in zip(samples, outs)]
                            )
                        ),
                    }
                )
    return pd.DataFrame(rows)


def filter_unclipped(gray: np.ndarray, kind: str, d0: float) -> np.ndarray:
    """Frequency-domain low-pass result before clipping (to measure ringing)."""
    spec = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    mask = make_frequency_mask(gray.shape, kind, d0, 2)
    return np.real(np.fft.ifft2(np.fft.ifftshift(spec * mask)))


def frequency_study(
    samples: List[Sample], d0_values=(25.0, 45.0, 70.0), sigma: float = 25.0, seed: int = 42
) -> pd.DataFrame:
    """Ideal / Butterworth / Gaussian low-pass at three D0, ringing, spatial equivalent.

    ``ringing_pct`` is the share of pixels whose unclipped output leaves 0-255 by more
    than 2 gray levels: ringing and overshoot create such pixels near strong edges.
    The equivalent spatial filter is a Gaussian with sigma_s = N / (2 pi D0).
    """
    rows = []
    for d0 in d0_values:
        acc: Dict[str, Dict[str, List[float]]] = {}
        for i, s in enumerate(samples):
            noisy = add_controlled_noise(s["gray"], "gaussian", sigma, seed + i)
            size = s["gray"].shape[0]
            sigma_s = size / (2.0 * np.pi * d0)
            for kind in ("ideal", "butterworth", "gaussian"):
                raw = filter_unclipped(noisy, kind, d0)
                out = np.clip(np.rint(raw), 0, 255).astype(np.uint8)
                entry = acc.setdefault(f"{kind} low-pass", {"psnr": [], "ring": []})
                entry["psnr"].append(compute_psnr(s["gray"], out))
                entry["ring"].append(100.0 * float(np.mean((raw < -2) | (raw > 257))))
            spatial = cv2.GaussianBlur(noisy, (0, 0), sigma_s, borderType=cv2.BORDER_REFLECT)
            entry = acc.setdefault("spatial Gaussian (equivalent)", {"psnr": [], "ring": []})
            entry["psnr"].append(compute_psnr(s["gray"], spatial))
            entry["ring"].append(0.0)
        for name, vals in acc.items():
            rows.append(
                {
                    "d0": d0,
                    "filter": name,
                    "psnr": float(np.mean(vals["psnr"])),
                    "ringing_pct": float(np.mean(vals["ring"])),
                }
            )
    return pd.DataFrame(rows)


def edge_detector_study(samples: List[Sample]) -> pd.DataFrame:
    """Gradient/second-derivative detectors -> Otsu -> hole filling; IoU vs ground truth."""
    detectors = {
        "roberts": seg.roberts_gradient_numpy,
        "prewitt": seg.prewitt_gradient_numpy,
        "sobel": seg.sobel_gradient_numpy,
        "laplacian": seg.laplacian_numpy,
        "log": seg.log_edge_detector,
    }
    rows = []
    for name, func in detectors.items():
        ious = []
        for s in samples:
            mag = func(normalize_polarity(s["gray"]))
            mag_u8 = np.clip(255.0 * mag / (mag.max() + 1e-8), 0, 255).astype(np.uint8)
            _, edges = seg.otsu_threshold_numpy(mag_u8)
            filled = ndimage.binary_fill_holes(edges > 0)
            ious.append(compute_iou(filled, s["mask"]))
        rows.append({"detector": name, "mean_iou": float(np.mean(ious))})
    return pd.DataFrame(rows)


def run_all_studies(
    samples: List[Sample],
    cfg: Dict[str, Any],
    out_dir: Path,
    log_path: Path,
    authors: Dict[str, str],
) -> Dict[str, pd.DataFrame]:
    """Run every study on the development subset, save tables and log each row."""
    from src.evaluate import LOG_HEADER, append_experiment_row

    out_dir.mkdir(parents=True, exist_ok=True)
    subset = samples[: int(cfg["degradation"].get("study_images", 40))]
    levels = cfg["degradation"]["levels"]
    studies = {
        "ENH": ("enhancement", lambda: enhancement_study(subset)),
        "SMO": ("smoothing_vs_noise", lambda: smoothing_noise_study(subset, levels)),
        "RES": ("restoration", lambda: restoration_study(subset, levels)),
        "FRQ": ("frequency", lambda: frequency_study(subset)),
        "EDG": ("edge_detectors", lambda: edge_detector_study(subset)),
    }
    tables = {}
    for prefix, (name, runner) in studies.items():
        start = time.perf_counter()
        table = runner()
        seconds = (time.perf_counter() - start) / max(1, len(table))
        table.to_csv(out_dir / f"{name}.csv", index=False)
        tables[name] = table
        for idx, row in enumerate(table.to_dict("records"), start=1):
            entry = {key: "N/A" for key in LOG_HEADER}
            params = ",".join(
                f"{k}={round(v, 4) if isinstance(v, float) else v}"
                for k, v in row.items()
                if k not in ("defect_corrected",)
            )
            entry.update(
                run_id=f"{prefix}-{idx:03d}",
                date=time.strftime("%Y-%m-%d"),
                author=authors[prefix],
                pipeline=f"Study-{name}",
                stage=name,
                method=str(row.get("method") or row.get("filter") or row.get("detector")),
                parameters=params,
                seed=42,
                time_sec=round(seconds, 4),
            )
            if "mean_iou" in row:
                entry["mean_iou"] = round(row["mean_iou"], 4)
            if "otsu_iou" in row:
                entry["mean_iou"] = round(row["otsu_iou"], 4)
            if "psnr" in row:
                entry["mean_psnr"] = round(row["psnr"], 3)
            append_experiment_row(log_path, entry)
    return tables
