"""Baselines 1 & 2 and multi-stage segmentation Pipelines A, B, and C."""

from __future__ import annotations

import time
from typing import Any, Dict

import cv2
import numpy as np

from src.enhancement import apply_clahe
from src.morphology import (
    closing_numpy,
    fill_holes_numpy,
    get_structuring_element,
    measure_labels,
    measure_nuclei,
    opening_numpy,
    remove_small_objects,
)
from src.restoration import median_filter_numpy
from src.segmentation import (
    adaptive_gaussian_threshold,
    global_threshold,
    otsu_threshold_numpy,
    watershed_split,
)


def normalize_polarity(gray: np.ndarray) -> np.ndarray:
    """Invert brightfield images so nuclei are consistently bright foreground."""
    if np.median(gray) > 127:
        return (255 - gray).astype(np.uint8)
    return gray.copy()


def connected_labels(mask: np.ndarray) -> np.ndarray:
    """Label 8-connected foreground regions (int32, 0 = background)."""
    return cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)[1].astype(
        np.int32
    )


def baseline_trivial(gray: np.ndarray) -> np.ndarray:
    """Baseline 1: Fixed global threshold at 127 on raw grayscale."""
    return (gray > 127).astype(np.uint8)


def baseline_simple(gray: np.ndarray) -> np.ndarray:
    """Baseline 2: Polarity normalization + Otsu threshold + 3x3 opening."""
    norm = normalize_polarity(gray)
    _, binary = otsu_threshold_numpy(norm)
    se = np.ones((3, 3), dtype=np.uint8)
    return opening_numpy(binary, se)


def run_pipeline_a(gray: np.ndarray, cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Pipeline A: Polarity normalization -> CLAHE enhancement -> Otsu thresholding."""
    cfg = cfg or {}
    t0 = time.perf_counter()
    norm = normalize_polarity(gray)
    enhanced = apply_clahe(
        norm,
        clip_limit=cfg.get("clahe_clip", 2.0),
        tile_grid=tuple(cfg.get("clahe_grid", (8, 8))),
    )
    _, mask = otsu_threshold_numpy(enhanced)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mask": mask,
        "stages": {"01_polarity_norm": norm, "02_clahe": enhanced, "03_otsu_mask": mask * 255},
        "labels": connected_labels(mask),
        "measurement": measure_nuclei(mask),
        "timings_ms": {"total": round(elapsed_ms, 3)},
    }


def run_pipeline_b(gray: np.ndarray, cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Pipeline B: Polarity norm -> CLAHE -> Median restoration -> Adaptive thresholding."""
    cfg = cfg or {}
    t0 = time.perf_counter()
    norm = normalize_polarity(gray)
    enhanced = apply_clahe(
        norm,
        clip_limit=cfg.get("clahe_clip", 2.0),
        tile_grid=tuple(cfg.get("clahe_grid", (8, 8))),
    )
    restored = median_filter_numpy(enhanced, ksize=int(cfg.get("median_ksize", 3)))
    mask = adaptive_gaussian_threshold(
        restored,
        block_size=int(cfg.get("adaptive_block", 75)),
        c=int(cfg.get("adaptive_c", -5)),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mask": mask,
        "stages": {
            "01_polarity_norm": norm,
            "02_clahe": enhanced,
            "03_median": restored,
            "04_adaptive_mask": mask * 255,
        },
        "labels": connected_labels(mask),
        "measurement": measure_nuclei(mask),
        "timings_ms": {"total": round(elapsed_ms, 3)},
    }


def run_pipeline_c(gray: np.ndarray, cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Pipeline C: CLAHE, median, threshold, morphology, optional watershed, measure."""
    cfg = cfg or {}
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    norm = normalize_polarity(gray)
    timings["polarity_norm"] = round((time.perf_counter() - t0) * 1000.0, 3)

    t1 = time.perf_counter()
    if cfg.get("use_clahe", True):
        enhanced = apply_clahe(
            norm,
            clip_limit=cfg.get("clahe_clip", 2.0),
            tile_grid=tuple(cfg.get("clahe_grid", (8, 8))),
        )
    else:
        enhanced = norm
    timings["enhancement"] = round((time.perf_counter() - t1) * 1000.0, 3)

    t2 = time.perf_counter()
    if cfg.get("use_median", True):
        restored = median_filter_numpy(enhanced, ksize=int(cfg.get("median_ksize", 3)))
    else:
        restored = enhanced
    timings["restoration"] = round((time.perf_counter() - t2) * 1000.0, 3)

    t3 = time.perf_counter()
    thresh_mode = cfg.get("threshold_method", "otsu")
    if thresh_mode == "global":
        raw_seg = global_threshold(restored, thresh=127)
    elif thresh_mode == "adaptive":
        raw_seg = adaptive_gaussian_threshold(
            restored,
            block_size=int(cfg.get("adaptive_block", 75)),
            c=int(cfg.get("adaptive_c", -5)),
        )
    else:
        _, raw_seg = otsu_threshold_numpy(restored)
    timings["segmentation"] = round((time.perf_counter() - t3) * 1000.0, 3)

    t4 = time.perf_counter()
    if cfg.get("use_morphology", True):
        se = get_structuring_element(
            shape=cfg.get("morph_shape", "ellipse"), ksize=int(cfg.get("morph_ksize", 3))
        )
        opened = opening_numpy(raw_seg, se)
        closed = closing_numpy(opened, se)
        filled = fill_holes_numpy(closed)
        final_mask = remove_small_objects(filled, min_area=int(cfg.get("min_object_size", 25)))
    else:
        final_mask = raw_seg
    timings["morphology"] = round((time.perf_counter() - t4) * 1000.0, 3)

    t5 = time.perf_counter()
    if cfg.get("split", "none") == "watershed":
        labels = watershed_split(final_mask, int(cfg.get("ws_min_distance", 5)))
        measurement = measure_labels(labels)
    else:
        labels = connected_labels(final_mask)
        measurement = measure_nuclei(final_mask)
    timings["measurement"] = round((time.perf_counter() - t5) * 1000.0, 3)
    timings["total"] = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "mask": final_mask,
        "labels": labels,
        "stages": {
            "01_polarity_norm": norm,
            "02_clahe": enhanced,
            "03_median": restored,
            "04_seg_mask": raw_seg * 255,
            "05_morph_refined": final_mask * 255,
        },
        "measurement": measurement,
        "timings_ms": timings,
    }


PIPELINES = {"A": run_pipeline_a, "B": run_pipeline_b, "C": run_pipeline_c}


def run_named_pipeline(name: str, gray: np.ndarray, cfg: Dict[str, Any] | None = None):
    """Run pipeline "A", "B" or "C" by name (used by evaluation and the demo)."""
    return PIPELINES[name.upper()](gray, cfg)
