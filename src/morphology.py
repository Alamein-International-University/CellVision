"""Binary morphology (erosion, dilation, opening, closing, hole filling) and measurement."""

from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np


def get_structuring_element(shape: str = "ellipse", ksize: int = 3) -> np.ndarray:
    """Create binary structuring element ('rect', 'ellipse', or 'cross')."""
    shape_map = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    if shape not in shape_map:
        raise ValueError(f"Unsupported structuring element shape: {shape}")
    return cv2.getStructuringElement(shape_map[shape], (ksize, ksize))


def erode_numpy(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Binary erosion implemented in NumPy (zero border padding)."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(
        (binary > 0).astype(np.uint8),
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="constant",
        constant_values=0,
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    active = kernel > 0
    eroded = np.all(windows[:, :, active] == 1, axis=-1)
    return eroded.astype(np.uint8)


def dilate_numpy(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Binary dilation implemented in NumPy (zero border padding)."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(
        (binary > 0).astype(np.uint8),
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="constant",
        constant_values=0,
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    active = kernel > 0
    dilated = np.any(windows[:, :, active] == 1, axis=-1)
    return dilated.astype(np.uint8)


def opening_numpy(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Morphological opening: erosion followed by dilation."""
    return dilate_numpy(erode_numpy(binary, kernel), kernel)


def closing_numpy(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Morphological closing: dilation followed by erosion."""
    return erode_numpy(dilate_numpy(binary, kernel), kernel)


def fill_holes_numpy(binary: np.ndarray) -> np.ndarray:
    """Geodesic morphological hole filling implemented iteratively in NumPy."""
    fg = (binary > 0).astype(np.uint8)
    complement = 1 - fg
    marker = np.zeros_like(fg)
    marker[0, :] = complement[0, :]
    marker[-1, :] = complement[-1, :]
    marker[:, 0] = complement[:, 0]
    marker[:, -1] = complement[:, -1]

    se4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    while True:
        next_marker = np.minimum(dilate_numpy(marker, se4), complement)
        if np.array_equal(next_marker, marker):
            break
        marker = next_marker

    return (1 - marker).astype(np.uint8)


def remove_small_objects(binary: np.ndarray, min_area: int = 25) -> np.ndarray:
    """Remove connected foreground components smaller than min_area pixels."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros_like(binary, dtype=np.uint8)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label_id] = 1
    return cleaned


def measure_nuclei(binary: np.ndarray) -> Dict[str, object]:
    """Extract connected-component count, total area, area fraction, and bounding boxes."""
    mask = (binary > 0).astype(np.uint8)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    objects: List[Dict[str, object]] = []
    for label_id in range(1, num_labels):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        cx, cy = float(centroids[label_id][0]), float(centroids[label_id][1])
        objects.append(
            {
                "id": label_id,
                "area": area,
                "bbox": [x, y, w, h],
                "centroid": [round(cx, 2), round(cy, 2)],
            }
        )

    total_area = int(np.sum(mask))
    area_pct = round(100.0 * total_area / float(mask.size), 3)
    return {
        "nuclei_count": len(objects),
        "total_nuclei_area_px": total_area,
        "nuclei_area_percent": area_pct,
        "decision": "CELL_DENSE" if len(objects) >= 15 else "SPARSE_FIELD",
        "objects": objects,
    }


def measure_labels(labels: np.ndarray) -> Dict[str, object]:
    """Same measurements as ``measure_nuclei`` but for an instance label image."""
    objects: List[Dict[str, object]] = []
    for label_id in np.unique(labels[labels > 0]):
        ys, xs = np.nonzero(labels == label_id)
        objects.append(
            {
                "id": int(label_id),
                "area": int(len(ys)),
                "bbox": [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max() - xs.min() + 1),
                    int(ys.max() - ys.min() + 1),
                ],
                "centroid": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
            }
        )
    total_area = int(np.sum(labels > 0))
    return {
        "nuclei_count": len(objects),
        "total_nuclei_area_px": total_area,
        "nuclei_area_percent": round(100.0 * total_area / float(labels.size), 3),
        "decision": "CELL_DENSE" if len(objects) >= 15 else "SPARSE_FIELD",
        "objects": objects,
    }


def verify_morphology_numpy() -> None:
    """Verify NumPy erosion, dilation, and hole filling against OpenCV + 5x5 hand example."""
    ring = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    filled = fill_holes_numpy(ring)
    assert filled[2, 2] == 1 and np.sum(filled) == 9

    se = np.ones((3, 3), dtype=np.uint8)
    er_np = erode_numpy(filled, se)
    er_cv = cv2.erode(filled, se, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    di_np = dilate_numpy(ring, se)
    di_cv = cv2.dilate(ring, se, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    assert np.array_equal(er_np, er_cv)
    assert np.array_equal(di_np, di_cv)
    print(
        "[PASS] morphology NumPy erosion/dilation/hole-filling vs OpenCV & 5x5 checks passed."
    )


if __name__ == "__main__":
    verify_morphology_numpy()
