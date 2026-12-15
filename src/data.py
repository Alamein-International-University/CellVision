"""Data loading, 70/30 splitting, resolution/bit-depth study, and noise injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def read_rgb_gray(
    image_path: str | Path, target_size: Tuple[int, int] | None = (256, 256)
) -> Tuple[np.ndarray, np.ndarray]:
    """The ONE image reader of the project: file -> (RGB uint8, gray uint8).

    OpenCV reads BGR, so it is converted to RGB here; gray is the luminance of the
    same image. Both are resized to ``target_size`` (height, width) with area
    interpolation, keeping the data type uint8 and the range 0-255.
    """
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if target_size is not None:
        h, w = target_size
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.uint8), gray.astype(np.uint8)


def load_sample(
    sample_dir: Path,
    target_size: Tuple[int, int] | None = (256, 256),
) -> Dict[str, np.ndarray]:
    """Load one DSB 2018 sample: image via ``read_rgb_gray`` plus its instance masks."""
    sample_dir = Path(sample_dir)
    img_id = sample_dir.name
    rgb, gray = read_rgb_gray(sample_dir / "images" / f"{img_id}.png", target_size)

    mask_files = sorted((sample_dir / "masks").glob("*.png"))
    if not mask_files:
        raise FileNotFoundError(f"No masks found in: {sample_dir / 'masks'}")

    raw_shape = cv2.imread(str(mask_files[0]), cv2.IMREAD_GRAYSCALE).shape
    merged = np.zeros(raw_shape, dtype=np.uint8)
    instances = np.zeros(raw_shape, dtype=np.int32)
    for idx, m_path in enumerate(mask_files, start=1):
        inst = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
        if inst is not None:
            merged = np.maximum(merged, (inst > 0).astype(np.uint8))
            instances[inst > 0] = idx

    if target_size is not None:
        h, w = target_size
        merged = cv2.resize(merged, (w, h), interpolation=cv2.INTER_NEAREST)
        instances = cv2.resize(instances, (w, h), interpolation=cv2.INTER_NEAREST)

    return {
        "id": img_id,
        "rgb": rgb,
        "gray": gray,
        "mask": (merged > 0).astype(np.uint8),
        "instances": instances.astype(np.int32),
        "instance_count": len(mask_files),
    }


def resolve_dataset_dir(cli_value=None, config_value=None) -> Path:
    """Find the dataset folder: --data-dir, then env CSE281_DATA_DIR, then config.

    No machine-specific path is stored in the repository.
    """
    import os

    candidate = cli_value or os.environ.get("CSE281_DATA_DIR") or config_value
    if not candidate:
        raise RuntimeError(
            "Dataset folder not set. Pass --data-dir or set CSE281_DATA_DIR "
            "to the folder that contains the stage1_train image folders."
        )
    path = Path(candidate).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {path}")
    return path


def load_raw_image(
    image_path: str | Path, target_size: Tuple[int, int] | None = (256, 256)
) -> Dict[str, np.ndarray]:
    """Load a standalone image file with the same reader as the dataset samples."""
    rgb, gray = read_rgb_gray(image_path, target_size)
    return {"rgb": rgb, "gray": gray}


def create_or_load_splits(
    dataset_dir: str | Path,
    splits_path: str | Path,
    dev_ratio: float = 0.70,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Create or reload deterministic 70/30 development and test splits."""
    splits_file = Path(splits_path)
    if splits_file.exists():
        with open(splits_file, "r", encoding="utf-8") as f:
            return json.load(f)

    root = Path(dataset_dir).expanduser().resolve()
    sample_ids = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if len(sample_ids) == 0:
        raise RuntimeError(f"No sample directories found in {root}")

    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(sample_ids))
    cut = int(len(shuffled) * dev_ratio)

    splits = {
        "seed": seed,
        "total": len(shuffled),
        "dev": shuffled[:cut],
        "test": shuffled[cut:],
    }
    splits_file.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_file, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits


def reduce_resolution_and_gray_levels(
    gray: np.ndarray,
    scale_factor: float,
    bits: int,
) -> np.ndarray:
    """Downsample spatial resolution and quantize intensity to 2^bits gray levels."""
    h, w = gray.shape
    new_w = max(8, int(round(w * scale_factor)))
    new_h = max(8, int(round(h * scale_factor)))

    small = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    restored_size = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    levels = 2**bits
    step = 256 // levels
    quantized = (restored_size // step) * step
    return quantized.astype(np.uint8)


def add_controlled_noise(
    gray: np.ndarray,
    noise_type: str,
    level: float,
    seed: int = 42,
) -> np.ndarray:
    """Apply reproducible Gaussian, salt-and-pepper, speckle or Poisson noise."""
    rng = np.random.default_rng(seed)
    img_f = gray.astype(np.float64)

    if noise_type == "gaussian":
        noisy = img_f + rng.normal(0.0, level, size=img_f.shape)
    elif noise_type == "salt_pepper":
        noisy = img_f.copy()
        probs = rng.random(img_f.shape)
        noisy[probs < (level / 2.0)] = 0.0
        noisy[probs > 1.0 - (level / 2.0)] = 255.0
    elif noise_type == "speckle":
        noisy = img_f + img_f * rng.normal(0.0, level, size=img_f.shape)
    elif noise_type == "poisson":
        # ``level`` is the photon peak: a smaller peak gives stronger shot noise.
        noisy = rng.poisson(img_f / 255.0 * level) / level * 255.0
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
