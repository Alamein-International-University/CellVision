"""Shared fixture: a tiny synthetic DSB-style dataset (never used for reported results)."""

import cv2
import numpy as np
import pytest


def make_sample(root, name, bright, seed, size=200):
    """Write one synthetic image with per-nucleus masks in the DSB folder layout."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[:size, :size]
    gray = np.full((size, size), 225.0 if bright else 15.0)
    taken = np.zeros((size, size), bool)
    masks = []
    for _ in range(rng.randint(6, 14)):
        cy, cx = rng.randint(20, size - 20, 2)
        radius = rng.randint(8, 14)
        mask = ((yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2) & ~taken
        if mask.sum() < 40:
            continue
        taken |= mask
        masks.append(mask)
        gray[mask] = 100.0 if bright else rng.randint(110, 230)
    gray = np.clip(gray + rng.normal(0, 5, gray.shape), 0, 255).astype(np.uint8)
    (root / name / "images").mkdir(parents=True)
    (root / name / "masks").mkdir()
    cv2.imwrite(str(root / name / "images" / f"{name}.png"), gray)
    for idx, mask in enumerate(masks):
        cv2.imwrite(str(root / name / "masks" / f"m{idx}.png"), mask.astype(np.uint8) * 255)


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    """Folder with 24 synthetic samples (every 4th has a bright background)."""
    root = tmp_path_factory.mktemp("stage1_train")
    for i in range(24):
        make_sample(root, f"img{i:02d}", bright=(i % 4 == 0), seed=i)
    return root
