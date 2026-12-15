"""Every NumPy implementation is compared with OpenCV and checked on hand-worked patches."""

import numpy as np

from src import enhancement, frequency, metrics, morphology, restoration, segmentation


def test_metrics_hand_worked():
    """MSE, PSNR, IoU and instance mAP match values worked out by hand."""
    metrics.verify_hand_worked_examples()


def test_enhancement_matches_opencv():
    """Histogram equalisation, mean and Gaussian filters equal the OpenCV result."""
    enhancement.verify_enhancement_numpy()


def test_restoration_matches_opencv():
    """Median and order-statistic filters equal the OpenCV result."""
    restoration.verify_restoration_numpy()


def test_frequency_matches_numpy_fft():
    """DFT and Butterworth filter agree with np.fft."""
    frequency.verify_frequency_numpy()


def test_segmentation_matches_opencv():
    """Sobel and Otsu equal OpenCV; watershed separates two touching discs."""
    segmentation.verify_segmentation_numpy()


def test_morphology_matches_opencv():
    """Erosion, dilation and hole filling equal OpenCV on 5x5 examples."""
    morphology.verify_morphology_numpy()


def test_map_penalises_merged_nuclei():
    """Merging two nuclei into one object lowers mAP although the union mask is equal."""
    gt = np.zeros((10, 20), np.int32)
    gt[2:8, 1:9] = 1
    gt[2:8, 11:19] = 2
    merged = np.zeros_like(gt)
    merged[2:8, 1:19] = 1
    assert metrics.compute_dsb_map(gt, gt) == 1.0
    assert metrics.compute_dsb_map(gt, merged) < 0.2
    assert metrics.compute_iou(merged > 0, gt > 0) > 0.8


def test_roberts_keeps_size_and_matches_hand_example():
    """Roberts on [[10, 20], [30, 40]]: g1 = 10 - 40 = -30, g2 = 20 - 30 = -10."""
    patch = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    out = segmentation.roberts_gradient_numpy(patch)
    assert out.shape == patch.shape
    assert np.isclose(out[0, 0], np.hypot(30, 10))
