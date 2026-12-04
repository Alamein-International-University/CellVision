# CellVision — Cell Nuclei Image Segmentation (Data Science Bowl 2018)

Classical digital image processing and computer vision pipeline for instance-level cell nuclei segmentation across diverse microscopy modalities (fluorescence and brightfield histology) on the **2018 Data Science Bowl (BBBC038v1)** dataset.

---

## Project Roadmap
- [x] **Phase 1:** Dataset integrity verification, modality/polarity EDA, 2D FFT spectral profiling, and Otsu thresholding baselines.
- [x] **Phase 2:** Channel/polarity normalization, Gaussian denoising, CLAHE adaptive contrast enhancement, and scale-aware distance-transform Watershed instance splitting (with standalone runtime baseline fallback).
- [x] **Phase 3:** Stain-agnostic optical-density + LAB brightfield normalization, peak-suppression ablation study, and error analysis.
- [ ] **Phase 4:** Test set inference (`stage1_test`) and RLE submission generation.

---

## Pipeline Overview

### Phase 1: Exploratory Data Analysis & Baseline Benchmarking
- **Dataset Validation:** Verified all `670` training samples (`stage1_train`) with `0` missing masks and `0` overlapping ground-truth instance labels.
- **Modality & Scale Profiling:** Identified two primary imaging regimes—dark-background fluorescence (`n=548`) and bright-background histology (`n=122`)—spanning resolutions from `256×256` to `1040×1388` pixels.
- **Frequency Domain Analysis:** Applied zero-mean, 2D Hann-windowed Fast Fourier Transforms (FFT) with normalized radial power spectra, confirming macro-level nuclear structure below `0.05 cycles/pixel` and high-frequency sensor noise above `0.25 cycles/pixel`.
- **Competition Metric:** Implemented the exact DSB 2018 Instance Mean Average Precision (`mAP` across IoU thresholds `0.50:0.95`) alongside semantic foreground Dice.

### Phase 2: Preprocessing, Scale-Aware Watershed & Runtime Resilience
1. **Channel & Polarity Normalization:** Extracts the green channel for RGB brightfield stains and inverts bright-background images so all samples share a unified dark-background convention.
2. **Noise Suppression & Adaptive Contrast:** Applies Gaussian smoothing (`sigma=1.2`) to attenuate high-frequency sensor grain, followed by low-clip CLAHE (`clip_limit=0.008`) to recover faint nuclei without amplifying background noise.
3. **Morphological Cleanup:** Uses Otsu thresholding, hole filling (`binary_fill_holes`), resolution-scaled debris removal (`min_size = max(15, 0.02% of image area)`), and morphological opening.
4. **Scale-Aware Distance-Transform Watershed:** Computes the Euclidean Distance Transform and dynamically scales `peak_local_max` seed spacing (`adaptive_min_dist = clip(0.65 × median_equivalent_radius, 6, 22)`) to each image's median object radius, splitting clumped nuclei without shattering large single nuclei.
5. **Self-Contained Evaluation Fix:** Added an automatic fallback in the Phase 2 evaluation cell to recompute the Phase 1 Polarity-Aware Otsu baseline (`pol_otsu_map`) if missing from memory after a kernel/runtime restart, preventing `IndexError` failures during standalone cell execution.

### Phase 3: Stain-Agnostic Brightfield Normalization & Controlled Ablation Study
1. **Optical Density + CIE LAB Brightfield Representation:** Replaced single-channel brightfield extraction with a stain-agnostic blend combining Green-channel Optical Density (`0.6 × -log(G)`) and inverted CIE LAB Lightness (`0.4 × (1 - L*/100)`), capturing H&E, Giemsa, and brown DAB nuclear stains without fixed Ruifrok–Johnston stain-matrix artifacts.
2. **Controlled Ablation Diagnostics:** Evaluated Ruifrok–Johnston H&E color deconvolution (`rgb2hed`) and morphological `h_maxima` peak suppression (`h_rel` $\in \{0.08, 0.12, 0.18, 0.25\}$) against the Phase 2 baseline. While `h_maxima` prevented over-splitting on isolated elongated nuclei, it over-merged dense fluorescence clusters (`0.4849` $\rightarrow$ `0.4095` mAP), whereas `OD + LAB` paired with scale-aware Watershed improved bright-background segmentation without regressing dark-background performance.

---

## Benchmark Results (`stage1_train`, n = 670)

| Pipeline Stage | Overall mAP (`0.50:0.95`) | Dark-BG mAP (`n=548`) | Bright-BG mAP (`n=122`) | Semantic Dice |
| :--- | :---: | :---: | :---: | :---: |
| **Phase 1 — Polarity-Aware Otsu Baseline** | `0.4027` | `0.4578` | `0.1549` | `0.8185` |
| **Phase 2 — CLAHE + Scale-Aware Watershed** | `0.4335` (`+0.0309`) | `0.4849` (`+0.0271`) | `0.2026` (`+0.0477`) | `0.8617` |
| **Phase 3 — OD+LAB Stain Norm + Watershed** | **`0.4371`** (`+0.0344`) | **`0.4849`** (`+0.0271`) | **`0.2223`** (`+0.0674`) | **`0.8635`** |

### Key Takeaways & Next Steps
- **Scale invariance matters:** Replacing a fixed `7px` peak distance (`0.3391` mAP) with an adaptive radius-scaled peak distance (`0.4335` mAP) eliminated over-segmentation on high-resolution images while preserving dense cluster separation.
- **Stain-agnostic brightfield gain:** Blending Green-channel Optical Density with CIE LAB inverted lightness raised bright-background mAP by **`+43.5%` relative** over the Phase 1 baseline (`0.1549` $\rightarrow$ `0.2223`) and outperformed fixed H&E deconvolution (`0.1884` mAP) across mixed histological stains.
- **Next Step (Phase 4):** Run the locked Phase 3 pipeline across `stage1_test` (`n=65`) and export a verified Run-Length Encoded (`submission.csv`) file.

---

## Repository Structure
```text
CellVision/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── notebooks/
    └── nuclei_segmentation_pipeline.ipynb
```

---

## Setup & Usage
1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/GeorgeA0/CellVision.git
   cd CellVision
   pip install -r requirements.txt
   ```
2. **Download the dataset:**
   Download `stage1_train` (and `stage1_test` for Phase 4) from the [2018 Data Science Bowl (BBBC038v1)](https://bbbc.broadinstitute.org/BBBC038) and place it in the project root directory.
3. **Run the pipeline:**
   Open and execute `notebooks/nuclei_segmentation_pipeline.ipynb` in Jupyter or Google Colab.

---

## Dataset Citation
> Caicedo, J.C., Goodman, A., Karhohs, K.W. et al. *Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl.* Nature Methods 16, 1247–1253 (2019). Released under the **CC0 1.0 Universal (Public Domain)** license.
