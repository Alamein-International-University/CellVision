# CSE281 Course Project: Automated Cell Nuclei Segmentation (DSB 2018)

## Problem statement
Pathology and drug-screening labs need the number and size of cell nuclei in microscope
images. Counting by hand is slow and error-prone. Our classical image-processing pipeline
takes a raw fluorescence or H&E image and returns a nucleus mask, an instance label image, a
nucleus count and area measurements. A wrong output means a wrong count (merged or missed
nuclei) or a wrong area, so we report IoU, instance mAP and absolute count error.
This is a course project, not a diagnostic tool.

## Repository structure
| Folder | Content |
|---|---|
| `src/` | `data`, `metrics`, `enhancement`, `restoration`, `frequency`, `segmentation`, `morphology`, `pipeline`, `evaluate`, `run_pipeline` |
| `configs/` | `default.yaml` (paths, seeds, shared parameters, team names), `pipeline_a/b/c*.yaml` presets, `final.yaml` (written by the dev run) |
| `notebooks/` | `01_image_analysis.ipynb`, `02_results.ipynb` (read the saved results; no logic lives here) |
| `tests/` | pytest suite: NumPy vs OpenCV, hand-worked examples, split, pipelines, end-to-end |
| `app/` | Gradio live demo |
| `experiments/` | `experiment_log.csv`, `robustness_summary.csv`, `test_results/`, `figures/` |
| `report/` | IEEE report (LaTeX + PDF) |

## Exact commands (clean machine or free Colab)
```bash
git clone <repo-url> && cd <repo>
pip install -r requirements.txt
export CSE281_DATA_DIR=/path/to/stage1_train        # see data/README.md

python -m pytest -q                                  # all checks, no dataset needed
python -m src.evaluate --mode dev --reset-log        # dev split only; selects the final pipeline
python -m src.evaluate --mode test                   # held-out split, once
python -m src.run_pipeline --image path/to/image.png # final pipeline on one raw image
python app/demo_app.py                               # live demo
```
`--mode dev` logs every run (baselines, A/B/C, one-factor tuning, five ablations, 3 noise
levels x 3 seeds), writes `configs/final.yaml` with the pipeline that has the best **dev**
mAP, and never touches the test split. `--mode test` refuses to run twice unless
`--force-test` is given, so the test set is used once.

On Colab: `!pip install -r requirements.txt`, then set `os.environ["CSE281_DATA_DIR"]`
before running the commands above with `!python -m ...`. Full dev run: about 10 minutes.

## Border handling of every neighbourhood operation (identical in NumPy and library)
| Operation | Border rule | Library check |
|---|---|---|
| Convolution, mean, Gaussian, Sobel, Prewitt, Laplacian | replicate (`np.pad(mode="edge")`) | `cv2.*` with `BORDER_REPLICATE` |
| Median, max, min, midpoint, alpha-trimmed, harmonic mean | replicate | `cv2.medianBlur` / `cv2.blur` |
| Roberts (2 x 2) | replicate on bottom/right only | hand-worked example |
| Erosion, dilation, opening, closing | zero padding | `cv2.erode/dilate` with `BORDER_CONSTANT`, value 0 |
| DFT filtering | implicitly periodic (FFT) | `np.fft` |
| CLAHE, adaptive threshold | OpenCV defaults (library only, not part of the NumPy checks) | - |

## Required studies and where they are logged
`--mode dev` writes one CSV per study to `experiments/studies/` and one row per run to
`experiments/experiment_log.csv`: enhancement comparison (13 methods), smoothing under each
noise type, restoration filters per noise type / level / filter (MSE, PSNR), frequency-domain
filters at three D0 with ringing and the equivalent spatial filter, and the edge-detector
comparison (Roberts, Prewitt, Sobel, Laplacian, LoG). Hough transform and edge linking are not
used: nuclei are compact blobs, so thresholding plus watershed is the better tool (state this
in the report).

## Reproducibility
Seed 42, fixed split in `data/splits.json`, pinned versions in `requirements.txt`, one
loader (`src.data.load_sample`) and one polarity rule (`src.pipeline.normalize_polarity`)
used by every stage. Library calls (OpenCV, scikit-image, SciPy) are used only where the
spec allows them; the required operators are written in NumPy and compared with the library
in `tests/test_modules.py`.
