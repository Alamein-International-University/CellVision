"""Interactive Gradio live demo showing intermediate pipeline stages and measurements."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import json
import tempfile

import cv2
import gradio as gr
import numpy as np

from src.run_pipeline import process_single_image


def infer_demo(image_rgb: np.ndarray, pipeline_choice: str):
    if image_rgb is None:
        return None, None, None, "Please upload an image."
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(tmp.name, bgr)
        chosen = None if pipeline_choice == "Final" else pipeline_choice
        res = process_single_image(tmp.name, pipeline_name=chosen)

    enhanced = res["stages"].get("02_clahe", res["gray"])
    pred_vis = res["mask"] * 255
    overlay = res["rgb"].copy()
    edges = cv2.dilate(
        res["labels"].astype(np.int32).astype(np.float32), np.ones((3, 3))
    ) != cv2.erode(res["labels"].astype(np.float32), np.ones((3, 3)))
    overlay[edges] = (0, 255, 0)

    summary = {
        "pipeline": pipeline_choice,
        "nuclei_count": res["measurement"]["nuclei_count"],
        "total_nuclei_area_px": res["measurement"]["total_nuclei_area_px"],
        "nuclei_area_percent": res["measurement"]["nuclei_area_percent"],
        "decision": res["measurement"]["decision"],
        "timings_ms": res["timings_ms"],
    }
    return enhanced, pred_vis, overlay, json.dumps(summary, indent=2)


demo = gr.Interface(
    fn=infer_demo,
    inputs=[
        gr.Image(type="numpy", label="Upload Microscopy Image"),
        gr.Radio(["Final", "A", "B", "C"], value="Final", label="Select Pipeline"),
    ],
    outputs=[
        gr.Image(type="numpy", label="Stage 2: CLAHE Enhanced"),
        gr.Image(type="numpy", label="Final Binary Nuclei Mask"),
        gr.Image(type="numpy", label="Contour Overlay"),
        gr.Code(language="json", label="Measurements & Stage Timings"),
    ],
    title="CSE281: Cell Nuclei Segmentation & Measurement Demo",
    description=(
        "Classical image processing pipeline: polarity normalisation, CLAHE, "
        "median filter, threshold, morphology, optional watershed split."
    ),
)

if __name__ == "__main__":
    demo.launch()
