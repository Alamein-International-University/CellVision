"""Single CLI entry point: process one raw microscopy image and output mask + metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import yaml

from src.data import load_raw_image
from src.pipeline import run_named_pipeline


def load_pipeline_settings(config_path: str | Path, pipeline_name: str | None):
    """Return (pipeline letter, parameter dict) for a run.

    With no pipeline given, the team's selected final pipeline in
    ``configs/final.yaml`` is used (Pipeline C if that file does not exist yet).
    """
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    final_path = Path(cfg["paths"]["final_config"])
    if pipeline_name is None and final_path.exists():
        with open(final_path, "r", encoding="utf-8") as handle:
            final = yaml.safe_load(handle)
        return final["pipeline"], final["params"], cfg
    return (pipeline_name or "C").upper(), dict(cfg["pipeline_c"]), cfg


def process_single_image(
    image_path: str | Path,
    config_path: str | Path = "configs/default.yaml",
    pipeline_name: str | None = None,
) -> dict:
    """Run a pipeline on a raw image file and return mask, labels, stages, measurements."""
    name, params, cfg = load_pipeline_settings(config_path, pipeline_name)
    target_size = tuple(cfg["preprocessing"]["target_size"])
    loaded = load_raw_image(image_path, target_size=target_size)
    res = run_named_pipeline(name, loaded["gray"], params)
    res["rgb"] = loaded["rgb"]
    res["gray"] = loaded["gray"]
    res["pipeline"] = name
    return res


def main() -> None:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description="Run the nuclei pipeline on one image.")
    parser.add_argument("--image", required=True, help="Path to input PNG/JPG image.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--pipeline",
        choices=["A", "B", "C"],
        default=None,
        help="default: the final pipeline selected on the dev set",
    )
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    res = process_single_image(args.image, args.config, args.pipeline)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    mask_path = out_dir / f"{stem}_mask.png"
    cv2.imwrite(str(mask_path), res["mask"] * 255)

    report = {
        "image": str(args.image),
        "pipeline": res["pipeline"],
        "measurement": {k: v for k, v in res["measurement"].items() if k != "objects"},
        "timings_ms": res["timings_ms"],
    }
    with open(out_dir / f"{stem}_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved mask to {mask_path}")


if __name__ == "__main__":
    main()
