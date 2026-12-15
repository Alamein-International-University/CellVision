"""Experiment runner, ablations, final-pipeline selection and one-shot test evaluation.

Order of work (each step only uses the development split until the last one):

1. ``--mode dev``  runs baselines, Pipelines A/B/C, one-factor tuning, five
   ablations and the 3 x 3 robustness study, logs every run, then SELECTS the final
   pipeline by development mAP and writes ``configs/final.yaml``.
2. ``--mode test`` scores the baselines and the selected pipeline on the held-out
   test split exactly once and writes the per-image table and failure analysis.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.data import (  # noqa: E402
    add_controlled_noise,
    create_or_load_splits,
    load_sample,
    resolve_dataset_dir,
)
from src.frequency import frequency_filter_numpy  # noqa: E402
from src.metrics import (  # noqa: E402
    compute_count_error,
    compute_dsb_map,
    compute_iou,
    compute_psnr,
)
from src.pipeline import (  # noqa: E402
    baseline_simple,
    baseline_trivial,
    connected_labels,
    run_named_pipeline,
)
from src.restoration import median_filter_numpy  # noqa: E402

LOG_HEADER = [
    "run_id",
    "date",
    "author",
    "pipeline",
    "stage",
    "method",
    "parameters",
    "seed",
    "time_sec",
    "mean_iou",
    "std_iou",
    "mean_map",
    "mean_count_err",
    "mean_psnr",
]
Sample = Dict[str, Any]
SegFn = Callable[[np.ndarray], Any]


# --------------------------------------------------------------------------
# Logging helpers
# --------------------------------------------------------------------------
def append_experiment_row(log_path: Path, row: Dict[str, Any]) -> None:
    """Append one reproducible experiment entry to the experiment log CSV."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def as_result(output: Any) -> Dict[str, Any]:
    """Accept a mask (baselines) or a pipeline result dict; return a result dict."""
    if isinstance(output, dict):
        return output
    return {"mask": output, "labels": connected_labels(output), "timings_ms": {}}


def pipeline_fn(name: str, params: Dict[str, Any]) -> SegFn:
    """Build a function gray -> result dict for Pipeline ``name`` with ``params``."""
    return lambda gray: run_named_pipeline(name, gray, params)


def score_sample(sample: Sample, result: Dict[str, Any]) -> Dict[str, float]:
    """IoU of the union mask, instance mAP and absolute count error of one image."""
    labels = result["labels"]
    pred_count = int(len(np.unique(labels[labels > 0])))
    return {
        "iou": compute_iou(result["mask"], sample["mask"]),
        "map": compute_dsb_map(sample["instances"], labels),
        "count_err": abs(pred_count - int(sample["instance_count"])),
        "pred_count": pred_count,
    }


def evaluate_fn(samples: List[Sample], fn: SegFn) -> Dict[str, Any]:
    """Run ``fn`` on every sample; return per-image scores and total seconds."""
    start = time.perf_counter()
    rows = [score_sample(s, as_result(fn(s["gray"]))) for s in samples]
    return {"rows": rows, "seconds": time.perf_counter() - start}


def summarize_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """Mean/std of IoU, mean mAP and mean count error."""
    ious = [r["iou"] for r in rows]
    return {
        "mean_iou": float(np.mean(ious)),
        "std_iou": float(np.std(ious)),
        "mean_map": float(np.mean([r["map"] for r in rows])),
        "mean_count_err": float(np.mean([r["count_err"] for r in rows])),
    }


# --------------------------------------------------------------------------
# Failure analysis helpers
# --------------------------------------------------------------------------
def categorize_failure(
    gray: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    gt_count: int,
    pred_count: int,
) -> str:
    """Assign an interpretable failure category for worst-performing test images."""
    if float(np.std(gray)) < 18.0:
        return "low_contrast"
    if (
        gt_count > 0
        and pred_count < 0.6 * gt_count
        and (np.sum(pred_mask) > 0.7 * np.sum(gt_mask))
    ):
        return "touching_merged_nuclei"
    if np.sum(pred_mask) > 1.6 * max(1, np.sum(gt_mask)):
        return "uneven_illumination_overseg"
    if np.sum(pred_mask) < 0.4 * max(1, np.sum(gt_mask)):
        return "faint_nuclei_underseg"
    return "boundary_scale_mismatch"


def save_side_by_side(
    sample: Sample, stages: Dict[str, np.ndarray], pred_mask: np.ndarray, out_path: Path
) -> None:
    """Save intermediate stage strip + GT vs Predicted mask comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panels = (
        [("Input RGB", sample["rgb"])]
        + [(k, v) for k, v in stages.items()]
        + [("GT Mask", sample["mask"] * 255), ("Pred Mask", pred_mask * 255)]
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.2))
    for ax, (title, img) in zip(axes, panels):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Development experiments
# --------------------------------------------------------------------------
def run_dev_experiments(
    samples: List[Sample], cfg: Dict[str, Any], log_path: Path, final_path: Path
) -> Dict[str, Any]:
    """Run every logged development experiment, then select the final pipeline."""
    today = dt.date.today().isoformat()
    base = dict(cfg["pipeline_c"])
    team = cfg.get("team", {})

    def author(member: int) -> str:
        return team.get(f"member{member}", f"Member{member}")

    def run(run_id, member, pipe, stage, method, params, fn, seed=42) -> Dict[str, float]:
        out = evaluate_fn(samples, fn)
        summary = summarize_rows(out["rows"])
        append_experiment_row(
            log_path,
            {
                "run_id": run_id,
                "date": today,
                "author": author(member),
                "pipeline": pipe,
                "stage": stage,
                "method": method,
                "parameters": params,
                "seed": seed,
                "time_sec": round(out["seconds"], 3),
                "mean_iou": round(summary["mean_iou"], 4),
                "std_iou": round(summary["std_iou"], 4),
                "mean_map": round(summary["mean_map"], 4),
                "mean_count_err": round(summary["mean_count_err"], 2),
                "mean_psnr": "N/A",
            },
        )
        return summary

    run("EXP-001", 2, "Baseline-1", "threshold", "fixed_127", "thresh=127", baseline_trivial)
    run(
        "EXP-002", 2, "Baseline-2", "threshold+morph", "otsu+open3", "ksize=3", baseline_simple
    )

    candidates = {
        "A": ("A", dict(base)),
        "B": ("B", {**base, "adaptive_block": 75}),
        "C": ("C", {**base, "threshold_method": "otsu", "use_morphology": True}),
        "C+watershed": ("C", {**base, "threshold_method": "otsu", "split": "watershed"}),
    }
    members = {"A": 3, "B": 5, "C": 1, "C+watershed": 1}
    details = {
        "A": ("enhancement+seg", "clahe+otsu", "clip=2.0"),
        "B": ("rest+adaptive", "clahe+med3+adap", "block=75,c=-5"),
        "C": ("full", "clahe+med3+otsu+morph", "otsu+ellipse3"),
        "C+watershed": ("full+split", "clahe+med3+otsu+morph+watershed", "min_dist=5"),
    }
    dev_scores = {}
    for idx, (key, (pname, params)) in enumerate(candidates.items(), start=3):
        stage, method, text = details[key]
        dev_scores[key] = run(
            f"EXP-{idx:03d}",
            members[key],
            f"Pipeline-{key}",
            stage,
            method,
            text,
            pipeline_fn(pname, params),
        )
    c_params = candidates["C"][1]

    for idx, k in enumerate([3, 5, 7], start=7):
        mod = {**c_params, "median_ksize": k}
        run(
            f"EXP-{idx:03d}",
            3,
            "Tune-Kernel",
            "restoration",
            "median",
            f"ksize={k}",
            pipeline_fn("C", mod),
        )
    for idx, tm in enumerate(["global", "otsu", "adaptive"], start=10):
        mod = {**c_params, "threshold_method": tm, "adaptive_block": 75}
        run(
            f"EXP-{idx:03d}",
            5,
            "Tune-Threshold",
            "segmentation",
            tm,
            f"method={tm}",
            pipeline_fn("C", mod),
        )
    shapes = [("ellipse", 3), ("ellipse", 5), ("ellipse", 7), ("rect", 3)]
    for idx, (sh, ks) in enumerate(shapes, start=13):
        mod = {**c_params, "morph_shape": sh, "morph_ksize": ks}
        run(
            f"EXP-{idx:03d}",
            6,
            "Tune-Morph",
            "morphology",
            sh,
            f"shape={sh},ksize={ks}",
            pipeline_fn("C", mod),
        )

    for idx, d0 in enumerate([25.0, 45.0, 70.0], start=17):
        psnr_bw, psnr_med = [], []
        for s in samples[:60]:
            noisy = add_controlled_noise(s["gray"], "gaussian", 25.0, seed=42)
            rec_bw, _, _ = frequency_filter_numpy(noisy, "butterworth", d0=d0, order=2)
            psnr_bw.append(compute_psnr(s["gray"], rec_bw))
            psnr_med.append(compute_psnr(s["gray"], median_filter_numpy(noisy, 3)))
        row = {key: "N/A" for key in LOG_HEADER}
        row.update(
            run_id=f"EXP-{idx:03d}",
            date=today,
            author=author(4),
            pipeline="Tune-Freq-D0",
            stage="frequency",
            method="butterworth_lpf",
            parameters=f"D0={d0},order=2,sigma=25",
            seed=42,
            time_sec=0.0,
            mean_psnr=f"bw={np.mean(psnr_bw):.2f}dB / med={np.mean(psnr_med):.2f}dB",
        )
        append_experiment_row(log_path, row)

    ablations = [
        (
            "ABL-001",
            3,
            "Ablation-NoCLAHE",
            "enhancement",
            "none",
            "use_clahe=False",
            {"use_clahe": False},
        ),
        (
            "ABL-002",
            5,
            "Ablation-AdaptiveVsOtsu",
            "segmentation",
            "adaptive_75",
            "block=75,c=-5",
            {"threshold_method": "adaptive", "adaptive_block": 75},
        ),
        (
            "ABL-003",
            6,
            "Ablation-NoMorphology",
            "morphology",
            "none",
            "use_morphology=False",
            {"use_morphology": False},
        ),
        (
            "ABL-004",
            4,
            "Ablation-NoMedian",
            "restoration",
            "none",
            "use_median=False",
            {"use_median": False},
        ),
        (
            "ABL-005",
            6,
            "Ablation-Watershed",
            "splitting",
            "watershed",
            "min_dist=5",
            {"split": "watershed"},
        ),
    ]
    for run_id, member, pipe, stage, method, text, override in ablations:
        run(
            run_id,
            member,
            pipe,
            stage,
            method,
            text,
            pipeline_fn("C", {**c_params, **override}),
        )

    from src.studies import run_all_studies

    run_all_studies(
        samples,
        cfg,
        log_path.parent / "studies",
        log_path,
        {
            "ENH": author(3),
            "SMO": author(3),
            "RES": author(4),
            "FRQ": author(4),
            "EDG": author(5),
        },
    )

    best_key = max(
        dev_scores, key=lambda k: (dev_scores[k]["mean_map"], dev_scores[k]["mean_iou"])
    )
    best_name, best_params = candidates[best_key]
    final = {
        "pipeline": best_name,
        "label": best_key,
        "selected_by": "highest mean instance mAP on the development split",
        "dev_scores": {
            k: {m: round(v, 4) for m, v in s.items()} for k, s in dev_scores.items()
        },
        "params": best_params,
    }
    with open(final_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(final, handle, sort_keys=False)
    print(f"[SELECTED] final pipeline = {best_key} (written to {final_path})")

    run_robustness(samples, final, cfg, log_path, author(1), today)
    return final


def run_robustness(samples, final, cfg, log_path, author_name, today) -> None:
    """3 Gaussian noise levels x 3 seeds for the final pipeline; mean +/- std table."""
    sigmas = cfg["degradation"]["gaussian_sigmas"]
    seeds = cfg["degradation"]["seeds"]
    summary_rows = []
    counter = 1
    for sigma in sigmas:
        values = []
        for seed in seeds:
            fn = pipeline_fn(final["pipeline"], final["params"])
            noisy_fn = lambda g, sg=sigma, sd=seed: fn(
                add_controlled_noise(g, "gaussian", sg, seed=sd)
            )  # noqa: E731
            out = evaluate_fn(samples, noisy_fn)
            res = summarize_rows(out["rows"])
            values.append(res)
            append_experiment_row(
                log_path,
                {
                    "run_id": f"ROB-{counter:03d}",
                    "date": today,
                    "author": author_name,
                    "pipeline": f"Robustness-{final['label']}",
                    "stage": "full",
                    "method": "gaussian_noise",
                    "parameters": f"sigma={sigma}",
                    "seed": seed,
                    "time_sec": round(out["seconds"], 3),
                    "mean_iou": round(res["mean_iou"], 4),
                    "std_iou": round(res["std_iou"], 4),
                    "mean_map": round(res["mean_map"], 4),
                    "mean_count_err": round(res["mean_count_err"], 2),
                    "mean_psnr": "N/A",
                },
            )
            counter += 1
        summary_rows.append(
            {
                "sigma": sigma,
                "iou_mean": np.mean([v["mean_iou"] for v in values]),
                "iou_std_over_seeds": np.std([v["mean_iou"] for v in values]),
                "map_mean": np.mean([v["mean_map"] for v in values]),
                "map_std_over_seeds": np.std([v["mean_map"] for v in values]),
            }
        )
    out_csv = log_path.parent / "robustness_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


# --------------------------------------------------------------------------
# Held-out test evaluation (once)
# --------------------------------------------------------------------------
def evaluate_held_out_test(
    test_samples: List[Sample], final: Dict[str, Any], out_dir: Path
) -> None:
    """Score baselines and the selected final pipeline once; analyse the 20 worst."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = pipeline_fn(final["pipeline"], final["params"])
    records, timing_sums = [], {}

    for s in test_samples:
        b1 = score_sample(s, as_result(baseline_trivial(s["gray"])))
        b2 = score_sample(s, as_result(baseline_simple(s["gray"])))
        res = as_result(fn(s["gray"]))
        sc = score_sample(s, res)
        for stage, ms in res.get("timings_ms", {}).items():
            timing_sums[stage] = timing_sums.get(stage, 0.0) + ms
        cat = categorize_failure(
            s["gray"], s["mask"], res["mask"], s["instance_count"], sc["pred_count"]
        )
        records.append(
            {
                "id": s["id"],
                "gt_count": s["instance_count"],
                "pred_count": sc["pred_count"],
                "abs_count_err": sc["count_err"],
                "iou_baseline1": round(b1["iou"], 4),
                "iou_baseline2": round(b2["iou"], 4),
                "iou_final": round(sc["iou"], 4),
                "map_baseline1": round(b1["map"], 4),
                "map_baseline2": round(b2["map"], 4),
                "map_final": round(sc["map"], 4),
                "count_err_baseline2": b2["count_err"],
                "failure_category": cat,
                "sample": s,
                "result": res,
            }
        )

    records.sort(key=lambda r: r["map_final"])
    n = len(records)

    def stats(key: str) -> Dict[str, float]:
        vals = [r[key] for r in records]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    summary = {
        "test_count": n,
        "final_pipeline": final["label"],
        "iou": {k: stats(f"iou_{k}") for k in ("baseline1", "baseline2", "final")},
        "map": {k: stats(f"map_{k}") for k in ("baseline1", "baseline2", "final")},
        "best_image": {"id": records[-1]["id"], "map": records[-1]["map_final"]},
        "worst_image": {"id": records[0]["id"], "map": records[0]["map_final"]},
        "mean_abs_count_error_final": round(
            float(np.mean([r["abs_count_err"] for r in records])), 2
        ),
        "mean_abs_count_error_baseline2": round(
            float(np.mean([r["count_err_baseline2"] for r in records])), 2
        ),
        "mean_stage_ms": {k: round(v / n, 3) for k, v in timing_sums.items()},
    }
    with open(out_dir / "test_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    names = {
        "baseline1": "Baseline 1 (threshold 127)",
        "baseline2": "Baseline 2 (Otsu + open)",
        "final": f"Final pipeline ({final['label']})",
    }
    lines = ["| Method | IoU mean +/- std | mAP mean +/- std |", "|---|---|---|"]
    for key, label in names.items():
        i, m = summary["iou"][key], summary["map"][key]
        lines.append(
            f"| {label} | {i['mean']:.4f} +/- {i['std']:.4f} | "
            f"{m['mean']:.4f} +/- {m['std']:.4f} |"
        )
    lines.append(
        f"\nMean absolute count error (final): "
        f"{summary['mean_abs_count_error_final']}; "
        f"(Baseline 2): {summary['mean_abs_count_error_baseline2']}"
    )
    (out_dir / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fields = [
        "id",
        "gt_count",
        "pred_count",
        "abs_count_err",
        "iou_baseline1",
        "iou_baseline2",
        "iou_final",
        "map_baseline1",
        "map_baseline2",
        "map_final",
        "failure_category",
    ]
    with open(
        out_dir / "test_per_image_metrics.csv", "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in fields})

    worst = records[: min(20, n)]
    counts: Dict[str, int] = {}
    for rank, r in enumerate(worst, start=1):
        counts[r["failure_category"]] = counts.get(r["failure_category"], 0) + 1
        save_side_by_side(
            r["sample"],
            r["result"]["stages"],
            r["result"]["mask"],
            out_dir / "failures" / f"worst_{rank:02d}_{r['id']}_map_{r['map_final']:.3f}.png",
        )
    with open(out_dir / "failure_summary.json", "w", encoding="utf-8") as handle:
        json.dump(counts, handle, indent=2)
    print(
        f"[DONE] Held-out test evaluation saved to {out_dir}:\n{json.dumps(summary, indent=2)}"
    )


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run CSE281 experiments and test evaluation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="folder with the stage1_train image folders (or set CSE281_DATA_DIR)",
    )
    parser.add_argument("--mode", choices=["dev", "test", "all"], default="all")
    parser.add_argument(
        "--reset-log",
        action="store_true",
        help="delete the existing experiment log before the dev run",
    )
    parser.add_argument(
        "--force-test",
        action="store_true",
        help="allow a second test-set evaluation (the test set is used once)",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    data_dir = resolve_dataset_dir(args.data_dir, cfg["paths"].get("dataset_dir"))
    splits = create_or_load_splits(
        data_dir,
        cfg["paths"]["splits_file"],
        cfg["project"]["dev_ratio"],
        cfg["project"]["seed"],
    )
    size = tuple(cfg["preprocessing"]["target_size"])
    log_path = Path(cfg["paths"]["experiment_log"])
    final_path = Path(cfg["paths"]["final_config"])

    if args.mode in ("dev", "all"):
        if log_path.exists():
            if not args.reset_log:
                raise SystemExit(f"{log_path} exists. Re-run with --reset-log to replace it.")
            log_path.unlink()
        dev = [load_sample(data_dir / sid, size) for sid in splits["dev"]]
        final = run_dev_experiments(dev, cfg, log_path, final_path)
    else:
        final = None

    if args.mode in ("test", "all"):
        out_dir = Path("experiments/test_results")
        if (out_dir / "test_summary.json").exists() and not args.force_test:
            raise SystemExit(
                "Test results already exist: the test set is used once. "
                "Use --force-test only if the report will say so."
            )
        if final is None:
            with open(final_path, "r", encoding="utf-8") as handle:
                final = yaml.safe_load(handle)
        test = [load_sample(data_dir / sid, size) for sid in splits["test"]]
        evaluate_held_out_test(test, final, out_dir)


if __name__ == "__main__":
    main()
