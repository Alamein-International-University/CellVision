"""End-to-end checks on a small synthetic dataset."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import data, evaluate
from src.pipeline import baseline_simple, run_named_pipeline
from src.run_pipeline import process_single_image

with open(Path(__file__).resolve().parents[1] / "configs/default.yaml") as handle:
    CFG = yaml.safe_load(handle)
CFG["degradation"]["gaussian_sigmas"] = [10.0, 25.0, 45.0]


def test_split_is_deterministic_and_disjoint(synthetic_dir, tmp_path):
    """The 70/30 split is reproducible, disjoint and covers every image."""
    a = data.create_or_load_splits(synthetic_dir, tmp_path / "a.json", 0.7, 42)
    b = data.create_or_load_splits(synthetic_dir, tmp_path / "b.json", 0.7, 42)
    assert a == b
    assert not set(a["dev"]) & set(a["test"])
    assert len(a["dev"]) + len(a["test"]) == 24


def test_loader_returns_instances(synthetic_dir):
    """One loader gives RGB uint8, a union mask and an instance label image."""
    sample = data.load_sample(synthetic_dir / "img01")
    assert sample["rgb"].dtype == np.uint8 and sample["rgb"].shape == (256, 256, 3)
    assert sample["instances"].max() >= 1 and set(np.unique(sample["mask"])) <= {0, 1}


def test_dataset_path_has_no_personal_default(monkeypatch):
    """Without a path the loader raises a clear error instead of using a user folder."""
    monkeypatch.delenv("CSE281_DATA_DIR", raising=False)
    with pytest.raises(RuntimeError):
        data.resolve_dataset_dir(None, None)


def test_all_pipelines_run_and_label(synthetic_dir):
    """Pipelines A, B, C and C+watershed return masks, labels and measurements."""
    sample = data.load_sample(synthetic_dir / "img01")
    for name, extra in (("A", {}), ("B", {}), ("C", {}), ("C", {"split": "watershed"})):
        res = run_named_pipeline(name, sample["gray"], {**CFG["pipeline_c"], **extra})
        assert res["mask"].shape == sample["gray"].shape
        assert res["labels"].max() >= 1 and res["measurement"]["nuclei_count"] >= 1
    assert baseline_simple(sample["gray"]).shape == sample["gray"].shape


def test_ablation_flags_change_the_pipeline(synthetic_dir):
    """use_clahe=False and use_median=False really skip those stages."""
    gray = data.load_sample(synthetic_dir / "img02")["gray"]
    full = run_named_pipeline("C", gray, CFG["pipeline_c"])["stages"]
    no_clahe = run_named_pipeline("C", gray, {**CFG["pipeline_c"], "use_clahe": False})
    no_med = run_named_pipeline("C", gray, {**CFG["pipeline_c"], "use_median": False})
    assert np.array_equal(
        no_clahe["stages"]["02_clahe"], no_clahe["stages"]["01_polarity_norm"]
    )
    assert np.array_equal(no_med["stages"]["03_median"], full["02_clahe"])


def test_dev_run_selects_final_and_test_runs_once(synthetic_dir, tmp_path, monkeypatch):
    """Dev mode logs 5 ablations + 9 robustness runs, selects a pipeline; test runs once."""
    monkeypatch.chdir(tmp_path)
    samples = [data.load_sample(synthetic_dir / f"img{i:02d}") for i in range(0, 16)]
    log = tmp_path / "log.csv"
    final = evaluate.run_dev_experiments(samples, CFG, log, tmp_path / "final.yaml")
    rows = log.read_text().splitlines()
    assert sum(r.startswith("ABL-") for r in rows) == 5
    assert sum(r.startswith("ROB-") for r in rows) == 9
    assert "George Amir" in log.read_text()
    assert (
        yaml.safe_load((tmp_path / "final.yaml").read_text())["pipeline"] == final["pipeline"]
    )
    best = max(final["dev_scores"], key=lambda k: final["dev_scores"][k]["mean_map"])
    assert final["label"] == best
    test = [data.load_sample(synthetic_dir / f"img{i:02d}") for i in range(16, 24)]
    evaluate.evaluate_held_out_test(test, final, tmp_path / "test_results")
    summary = json.loads((tmp_path / "test_results/test_summary.json").read_text())
    assert summary["test_count"] == 8
    assert len(list((tmp_path / "test_results/failures").glob("*.png"))) == 8


def test_single_image_entry_point(synthetic_dir):
    """The CLI function works on a raw image file and reports stage timings."""
    image = next((synthetic_dir / "img03" / "images").glob("*.png"))
    out = process_single_image(image, pipeline_name="C")
    assert out["measurement"]["nuclei_count"] >= 1
    assert "total" in out["timings_ms"]
