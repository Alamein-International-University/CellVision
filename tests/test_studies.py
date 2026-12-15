"""The required comparison studies run, return the expected tables and are logged."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import data, studies
from src.data import add_controlled_noise

with open(Path(__file__).resolve().parents[1] / "configs/default.yaml") as handle:
    CFG = yaml.safe_load(handle)


def _samples(synthetic_dir, n=4):
    return [data.load_sample(synthetic_dir / f"img{i:02d}") for i in range(n)]


def test_poisson_noise_is_stronger_for_smaller_peak():
    """Poisson (shot) noise grows as the photon peak shrinks and is reproducible."""
    img = np.full((64, 64), 128, np.uint8)
    weak = add_controlled_noise(img, "poisson", 60.0, 1).astype(float).std()
    strong = add_controlled_noise(img, "poisson", 8.0, 1).astype(float).std()
    assert strong > weak
    assert np.array_equal(
        add_controlled_noise(img, "poisson", 8.0, 1),
        add_controlled_noise(img, "poisson", 8.0, 1),
    )


def test_all_studies_run_and_are_logged(synthetic_dir, tmp_path):
    """Every study returns a table; each row is written to the experiment log."""
    cfg = {**CFG, "degradation": {**CFG["degradation"], "study_images": 4}}
    log = tmp_path / "log.csv"
    tables = studies.run_all_studies(
        _samples(synthetic_dir),
        cfg,
        tmp_path / "studies",
        log,
        {k: "t" for k in ["ENH", "SMO", "RES", "FRQ", "EDG"]},
    )
    assert set(tables) == {
        "enhancement",
        "smoothing_vs_noise",
        "restoration",
        "frequency",
        "edge_detectors",
    }
    res = tables["restoration"]
    assert set(res["noise"]) == {"gaussian", "salt_pepper", "speckle", "poisson"}
    assert res["level"].nunique() >= 3 and {"mse", "psnr"} <= set(res.columns)
    assert {"median", "max", "min", "midpoint", "alpha_trimmed"} <= set(res["filter"])
    assert len(tables["enhancement"]) == 13
    assert set(tables["smoothing_vs_noise"]["filter"]) >= {
        "mean_3x3",
        "gaussian_5x5",
        "median_3x3",
    }
    assert tables["frequency"]["d0"].nunique() == 3
    assert len(tables["edge_detectors"]) == 5
    logged = pd.read_csv(log)
    assert logged["run_id"].str.startswith(("ENH", "SMO", "RES", "FRQ", "EDG")).all()


def test_median_beats_mean_on_salt_and_pepper(synthetic_dir):
    """Order-statistic filtering wins under impulse noise (course expectation)."""
    table = studies.smoothing_noise_study(
        _samples(synthetic_dir), CFG["degradation"]["levels"]
    )
    sp = table[table["noise"] == "salt_pepper"].set_index("filter")["psnr"]
    assert sp["median_3x3"] > sp["mean_3x3"]
