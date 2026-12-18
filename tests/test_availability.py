"""
Wind availability filter (issue 14): the stopped-turbine mask, and the guarantee that
availability_filter='none' reproduces the existing runs' columns and split exactly.

The regression tests need the EDP/PVOD datasets and the RE1 run logs; they are skipped
when either is missing.
"""

import pickle

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from config.constants import Paths
from data.dataset import SolarDataset, WindDataset

RE1_DIR = Paths.LOGS / "renewables" / "re1"


def _frame(rows):
    return pd.DataFrame(
        rows, columns=["Ambient Wind Speed", "Blade Pitch Angle", "Rotor RPM"]
    )


def test_wind_mask_keeps_weather_driven_stops_and_drops_feathered_rotor():
    df = _frame(
        [
            (28.0, 86.0, 0.0),  # storm shutdown above cut-out -> available
            (2.5, 86.0, 0.0),  # low-wind idling below cut-in -> available
            (10.0, 86.0, 0.0),  # feathered, standing rotor at 10 m/s -> stopped
            (10.0, 1.0, 14.0),  # normal operation -> available
            (10.0, 0.0, 0.5),  # rotor standing at fine pitch -> stopped
            (10.0, 70.0, 5.0),  # feathered but still turning -> stopped
        ]
    )
    mask = WindDataset({"asset_id": "T01"}).get_availability_mask(df)
    assert mask.tolist() == [True, True, False, True, False, False]
    assert mask.index.equals(df.index)


def test_wind_mask_thresholds_come_from_config():
    df = _frame([(10.0, 50.0, 14.0)])
    default = WindDataset({"asset_id": "T01"})
    strict = WindDataset({"asset_id": "T01", "availability": {"pitch_stop": 40.0}})
    assert default.get_availability_mask(df).tolist() == [True]
    assert strict.get_availability_mask(df).tolist() == [False]
    assert strict.availability_thresholds["cut_in"] == 4.0


def test_pv_mask_is_all_true():
    df = pd.DataFrame({"x": np.arange(5)}, index=np.arange(10, 15))
    mask = SolarDataset({"asset_id": "0"}).get_availability_mask(df)
    assert mask.all() and mask.index.equals(df.index)


def _existing_run(name):
    run_dir = RE1_DIR / name
    if not (run_dir / "exp_args.pkl").exists():
        pytest.skip(f"Run logs not available: {run_dir}")
    with open(run_dir / "exp_args.pkl", "rb") as f:
        cfg = pickle.load(f)
    return run_dir, cfg


def _prepare(cfg, **dataset_overrides):
    from data import get_dataset
    from run_single_experiment import prepare_experiment_data

    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for key, value in dataset_overrides.items():
        OmegaConf.update(cfg, f"dataset.{key}", value, force_add=True)
    try:
        dataset = get_dataset(config=cfg.dataset)
        return prepare_experiment_data(cfg, dataset, cfg.model.name)
    except FileNotFoundError as e:
        pytest.skip(f"Dataset not available: {e}")


@pytest.mark.parametrize(
    "name",
    [
        "pv-00_lgbm_forecast_available_allfeat_seed-42",
        "wind-T07_lgbm_forecast_available_allfeat_seed-42",
    ],
)
def test_filter_none_reproduces_existing_run(name):
    run_dir, cfg = _existing_run(name)
    data = _prepare(cfg, availability_filter="none")

    np.testing.assert_array_equal(data.test_idx, np.load(run_dir / "test_idx.npy"))
    np.testing.assert_array_equal(
        data.train_val_idx, np.load(run_dir / "train_val_idx.npy")
    )
    with open(run_dir / "feature_names_out.pkl", "rb") as f:
        all_features = list(pickle.load(f))  # allfeat run: every column is selected
    assert sorted(data.X_test.columns) == sorted(all_features)
    assert data.n_dropped_train_val == data.n_dropped_test == 0


def test_filter_drop_on_t07_forecast_available():
    _, cfg = _existing_run("wind-T07_lgbm_forecast_available_allfeat_seed-42")
    unfiltered = _prepare(cfg, availability_filter="none")
    filtered = _prepare(cfg, availability_filter="drop")

    n_total = len(unfiltered.train_val_idx) + len(unfiltered.test_idx)
    dropped = filtered.n_dropped_train_val + filtered.n_dropped_test
    assert 0.025 < dropped / n_total < 0.045  # ~3.4% in the issue-14 quick check
    assert dropped == (~unfiltered.test_available).sum() + (
        len(unfiltered.train_val_idx) - len(filtered.train_val_idx)
    )

    # Split first, then filter: filtered rows are a subset of the same windows.
    assert np.isin(filtered.test_idx, unfiltered.test_idx).all()
    assert np.isin(filtered.train_val_idx, unfiltered.train_val_idx).all()
    assert unfiltered.test_idx[0] <= filtered.test_idx[0]
    assert filtered.test_idx[-1] <= unfiltered.test_idx[-1]
    assert filtered.test_available.all()
    # The filtered test rows are exactly the unfiltered run's available test rows.
    np.testing.assert_array_equal(
        filtered.test_idx, unfiltered.test_idx[unfiltered.test_available]
    )
