"""
Feature set types (issue 02): the literature sets yield exactly the intended columns, and the
existing forecast_available / digital_twin types keep their column lists byte-identical.

The dataset tests need the EDP/PVOD datasets and are skipped when they are missing.
The baseline fixture was captured from main (d8cec84) before the literature types were added.
"""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from data.dataset import SolarDataset, WindDataset
from run_single_experiment import get_feature_set_columns

BASELINE = json.loads(
    (Path(__file__).parent / "fixtures" / "feature_set_columns_baseline.json").read_text()
)

WIND_TYPICAL = [
    "Ambient Wind Speed",
    "Absolute Wind Direction",
    "Ambient Temperature",
    "Atmospheric Pressure",
    "Humidity",
    "Turbulence Intensity",
]
WIND_TYPICAL_ENCODED = [
    "Ambient Wind Speed",
    "Ambient Temperature",
    "Atmospheric Pressure",
    "Humidity",
    "Turbulence Intensity",
    "Absolute Wind Direction_sin",
    "Absolute Wind Direction_cos",
]
PV_TYPICAL_FA = ["NWP Global Irradiance", "NWP Temperature", "NWP Humidity", "NWP Wind Speed"]
PV_TYPICAL_DT = ["LMD Global Irradiance", "LMD Temperature", "LMD Wind Speed"]

# (asset, type, model) -> final columns after the base pipeline's NA / low-variance drops.
EXPECTED = {
    **{
        ("wind-T07", f"literature_minimal_{s}", m): ["Ambient Wind Speed"]
        for s in ("fa", "dt")
        for m in ("lgbm", "mlp")
    },
    **{("wind-T07", f"literature_typical_{s}", "lgbm"): WIND_TYPICAL for s in ("fa", "dt")},
    **{("wind-T07", f"literature_typical_{s}", "mlp"): WIND_TYPICAL_ENCODED for s in ("fa", "dt")},
    **{("pv-00", "literature_minimal_fa", m): ["NWP Global Irradiance"] for m in ("lgbm", "mlp")},
    **{("pv-00", "literature_minimal_dt", m): ["LMD Global Irradiance"] for m in ("lgbm", "mlp")},
    **{("pv-00", "literature_typical_fa", m): PV_TYPICAL_FA for m in ("lgbm", "mlp")},
    **{("pv-00", "literature_typical_dt", m): PV_TYPICAL_DT for m in ("lgbm", "mlp")},
}


@pytest.mark.parametrize("dataset", [WindDataset, SolarDataset])
@pytest.mark.parametrize("model", ["lgbm", "mlp"])
@pytest.mark.parametrize("level", ["minimal", "typical"])
def test_literature_sets_stay_inside_their_scenario(dataset, model, level):
    tags = dataset({"asset_id": "0"}).get_feature_tags()
    for short, scenario in (("fa", "forecast_available"), ("dt", "digital_twin")):
        literature = get_feature_set_columns(tags, f"literature_{level}_{short}", model)
        assert literature
        assert set(literature) <= set(get_feature_set_columns(tags, scenario, model))
        # Calendar features are never part of a literature set.
        assert not any(c.startswith(("DayOfYear", "MinuteOfDay")) for c in literature)


_frames = {}


def _columns(asset, feature_set_type, model):
    from data import get_dataset
    from run_single_experiment import prepare_experiment_data

    domain, asset_id = asset.split("-")
    cfg = OmegaConf.create(
        {
            "test_ratio": 0.25,
            "gap": "1D",
            "max_datetime": None,
            "dataset": {
                "domain": domain,
                "asset_id": asset_id,
                "type": feature_set_type,
                "availability_filter": "none",
            },
        }
    )
    dataset = get_dataset(config=cfg.dataset)
    if asset not in _frames:
        try:
            _frames[asset] = dataset.get_dataframe()
        except FileNotFoundError as e:
            pytest.skip(f"Dataset not available: {e}")
    dataset.get_dataframe = lambda: _frames[asset]
    return list(prepare_experiment_data(cfg, dataset, model).X_test.columns)


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_literature_set_columns(key):
    assert _columns(*key) == EXPECTED[key]


@pytest.mark.parametrize("key", sorted(BASELINE))
def test_existing_types_unchanged(key):
    asset, feature_set_type, model = key.split("/")
    assert _columns(asset, feature_set_type, model) == BASELINE[key]
