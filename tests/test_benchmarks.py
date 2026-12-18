import numpy as np
import pandas as pd
import pytest

from data.benchmarks import (
    _OPENML_BENCHMARKS,
    _shuffle_and_pack,
    BENCHMARK_REGISTRY,
    get_benchmark,
    load_microsoft_benchmark,
    make_correlated_clusters_benchmark,
    make_friedman1_benchmark,
    make_linear_redundant_benchmark,
    selection_scores,
)


def test_friedman1_structure():
    b = make_friedman1_benchmark(n_samples=500, n_noise_features=7, random_seed=1)
    assert b.X.shape == (500, 12)
    assert len(b.y) == 500
    assert len(b.datetimes) == 500
    assert pd.api.types.is_datetime64_any_dtype(b.datetimes)
    assert b.relevant_features == [f"inf_{i}" for i in range(5)]
    assert set(b.relevant_features).issubset(b.feature_names)


def test_correlated_clusters_structure_and_correlations():
    b = make_correlated_clusters_benchmark(
        n_samples=800,
        n_informative=3,
        n_copies_per_informative=3,
        n_noise_features=4,
        copy_noise=0.1,
        random_seed=2,
    )
    assert b.X.shape == (800, 3 * 3 + 4)
    assert len(b.redundancy_groups) == 3
    # Copies of the same latent signal must be highly correlated
    for group in b.redundancy_groups:
        corr = b.X[group].corr().values
        assert corr.min() > 0.9
    # Noise features must be (nearly) uncorrelated with informative ones
    cross_corr = b.X[b.redundancy_groups[0]].corrwith(b.X["noise_0"]).abs()
    assert cross_corr.max() < 0.2
    # One representative per cluster is marked as relevant
    assert len(b.relevant_features) == 3


def test_linear_redundant_structure():
    b = make_linear_redundant_benchmark(
        n_samples=300, n_informative=4, n_redundant=3, n_noise_features=5, random_seed=3
    )
    assert b.X.shape == (300, 12)
    assert b.relevant_features == [f"inf_{i}" for i in range(4)]
    # Redundant features must be exact linear combinations of informative ones
    coef, residuals, *_ = np.linalg.lstsq(
        b.X[b.relevant_features].values, b.X["red_0"].values, rcond=None
    )
    reconstruction = b.X[b.relevant_features].values @ coef
    assert np.allclose(reconstruction, b.X["red_0"].values, atol=1e-8)


def test_registry_and_diabetes():
    b = get_benchmark("diabetes")
    assert b.X.shape[0] == len(b.y) == len(b.datetimes)
    assert b.relevant_features is None
    with pytest.raises(ValueError):
        get_benchmark("nonexistent")


def test_real_world_benchmarks_registered():
    expected = {
        "aloi",
        "california_housing",
        "covertype",
        "eye_movements",
        "gesture_phase",
        "helena",
        "higgs",
        "house_16h",
        "jannis",
        "microsoft",
        "otto",
        "year",
    }
    assert expected.issubset(BENCHMARK_REGISTRY.keys())
    assert set(_OPENML_BENCHMARKS).issubset(BENCHMARK_REGISTRY.keys())


def test_ctr23_confirmatory_suite_registered():
    ctr23 = {n for n in _OPENML_BENCHMARKS if n.startswith("ctr23_")}
    assert len(ctr23) == 12
    assert all(_OPENML_BENCHMARKS[n][1] == "regression" for n in ctr23)
    # held out: no overlap with the development suite's OpenML data_ids
    dev_ids = {v[0] for n, v in _OPENML_BENCHMARKS.items() if n not in ctr23}
    assert dev_ids.isdisjoint(_OPENML_BENCHMARKS[n][0] for n in ctr23)


def test_ctr23_loader_smoke():
    """Loads the smallest CTR23 dataset end to end; skipped when OpenML is unreachable."""
    try:
        b = get_benchmark("ctr23_geographical_origin_of_music", random_seed=0)
    except OSError as e:  # URLError/HTTPError/socket timeouts are OSError subclasses
        pytest.skip(f"OpenML unreachable: {e}")
    assert b.X.shape == (1059, 116)
    assert b.task == "regression"
    assert pd.api.types.is_float_dtype(b.y)
    assert not b.X.isna().any().any()
    assert b.relevant_features is None


def test_shuffle_and_pack_classification_encoding():
    X = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) * 2})
    y = pd.Series(["cat", "dog"] * 5)
    b = _shuffle_and_pack("toy", X, y, task="classification", description="", random_seed=0)
    assert b.task == "classification"
    assert pd.api.types.is_integer_dtype(b.y)
    assert set(b.y.unique()) == {0, 1}
    # Rows are shuffled but X/y stay aligned (b == 2a both before and after)
    assert not np.array_equal(b.X["a"].values, X["a"].values)
    assert np.array_equal(b.X["b"].values, b.X["a"].values * 2)
    # Same seed -> same permutation
    b2 = _shuffle_and_pack("toy", X, y, task="classification", description="", random_seed=0)
    assert np.array_equal(b.X["a"].values, b2.X["a"].values)


def test_microsoft_benchmark_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="MSLR-WEB10K"):
        load_microsoft_benchmark(data_dir=tmp_path)


def test_selection_scores_perfect_selection():
    scores = selection_scores(
        selected_features=["a", "b"],
        relevant_features=["a", "b"],
        all_features=["a", "b", "c", "d"],
    )
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["f1"] == 1.0


def test_selection_scores_with_redundancy_groups():
    groups = [["a1", "a2", "a3"], ["b1", "b2"]]
    all_features = ["a1", "a2", "a3", "b1", "b2", "n1", "n2"]
    # Selecting any representative of a relevant group is correct
    scores = selection_scores(
        selected_features=["a2", "b1"],
        relevant_features=["a1", "b1"],
        all_features=all_features,
        redundancy_groups=groups,
    )
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["redundant_picks"] == 0.0

    # Selecting two copies of the same group is redundant but not wrong
    scores = selection_scores(
        selected_features=["a1", "a2"],
        relevant_features=["a1", "b1"],
        all_features=all_features,
        redundancy_groups=groups,
    )
    assert scores["precision"] == 1.0
    assert scores["recall"] == 0.5  # group b not covered
    assert scores["redundant_picks"] == 1.0

    # Selecting noise lowers precision
    scores = selection_scores(
        selected_features=["a1", "n1"],
        relevant_features=["a1", "b1"],
        all_features=all_features,
        redundancy_groups=groups,
    )
    assert scores["precision"] == 0.5

    with pytest.raises(ValueError):
        selection_scores(["unknown"], ["a1"], all_features, groups)


def test_selection_scores_span_based_linear_redundant():
    b = make_linear_redundant_benchmark(
        n_samples=200, n_informative=3, n_redundant=3, n_noise_features=4, random_seed=0
    )

    def score(sel):
        return selection_scores(
            selected_features=sel,
            relevant_features=b.relevant_features,
            all_features=b.feature_names,
            signal_loadings=b.signal_loadings,
        )

    # Redundant linear combinations spanning the signal space are as good as the originals
    for sel in (["inf_0", "inf_1", "inf_2"], ["red_0", "red_1", "red_2"], ["inf_0", "red_1", "red_2"]):
        s = score(sel)
        assert s["precision"] == s["recall"] == s["f1"] == 1.0
        assert s["redundant_picks"] == 0.0

    # A linearly dependent extra pick adds no recall and counts as redundant
    s = score(["inf_0", "inf_1", "red_0", "red_1"])
    assert s["recall"] == 1.0 and s["redundant_picks"] == 1.0

    # Noise lowers precision; missing a direction lowers recall
    s = score(["inf_0", "inf_1", "noise_0"])
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)


def test_eye_movements_drops_identifier_columns():
    # lineNo is a running row index and assgNo/titleNo/wordNo identify assignment, sentence and
    # word; with random row splits they leak labels between neighbouring rows.
    b = get_benchmark("eye_movements")
    dropped = {"lineNo", "assgNo", "titleNo", "wordNo"}
    assert dropped.isdisjoint(b.X.columns)
    assert b.X.shape[1] == 23
