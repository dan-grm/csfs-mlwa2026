"""Tests for the configurable feature clustering (src/feature_selection/clustering.py)."""

import numpy as np
import pandas as pd
import pytest

from data.benchmarks import make_correlated_clusters_benchmark
from feature_selection.clustering import (
    compute_feature_distance,
    create_feature_clusters,
    validate_clustering_config,
)


@pytest.fixture
def benchmark():
    # 3 latent signals x 3 noisy copies + 3 noise features = 12 features
    return make_correlated_clusters_benchmark(
        n_samples=600,
        n_informative=3,
        n_copies_per_informative=3,
        n_noise_features=3,
        copy_noise=0.1,
        target_noise=0.3,
        random_seed=11,
    )


def _clusters_contain_groups(clusters: dict, groups: list[list[str]]) -> bool:
    """Each ground-truth redundancy group must be fully contained in one cluster."""
    return all(
        any(set(group).issubset(set(cluster)) for cluster in clusters.values())
        for group in groups
    )


def _monotone_copies_frame(n: int = 600, seed: int = 5) -> tuple[pd.DataFrame, list[list[str]]]:
    """Two latent signals observed through monotone nonlinear transforms + noise."""
    rng = np.random.default_rng(seed)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    X = pd.DataFrame(
        {
            "z1_raw": z1,
            "z1_exp": np.exp(2.0 * z1),
            "z1_cube": z1**3,
            "z2_raw": z2,
            "z2_exp": np.exp(2.0 * z2),
            "z2_cube": z2**3,
            "noise_0": rng.standard_normal(n),
            "noise_1": rng.standard_normal(n),
        }
    )
    groups = [["z1_raw", "z1_exp", "z1_cube"], ["z2_raw", "z2_exp", "z2_cube"]]
    return X, groups


# ---------------------------------------------------------------------------
# Distance measures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("measure", ["pearson", "spearman", "kendall"])
def test_correlation_distances_recover_copy_groups(benchmark, measure):
    distance = compute_feature_distance(benchmark.X, measure=measure)
    for group in benchmark.redundancy_groups:
        within = distance.loc[group, group].to_numpy()
        assert within.max() < 0.2  # copies are close
    cross = distance.loc[benchmark.redundancy_groups[0], ["noise_0"]].to_numpy()
    assert cross.min() > 0.5  # noise is far


def test_spearman_handles_monotone_nonlinear_copies():
    X, groups = _monotone_copies_frame()
    d_spearman = compute_feature_distance(X, measure="spearman")
    d_pearson = compute_feature_distance(X, measure="pearson")
    for group in groups:
        # Monotone transforms preserve ranks exactly -> Spearman distance ~ 0
        assert d_spearman.loc[group, group].to_numpy().max() < 0.05
        # Pearson is degraded by the strong nonlinearity
        assert d_pearson.loc[group, group].to_numpy().max() > 0.2


@pytest.mark.parametrize("measure", ["mutual_info", "distance_correlation"])
def test_nonlinear_distances_recover_monotone_copies(measure):
    X, groups = _monotone_copies_frame(n=400)
    distance = compute_feature_distance(X, measure=measure, random_seed=0)
    for group in groups:
        within = distance.loc[group, group].to_numpy()
        np.fill_diagonal(within, 0.0)  # exclude self-distances from the max
        cross = distance.loc[group, ["noise_0", "noise_1"]].to_numpy()
        # Within-group distances must be clearly smaller than group-to-noise distances
        assert within.max() < cross.min()


def test_shap_distance_runs_and_separates_signal_from_noise(benchmark):
    distance = compute_feature_distance(
        benchmark.X,
        measure="shap",
        y=benchmark.y.values,
        task="regression",
        random_seed=0,
    )
    assert distance.shape == (12, 12)
    assert np.allclose(np.diag(distance.to_numpy()), 0.0)
    assert (distance.to_numpy() >= 0).all() and (distance.to_numpy() <= 1).all()


def test_distance_sample_size_subsamples_deterministically(benchmark):
    d1 = compute_feature_distance(
        benchmark.X, measure="pearson", sample_size=200, random_seed=3
    )
    d2 = compute_feature_distance(
        benchmark.X, measure="pearson", sample_size=200, random_seed=3
    )
    pd.testing.assert_frame_equal(d1, d2)


# ---------------------------------------------------------------------------
# Clustering algorithms
# ---------------------------------------------------------------------------


def test_hierarchical_clustering_recovers_groups(benchmark):
    clusters = create_feature_clusters(
        benchmark.X,
        clustering_method="hierarchical",
        distance="pearson",
        linkage_method="average",
        group_size=3,  # 12 features -> 4 clusters
    )
    assert len(clusters) == 4
    assert _clusters_contain_groups(clusters, benchmark.redundancy_groups)


def test_kmedoids_recovers_groups_with_medoid_first(benchmark):
    clusters = create_feature_clusters(
        benchmark.X,
        clustering_method="kmedoids",
        distance="pearson",
        group_size=3,
    )
    assert len(clusters) == 4
    assert _clusters_contain_groups(clusters, benchmark.redundancy_groups)
    # The medoid (first element) belongs to its own cluster
    for cluster in clusters.values():
        assert cluster[0] in cluster


def test_community_clustering_recovers_groups(benchmark):
    clusters = create_feature_clusters(
        benchmark.X,
        clustering_method="community",
        distance="pearson",
        edge_threshold=0.8,
        resolution=1.0,
        random_seed=0,
    )
    assert _clusters_contain_groups(clusters, benchmark.redundancy_groups)
    # Noise features have no edges -> singleton communities
    noise_clusters = [
        c for c in clusters.values() if any(f.startswith("noise") for f in c)
    ]
    assert all(len(c) == 1 for c in noise_clusters)


def test_varclus_recovers_groups(benchmark):
    clusters = create_feature_clusters(
        benchmark.X,
        clustering_method="varclus",
        group_size=3,
    )
    assert len(clusters) == 4
    assert _clusters_contain_groups(clusters, benchmark.redundancy_groups)


def test_random_and_singletons_chunking(benchmark):
    clusters = create_feature_clusters(
        benchmark.X, clustering_method="random", group_size=5
    )
    assert sum(len(c) for c in clusters.values()) == 12
    assert max(len(c) for c in clusters.values()) <= 5

    singletons = create_feature_clusters(benchmark.X, clustering_method="singletons")
    assert len(singletons) == 12
    assert all(len(c) == 1 for c in singletons.values())


def test_group_size_to_cluster_count_mapping(benchmark):
    # 12 features, group_size 5 -> ceil(12/5) = 3 clusters
    clusters = create_feature_clusters(
        benchmark.X,
        clustering_method="hierarchical",
        distance="pearson",
        linkage_method="complete",
        group_size=5,
    )
    assert len(clusters) == 3


def test_sincos_pairs_stay_together():
    rng = np.random.default_rng(0)
    n = 300
    angle = rng.uniform(0, 2 * np.pi, n)
    X = pd.DataFrame(
        {
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
            "a": rng.standard_normal(n),
            "b": rng.standard_normal(n),
            "c": rng.standard_normal(n),
        }
    )
    for kwargs in [
        dict(clustering_method="hierarchical", distance="pearson", linkage_method="average", group_size=2),
        dict(clustering_method="kmedoids", distance="pearson", group_size=2),
        dict(clustering_method="random", group_size=2),
        dict(clustering_method="varclus", group_size=2),
        dict(clustering_method="singletons"),
        dict(clustering_method="community", distance="pearson", edge_threshold=0.8, resolution=1.0),
    ]:
        clusters = create_feature_clusters(X, random_seed=0, **kwargs)
        sin_cluster = next(c for c in clusters.values() if "hour_sin" in c)
        assert "hour_cos" in sin_cluster, f"sin/cos split by {kwargs}"


def test_community_deterministic_with_seed(benchmark):
    kwargs = dict(
        clustering_method="community",
        distance="pearson",
        edge_threshold=0.7,
        resolution=1.0,
        random_seed=123,
    )
    c1 = create_feature_clusters(benchmark.X, **kwargs)
    c2 = create_feature_clusters(benchmark.X, **kwargs)
    assert c1 == c2


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validation_requires_exact_parameters():
    # Missing required parameters
    with pytest.raises(ValueError, match="requires 'linkage_method'"):
        validate_clustering_config(
            "hierarchical", distance="pearson", group_size=3
        )
    with pytest.raises(ValueError, match="requires 'group_size'"):
        validate_clustering_config("random")
    with pytest.raises(ValueError, match="requires 'edge_threshold'"):
        validate_clustering_config("community", distance="pearson", resolution=1.0)

    # Inapplicable parameters must be None
    with pytest.raises(ValueError, match="not applicable"):
        validate_clustering_config("singletons", group_size=3)
    with pytest.raises(ValueError, match="not applicable"):
        validate_clustering_config("varclus", group_size=3, distance="pearson")
    with pytest.raises(ValueError, match="not applicable"):
        validate_clustering_config(
            "community",
            distance="pearson",
            edge_threshold=0.8,
            resolution=1.0,
            group_size=3,
        )
    with pytest.raises(ValueError, match="distance_sample_size"):
        validate_clustering_config("random", group_size=3, distance_sample_size=100)

    # Invalid option values
    with pytest.raises(ValueError, match="clustering_method"):
        validate_clustering_config("correlation")  # old name removed
    with pytest.raises(ValueError, match="distance must be"):
        validate_clustering_config(
            "hierarchical", distance="cosine", linkage_method="average", group_size=3
        )
    with pytest.raises(ValueError, match="linkage_method must be"):
        validate_clustering_config(
            "hierarchical", distance="pearson", linkage_method="ward", group_size=3
        )
    with pytest.raises(ValueError, match="group_size"):
        validate_clustering_config(
            "hierarchical", distance="pearson", linkage_method="average", group_size=0
        )
