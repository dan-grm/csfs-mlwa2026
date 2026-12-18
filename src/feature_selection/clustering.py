"""
Feature clustering for CSFS.

Clustering is configured along two orthogonal axes:

- Distance measure between features (``distance``): 'pearson' | 'spearman' | 'kendall'
  (rank correlations, catch monotone nonlinear redundancy) | 'mutual_info' (nonlinear
  dependence, mapped to a correlation scale via Joe's transform) | 'distance_correlation'
  (via the dcor package) | 'shap' (similarity of SHAP attribution patterns of a LightGBM
  model — redundancy *as the model sees it*; note that for exactly redundant features a
  tree model may attribute all impact to one copy, weakening this measure).
- Clustering algorithm (``clustering_method``): 'singletons' | 'random' |
  'feature_importance' | 'hierarchical' (scipy linkage + cut at k clusters) | 'kmedoids'
  (deterministic PAM; the medoid is the first feature of each cluster) | 'community'
  (Louvain on the feature similarity graph) | 'varclus' (divisive PCA variable
  clustering in the spirit of SAS PROC VARCLUS; uses raw X, no distance measure).

All hyperparameters are explicit: each method validates that exactly the parameters it
requires are provided (see ``validate_clustering_config``). Cluster granularity is
controlled uniformly via ``group_size`` g, mapping to k = ceil(n_features / g) clusters
('community' instead controls granularity via ``edge_threshold`` and ``resolution``).

sin/cos feature pairs from cyclical encoding are kept in the same cluster by a
post-processing step applied to the result of every method.
"""

import logging
import math
import os
from collections import defaultdict
from itertools import combinations
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import mutual_info_regression

from config.constants import Constants


def get_feature_importance(
    X: pd.DataFrame,
    y,
    automl_settings: Optional[dict] = None,
    task: Optional[str] = None,
    random_seed: Optional[int] = None,
) -> np.ndarray:
    """
    Get feature importance using a Random Forest model. With automl_settings, the RF is
    tuned via AutoML; without (e.g. hpo_mode='off'), a default-config RF is fitted,
    consistent with how the other model fits behave when HPO is off.
    :param X: Pandas DataFrame with shape (num_samples, num_features)
    :param y: Numpy array with ground truth
    :param automl_settings: Optional dictionary with AutoML settings. estimator_list will
        be set to ["rf"] on a copy of this dict. If None, a default-config RF is used.
    :param task: 'regression' or 'classification'. Required if automl_settings is None.
    :param random_seed: Seed for the default-config RF. Only used if automl_settings is None.
    :return: Numpy array with feature importances
    """
    # Imported here, not at module level: models.models pulls in FLAML (~3 s), and the
    # light consumers of this module (e.g. feature_selection.spec) never need it.
    from models.models import get_automl_with_registered_models, get_sklearn_estim

    if automl_settings is None:
        if task is None:
            raise ValueError(
                "task must be provided to get_feature_importance if automl_settings is None."
            )
        rf_fi_model = get_sklearn_estim(
            estimator_name="rf", task=task, best_flaml_config=None
        )
        rf_fi_model.set_params(random_state=random_seed)
        rf_fi_model.fit(X, y)
    else:
        automl = get_automl_with_registered_models(models_to_register=["rf"])
        automl_settings = automl_settings.copy()
        automl_settings["estimator_list"] = ["rf"]
        automl_settings["retrain_full"] = True
        automl.fit(X, y, **automl_settings)
        rf_fi_model = automl.model.estimator
    if "feature_importances_" not in dir(rf_fi_model):
        raise ValueError(
            "The selected estimator does not have feature_importances_ attribute."
        )
    feature_importances = rf_fi_model.feature_importances_
    return feature_importances


def _sincos_pairs(features: list[str]) -> list[tuple[str, str]]:
    """All (sin, cos) feature pairs following the cyclical-encoding naming convention."""
    pairs = []
    for f in features:
        if "sin" in f:
            cos_f = f.replace("sin", "cos")
            if cos_f in features:
                pairs.append((f, cos_f))
    return pairs


def _enforce_sincos_pairs(
    clusters: dict[int, list[str]], features: list[str]
) -> dict[int, list[str]]:
    """Move each cos feature into its sin counterpart's cluster and drop emptied clusters."""
    for sin_f, cos_f in _sincos_pairs(features):
        sin_cluster = next(cid for cid, c in clusters.items() if sin_f in c)
        cos_cluster = next(cid for cid, c in clusters.items() if cos_f in c)
        if sin_cluster != cos_cluster:
            clusters[cos_cluster].remove(cos_f)
            clusters[sin_cluster].append(cos_f)
    return dict(enumerate(c for c in clusters.values() if c))


def _n_clusters_from_group_size(n_features: int, group_size: int) -> int:
    return math.ceil(n_features / group_size)


def _shap_similarity(
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    random_seed: Optional[int],
) -> np.ndarray:
    """
    Similarity of SHAP attribution patterns: train a LightGBM model on all features,
    compute per-sample SHAP values, and return |corr| between the per-feature SHAP
    columns. Multiclass SHAP values are reduced to magnitudes (mean |SHAP| over classes).
    Features the model never uses have zero SHAP variance; their similarity is set to 0.
    """
    import shap
    from lightgbm import LGBMClassifier, LGBMRegressor

    model_cls = LGBMClassifier if task == "classification" else LGBMRegressor
    model_kwargs = {"random_state": random_seed, "verbose": -1}
    # LightGBM's n_jobs default (None = all physical cores) ignores OMP_NUM_THREADS;
    # honor the same per-process cap as models.get_sklearn_estim so pinned-thread
    # sweeps stay single-threaded. The cap carries over to the SHAP computation,
    # which predicts through this model.
    n_jobs_cap = os.environ.get("FS_ESTIMATOR_N_JOBS")
    if n_jobs_cap is not None:
        model_kwargs["n_jobs"] = int(n_jobs_cap)
    model = model_cls(**model_kwargs)
    model.fit(X, y)
    shap_values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(shap_values, list):  # older shap multiclass format
        shap_values = np.stack(shap_values, axis=-1)
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:  # (n_samples, n_features, n_classes)
        shap_values = np.abs(shap_values).mean(axis=2)
    with np.errstate(invalid="ignore"):
        sim = np.abs(np.corrcoef(shap_values, rowvar=False))
    return np.nan_to_num(sim, nan=0.0)


def compute_feature_distance(
    X: pd.DataFrame,
    measure: str,
    y: Optional[np.ndarray] = None,
    task: Optional[str] = None,
    sample_size: Optional[int] = None,
    random_seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Pairwise feature distance matrix in [0, 1] (0 = redundant, 1 = unrelated).

    :param X: Feature DataFrame of shape (n_samples, n_features).
    :param measure: One of Constants.CLUSTERING_DISTANCES.
    :param y: Target; required for measure='shap'.
    :param task: 'regression' or 'classification'; required for measure='shap'.
    :param sample_size: Optional row subsample for the distance estimation (seeded);
        None uses all rows. Recommended for the expensive measures (kendall,
        mutual_info, distance_correlation) on large datasets.
    :param random_seed: Seed for the row subsample and seeded estimators.
    :return: Symmetric distance DataFrame indexed by feature names, zero diagonal.
        sin/cos pair distances are set to 0.
    """
    if measure not in Constants.CLUSTERING_DISTANCES:
        raise ValueError(
            f"distance must be one of {Constants.CLUSTERING_DISTANCES}, got '{measure}'."
        )
    features = X.columns.tolist()

    if sample_size is not None and len(X) > sample_size:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(X), size=sample_size, replace=False)
        X = X.iloc[idx]
        y = y[idx] if y is not None else None

    if measure in ["pearson", "spearman", "kendall"]:
        sim = X.corr(method=measure).abs().to_numpy()
    elif measure == "mutual_info":
        values = X.to_numpy(dtype=float)
        mi = np.zeros((len(features), len(features)))
        for j in range(len(features)):
            mi[:, j] = mutual_info_regression(
                values, values[:, j], random_state=random_seed
            )
        mi = (mi + mi.T) / 2.0
        # Joe (1989): map MI to the correlation scale, r = sqrt(1 - exp(-2 MI)) in [0, 1)
        sim = np.sqrt(1.0 - np.exp(-2.0 * mi))
    elif measure == "distance_correlation":
        import dcor

        values = X.to_numpy(dtype=float)
        sim = np.eye(len(features))
        for i, j in combinations(range(len(features)), 2):
            sim[i, j] = sim[j, i] = dcor.distance_correlation(
                values[:, i], values[:, j]
            )
    elif measure == "shap":
        if y is None or task is None:
            raise ValueError("distance='shap' requires y and task.")
        sim = _shap_similarity(X, np.asarray(y).ravel(), task, random_seed)
    else:  # pragma: no cover - guarded above
        raise ValueError(f"Unknown distance measure '{measure}'.")

    sim = np.clip(np.nan_to_num(sim, nan=0.0), 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    distance = pd.DataFrame(1.0 - sim, index=features, columns=features)

    for sin_f, cos_f in _sincos_pairs(features):
        distance.loc[sin_f, cos_f] = 0.0
        distance.loc[cos_f, sin_f] = 0.0
    return distance


def _hierarchical_clusters(
    distance: pd.DataFrame, linkage_method: str, n_clusters: int
) -> dict[int, list[str]]:
    condensed = squareform(np.maximum(distance.to_numpy(), 0.0), checks=False)
    Z = linkage(condensed, method=linkage_method)
    cluster_ids = fcluster(Z, t=n_clusters, criterion="maxclust")
    clusters = defaultdict(list)
    for feature, cid in zip(distance.columns, cluster_ids):
        clusters[cid].append(feature)
    return dict(enumerate(clusters.values()))


def _pam_kmedoids(distance: pd.DataFrame, n_clusters: int) -> dict[int, list[str]]:
    """
    Deterministic PAM (BUILD + SWAP) k-medoids on a precomputed distance matrix.
    The medoid is placed first in each cluster's feature list.
    """
    D = distance.to_numpy()
    features = distance.columns.tolist()
    n = len(features)
    n_clusters = min(n_clusters, n)

    # BUILD: greedily add the medoid that reduces the total assignment cost the most
    medoids = [int(np.argmin(D.sum(axis=1)))]
    while len(medoids) < n_clusters:
        nearest = D[:, medoids].min(axis=1)
        gains = np.maximum(nearest[None, :] - D.T, 0.0).sum(axis=1)
        gains[medoids] = -np.inf
        medoids.append(int(np.argmax(gains)))

    # SWAP: steepest-descent swaps until no improvement
    def total_cost(meds: list[int]) -> float:
        return float(D[:, meds].min(axis=1).sum())

    cost = total_cost(medoids)
    improved = True
    while improved:
        improved = False
        for m_pos in range(len(medoids)):
            for candidate in range(n):
                if candidate in medoids:
                    continue
                trial = medoids.copy()
                trial[m_pos] = candidate
                trial_cost = total_cost(trial)
                if trial_cost < cost - 1e-12:
                    medoids, cost = trial, trial_cost
                    improved = True

    assignment = np.argmin(D[:, medoids], axis=1)
    clusters = {}
    for k, medoid in enumerate(medoids):
        members = [features[i] for i in np.flatnonzero(assignment == k) if i != medoid]
        clusters[k] = [features[medoid]] + members
    return clusters


def _community_clusters(
    distance: pd.DataFrame,
    edge_threshold: float,
    resolution: float,
    random_seed: Optional[int],
) -> dict[int, list[str]]:
    import networkx as nx

    features = distance.columns.tolist()
    sim = 1.0 - distance.to_numpy()
    graph = nx.Graph()
    graph.add_nodes_from(features)
    for i, j in combinations(range(len(features)), 2):
        if sim[i, j] >= edge_threshold:
            graph.add_edge(features[i], features[j], weight=float(sim[i, j]))
    communities = nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution, seed=random_seed
    )
    return dict(enumerate(sorted(c) for c in communities))


def _varclus_clusters(X: pd.DataFrame, n_clusters: int) -> dict[int, list[str]]:
    """
    Divisive PCA variable clustering (VARCLUS-style): repeatedly split the cluster with
    the largest second eigenvalue of its correlation matrix into two child clusters
    along its first two principal components, reassigning each feature to the component
    it correlates strongest with, until n_clusters is reached (or no cluster is
    splittable). Deterministic.
    """
    values = X.to_numpy(dtype=float)
    values = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-12)
    features = X.columns.tolist()

    def second_eigenvalue(idx: list[int]) -> float:
        corr = np.nan_to_num(np.corrcoef(values[:, idx], rowvar=False), nan=0.0)
        eigvals = np.linalg.eigvalsh(corr)
        return float(eigvals[-2]) if len(eigvals) >= 2 else 0.0

    def r2_with_first_pc(idx: list[int], feature_idx: int) -> float:
        sub = values[:, idx]
        corr = np.nan_to_num(np.corrcoef(sub, rowvar=False), nan=0.0)
        _, vecs = np.linalg.eigh(corr)
        pc = sub @ vecs[:, -1]
        x = values[:, feature_idx]
        denom = pc.std() * x.std()
        if denom < 1e-12:
            return 0.0
        return float(np.corrcoef(pc, x)[0, 1] ** 2)

    clusters: list[list[int]] = [list(range(len(features)))]
    while len(clusters) < n_clusters:
        splittable = [(second_eigenvalue(c), i) for i, c in enumerate(clusters) if len(c) >= 2]
        if not splittable:
            break
        _, split_idx = max(splittable)
        cluster = clusters.pop(split_idx)

        # Split along the first two principal components of the cluster
        corr = np.nan_to_num(np.corrcoef(values[:, cluster], rowvar=False), nan=0.0)
        _, vecs = np.linalg.eigh(corr)
        pcs = values[:, cluster] @ vecs[:, -2:]  # (n_samples, 2), columns: pc2, pc1
        child_a, child_b = [], []
        for pos, feature_idx in enumerate(cluster):
            x = values[:, feature_idx]
            r2 = [
                np.corrcoef(pcs[:, k], x)[0, 1] ** 2 if pcs[:, k].std() > 1e-12 else 0.0
                for k in (1, 0)
            ]
            (child_a if r2[0] >= r2[1] else child_b).append(feature_idx)
        if not child_a or not child_b:
            # Degenerate split: separate the feature worst explained by the first PC
            worst = min(cluster, key=lambda f: r2_with_first_pc(cluster, f))
            child_a = [f for f in cluster if f != worst]
            child_b = [worst]

        # Refinement: reassign features to the child whose first PC explains them better
        for _ in range(3):
            changed = False
            for feature_idx in child_a + child_b:
                source, target = (
                    (child_a, child_b) if feature_idx in child_a else (child_b, child_a)
                )
                if len(source) == 1:
                    continue
                r2_source = r2_with_first_pc(source, feature_idx)
                r2_target = r2_with_first_pc(target + [feature_idx], feature_idx)
                if r2_target > r2_source:
                    source.remove(feature_idx)
                    target.append(feature_idx)
                    changed = True
            if not changed:
                break

        clusters.extend([child_a, child_b])

    return dict(
        enumerate([features[i] for i in sorted(c)] for c in clusters)
    )


def _chunk_features(
    ordered_features: list[str], group_size: int
) -> dict[int, list[str]]:
    return dict(
        enumerate(
            ordered_features[start : start + group_size]
            for start in range(0, len(ordered_features), group_size)
        )
    )


# Parameters required per clustering method; all other tunables must be None.
# distance_sample_size is allowed iff the method uses a distance measure.
_METHOD_REQUIRED_PARAMS: dict[str, set[str]] = {
    "singletons": set(),
    "random": {"group_size"},
    "feature_importance": {"group_size"},
    "hierarchical": {"distance", "linkage_method", "group_size"},
    "kmedoids": {"distance", "group_size"},
    "community": {"distance", "edge_threshold", "resolution"},
    "varclus": {"group_size"},
}


def validate_clustering_config(
    clustering_method: str,
    group_size: Optional[int] = None,
    distance: Optional[str] = None,
    linkage_method: Optional[str] = None,
    edge_threshold: Optional[float] = None,
    resolution: Optional[float] = None,
    distance_sample_size: Optional[int] = None,
) -> None:
    """
    Validate that exactly the parameters required by the clustering method are provided
    (all hyperparameters are explicit: required ones must be set, inapplicable ones must
    be None). Raises ValueError on violations.
    """
    if clustering_method not in _METHOD_REQUIRED_PARAMS:
        raise ValueError(
            f"clustering_method must be one of {sorted(_METHOD_REQUIRED_PARAMS)}, "
            f"got '{clustering_method}'."
        )
    required = _METHOD_REQUIRED_PARAMS[clustering_method]
    provided = {
        "group_size": group_size,
        "distance": distance,
        "linkage_method": linkage_method,
        "edge_threshold": edge_threshold,
        "resolution": resolution,
    }
    for param, value in provided.items():
        if param in required and value is None:
            raise ValueError(
                f"clustering_method='{clustering_method}' requires '{param}' to be set."
            )
        if param not in required and value is not None:
            raise ValueError(
                f"'{param}' is not applicable to clustering_method='{clustering_method}'."
            )
    if "distance" not in required and distance_sample_size is not None:
        raise ValueError(
            f"'distance_sample_size' is not applicable to "
            f"clustering_method='{clustering_method}' (no distance measure used)."
        )
    if distance is not None and distance not in Constants.CLUSTERING_DISTANCES:
        raise ValueError(
            f"distance must be one of {Constants.CLUSTERING_DISTANCES}, got '{distance}'."
        )
    if linkage_method is not None and linkage_method not in Constants.LINKAGE_METHODS:
        raise ValueError(
            f"linkage_method must be one of {Constants.LINKAGE_METHODS}, "
            f"got '{linkage_method}'."
        )
    if group_size is not None and group_size < 1:
        raise ValueError("group_size must be >= 1.")


def create_feature_clusters(
    X: pd.DataFrame,
    clustering_method: Literal[
        "singletons",
        "random",
        "feature_importance",
        "hierarchical",
        "kmedoids",
        "community",
        "varclus",
    ],
    y: Optional[np.ndarray] = None,
    task: Optional[str] = None,
    automl_settings: Optional[dict] = None,
    random_seed: Optional[int] = None,
    group_size: Optional[int] = None,
    distance: Optional[str] = None,
    linkage_method: Optional[str] = None,
    edge_threshold: Optional[float] = None,
    resolution: Optional[float] = None,
    distance_sample_size: Optional[int] = None,
) -> dict[int, list[str]]:
    """
    Performs feature clustering on the columns of the provided dataframe.

    :param X: Pandas DataFrame with shape (num_samples, num_features)
    :param clustering_method: One of Constants.CLUSTERING_METHODS (see module docstring).
    :param y: Ground truth values. Required for 'feature_importance' and distance='shap'.
    :param task: 'regression' or 'classification'. Required for 'feature_importance'
        and distance='shap'.
    :param automl_settings: Optional AutoML settings for 'feature_importance'; with
        them the importance RF is tuned via AutoML, without them a default-config RF
        is used (consistent with hpo_mode='off').
    :param random_seed: Seed for the seeded steps (row subsampling, Louvain, MI estimator).
        'random' clustering uses the global numpy random state (seeded by the caller).
    :param group_size: Granularity knob: k = ceil(n_features / group_size) clusters.
        Required for 'random', 'feature_importance', 'hierarchical', 'kmedoids', 'varclus'.
    :param distance: Feature distance measure (Constants.CLUSTERING_DISTANCES).
        Required for 'hierarchical', 'kmedoids', 'community'.
    :param linkage_method: scipy linkage method (Constants.LINKAGE_METHODS).
        Required for 'hierarchical'.
    :param edge_threshold: Minimum similarity (1 - distance) for a graph edge.
        Required for 'community'.
    :param resolution: Louvain resolution (higher -> more, smaller communities).
        Required for 'community'.
    :param distance_sample_size: Optional row subsample for the distance estimation;
        None uses all rows. Only applicable when a distance measure is used.
    :return: Dictionary mapping cluster IDs to lists of feature names. sin/cos pairs
        always share a cluster.
    """
    validate_clustering_config(
        clustering_method=clustering_method,
        group_size=group_size,
        distance=distance,
        linkage_method=linkage_method,
        edge_threshold=edge_threshold,
        resolution=resolution,
        distance_sample_size=distance_sample_size,
    )
    features = X.columns.tolist()

    if clustering_method == "singletons":
        clusters = dict(enumerate([f] for f in features))
        return _enforce_sincos_pairs(clusters, features)

    if clustering_method == "random":
        ordered = features.copy()
        np.random.shuffle(ordered)
        clusters = _chunk_features(ordered, group_size)
        return _enforce_sincos_pairs(clusters, features)

    if clustering_method == "feature_importance":
        if y is None or task is None:
            raise ValueError(
                "y and task must be provided if "
                "clustering_method == 'feature_importance'."
            )
        logging.debug("Computing feature importances for clustering.")
        importances = get_feature_importance(
            X, y, automl_settings=automl_settings, task=task, random_seed=random_seed
        )
        ordered = [
            f
            for f, _ in sorted(
                zip(features, importances), key=lambda t: t[1], reverse=True
            )
        ]
        clusters = _chunk_features(ordered, group_size)
        return _enforce_sincos_pairs(clusters, features)

    if clustering_method == "varclus":
        clusters = _varclus_clusters(
            X, n_clusters=_n_clusters_from_group_size(len(features), group_size)
        )
        return _enforce_sincos_pairs(clusters, features)

    # Distance-based methods
    distance_matrix = compute_feature_distance(
        X,
        measure=distance,
        y=y,
        task=task,
        sample_size=distance_sample_size,
        random_seed=random_seed,
    )
    if clustering_method == "hierarchical":
        clusters = _hierarchical_clusters(
            distance_matrix,
            linkage_method=linkage_method,
            n_clusters=_n_clusters_from_group_size(len(features), group_size),
        )
    elif clustering_method == "kmedoids":
        clusters = _pam_kmedoids(
            distance_matrix,
            n_clusters=_n_clusters_from_group_size(len(features), group_size),
        )
    else:  # community
        clusters = _community_clusters(
            distance_matrix,
            edge_threshold=edge_threshold,
            resolution=resolution,
            random_seed=random_seed,
        )
    return _enforce_sincos_pairs(clusters, features)
