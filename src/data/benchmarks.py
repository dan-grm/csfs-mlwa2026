"""
Feature selection benchmark datasets.

Provides regression benchmarks with *known ground truth* about which features are
relevant (and which features are mutually redundant), so that feature selection
methods can be evaluated directly via selection quality (precision/recall/F1,
redundancy) instead of only via downstream predictive performance.

All benchmarks expose synthetic hourly datetimes so that they are compatible with the
temporal splitting machinery used throughout this project (DataUtils.get_time_split_indices).

Benchmarks
----------
- friedman1: Classic FS benchmark (Friedman, 1991). y depends nonlinearly on the first
  5 of n features; the remaining features are pure noise.
- correlated_clusters: Synthetic benchmark that directly probes the CSFS mechanism.
  Informative latent signals are observed through several noisy, highly correlated
  copies (-> ground-truth redundancy clusters), plus pure noise features. A good
  selector should pick (at least) one feature per informative cluster and nothing else.
- linear_redundant: Linear target on a subset of features, with exact linear
  combinations of informative features appended as redundant features.
- california_housing / diabetes: Real-world tabular regression datasets without
  ground-truth relevance (downstream performance evaluation only).

Real-world benchmark suite (no ground-truth relevance, downstream evaluation only),
following the dataset collection used by Cherepanova et al. (2023) / Gorishniy et al. (2021):
- Regression: california_housing (CH), house_16h (HO), year (YE), microsoft (MI; manual
  download of MSLR-WEB10K required).
- Classification: aloi (AL), covertype (CO), eye_movements (EY), gesture_phase (GE),
  helena (HE), higgs (HI; the standard 98k-sample OpenML subset), jannis (JA), otto (OT).

All real-world datasets are row-shuffled with a fixed seed before synthetic datetimes are
assigned, because OpenML data is often ordered (e.g. by class), which would otherwise bias
the temporal splits. Classification targets are encoded as integer codes.
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Optional, cast

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.datasets import (
    fetch_california_housing,
    fetch_covtype,
    fetch_openml,
    load_diabetes,
    load_svmlight_files,
    make_friedman1,
)

from config.constants import Paths


@dataclass
class FSBenchmark:
    """
    A regression dataset for benchmarking feature selection methods.

    :param name: Identifier of the benchmark.
    :param X: Feature DataFrame of shape (n_samples, n_features).
    :param y: Target Series of shape (n_samples,).
    :param datetimes: Synthetic (or real) datetimes of shape (n_samples,) for temporal splits.
    :param relevant_features: Ground-truth relevant feature names; None if unknown.
    :param redundancy_groups: Groups of mutually redundant features (each group carries
        the same information); None if unknown. Features not listed are non-redundant.
    :param task: Learning task; currently always 'regression'.
    :param signal_loadings: Optional (n_signal_features x n_latent) matrix expressing each
        signal feature as an exact linear combination of latent informative directions.
        If given, selection quality is scored against the span of these directions
        (see selection_scores) instead of against feature names.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    datetimes: pd.Series
    relevant_features: Optional[list[str]] = None
    redundancy_groups: Optional[list[list[str]]] = None
    task: str = "regression"
    description: str = ""
    signal_loadings: Optional[pd.DataFrame] = None

    @property
    def feature_names(self) -> list[str]:
        return self.X.columns.tolist()


def _make_datetimes(n_samples: int, start: str = "2020-01-01") -> pd.Series:
    return pd.Series(
        pd.date_range(start=start, periods=n_samples, freq="h"), name="Timestamp"
    )


def make_friedman1_benchmark(
    n_samples: int = 2000,
    n_noise_features: int = 15,
    noise: float = 1.0,
    random_seed: int = 42,
) -> FSBenchmark:
    """
    Friedman #1 regression benchmark: y = 10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4 + e.
    Features x0..x4 are informative, all further features are independent noise.
    :param n_samples: Number of samples.
    :param n_noise_features: Number of pure noise features appended to the 5 informative ones.
    :param noise: Standard deviation of the Gaussian target noise.
    :param random_seed: Random seed.
    :return: FSBenchmark with ground-truth relevant features.
    """
    n_features = 5 + n_noise_features
    X, y = make_friedman1(
        n_samples=n_samples,
        n_features=n_features,
        noise=noise,
        random_state=random_seed,
    )
    informative = [f"inf_{i}" for i in range(5)]
    noise_features = [f"noise_{i}" for i in range(n_noise_features)]
    feature_names = informative + noise_features
    return FSBenchmark(
        name="friedman1",
        X=pd.DataFrame(X, columns=feature_names),
        y=pd.Series(y, name="target"),
        datetimes=_make_datetimes(n_samples),
        relevant_features=informative,
        redundancy_groups=None,
        description="Friedman #1: 5 informative features, rest is independent noise.",
    )


def make_correlated_clusters_benchmark(
    n_samples: int = 2000,
    n_informative: int = 4,
    n_copies_per_informative: int = 3,
    n_noise_features: int = 8,
    copy_noise: float = 0.1,
    target_noise: float = 0.5,
    random_seed: int = 42,
    name: str = "correlated_clusters",
) -> FSBenchmark:
    """
    Synthetic benchmark with ground-truth redundancy clusters, designed to probe the
    core CSFS assumption: each informative latent signal z_j is observed through
    several noisy, highly correlated copies; additionally pure noise features exist.

    The target is a nonlinear function of the latent signals:
        y = sum_j a_j * z_j + b_j * z_j^2 + interaction terms + noise

    An ideal selector picks exactly one feature per informative cluster and no noise
    features.

    :param n_samples: Number of samples.
    :param n_informative: Number of informative latent signals (= redundancy clusters).
    :param n_copies_per_informative: Number of observed correlated copies per latent signal.
    :param n_noise_features: Number of pure noise features.
    :param copy_noise: Std of the Gaussian noise added to each copy (relative to z ~ N(0,1));
        smaller values -> higher within-cluster correlation.
    :param target_noise: Std of the Gaussian target noise.
    :param random_seed: Random seed.
    :param name: Benchmark name (allows registering variants with different redundancy depth).
    :return: FSBenchmark with ground-truth relevant features and redundancy groups.
    """
    rng = np.random.default_rng(random_seed)
    z = rng.standard_normal((n_samples, n_informative))

    columns = {}
    redundancy_groups = []
    for j in range(n_informative):
        group = []
        for c in range(n_copies_per_informative):
            fname = f"signal_{j}_copy_{c}"
            columns[fname] = z[:, j] + copy_noise * rng.standard_normal(n_samples)
            group.append(fname)
        redundancy_groups.append(group)

    for k in range(n_noise_features):
        columns[f"noise_{k}"] = rng.standard_normal(n_samples)

    # Nonlinear target on the latent signals
    coefs_lin = rng.uniform(1.0, 3.0, size=n_informative)
    coefs_quad = rng.uniform(0.5, 1.5, size=n_informative)
    y = z @ coefs_lin + (z**2) @ coefs_quad
    for j in range(n_informative - 1):
        y = y + z[:, j] * z[:, j + 1]
    y = y + target_noise * rng.standard_normal(n_samples)

    relevant = [g[0] for g in redundancy_groups]  # one representative per cluster

    return FSBenchmark(
        name=name,
        X=pd.DataFrame(columns),
        y=pd.Series(y, name="target"),
        datetimes=_make_datetimes(n_samples),
        relevant_features=relevant,
        redundancy_groups=redundancy_groups,
        description=(
            f"{n_informative} latent signals observed via {n_copies_per_informative} "
            f"correlated copies each (ground-truth clusters) + {n_noise_features} noise features."
        ),
    )


def make_linear_redundant_benchmark(
    n_samples: int = 2000,
    n_informative: int = 5,
    n_redundant: int = 5,
    n_noise_features: int = 10,
    target_noise: float = 0.5,
    random_seed: int = 42,
) -> FSBenchmark:
    """
    Linear regression benchmark with exactly redundant features: the redundant features
    are random linear combinations of the informative features (no added noise), so any
    subset containing the informative information suffices.
    :param n_samples: Number of samples.
    :param n_informative: Number of informative features.
    :param n_redundant: Number of redundant features (linear combinations of informative ones).
    :param n_noise_features: Number of pure noise features.
    :param target_noise: Std of the Gaussian target noise.
    :param random_seed: Random seed.
    :return: FSBenchmark with ground-truth relevant features.
    """
    rng = np.random.default_rng(random_seed)
    X_inf = rng.standard_normal((n_samples, n_informative))
    mix = rng.uniform(-1.0, 1.0, size=(n_informative, n_redundant))
    X_red = X_inf @ mix
    X_noise = rng.standard_normal((n_samples, n_noise_features))

    informative = [f"inf_{i}" for i in range(n_informative)]
    redundant = [f"red_{i}" for i in range(n_redundant)]
    noise_features = [f"noise_{i}" for i in range(n_noise_features)]

    X = pd.DataFrame(
        np.hstack([X_inf, X_red, X_noise]),
        columns=informative + redundant + noise_features,
    )
    coefs = rng.uniform(1.0, 3.0, size=n_informative)
    y = X_inf @ coefs + target_noise * rng.standard_normal(n_samples)

    return FSBenchmark(
        name="linear_redundant",
        X=X,
        y=pd.Series(y, name="target"),
        datetimes=_make_datetimes(n_samples),
        relevant_features=informative,
        redundancy_groups=None,  # redundancy is spread across linear combinations
        # Any n_informative linearly independent signal features carry the full signal,
        # so selection is scored against the span of the informative directions.
        signal_loadings=pd.DataFrame(
            np.hstack([np.eye(n_informative), mix]).T,
            index=informative + redundant,
        ),
        description=(
            f"Linear target on {n_informative} features, {n_redundant} exact linear "
            f"combinations as redundant features + {n_noise_features} noise features."
        ),
    )


def _ensure_numeric_features(X: pd.DataFrame) -> pd.DataFrame:
    """Encode any non-numeric feature columns as integer category codes."""
    X = X.copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category").cat.codes
    return X


def _shuffle_and_pack(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    description: str,
    random_seed: int = 42,
) -> FSBenchmark:
    """
    Shuffle rows with a fixed seed, encode the target, attach synthetic datetimes and
    pack everything into an FSBenchmark. Shuffling is required because real-world
    datasets are often ordered (e.g. by class or location), which would bias the
    row-order-based temporal splits.
    """
    rng = np.random.default_rng(random_seed)
    perm = rng.permutation(len(X))
    X = X.iloc[perm].reset_index(drop=True)
    y = y.iloc[perm].reset_index(drop=True)
    if task == "classification":
        y = pd.Series(y.astype("category").cat.codes.to_numpy(), name="target")
    else:
        y = pd.Series(pd.to_numeric(y).to_numpy(), name="target")
    return FSBenchmark(
        name=name,
        X=X,
        y=y,
        datetimes=_make_datetimes(len(X)),
        task=task,
        description=description,
    )


def load_california_housing_benchmark(random_seed: int = 42) -> FSBenchmark:
    """
    California housing dataset (20640 samples, 8 features). No ground-truth relevance.
    Downloads the data on first use (cached by scikit-learn afterwards).
    :param random_seed: Seed for the row shuffle (the raw data is ordered geographically).
    :return: FSBenchmark without ground-truth relevant features.
    """
    X_raw, y_raw = fetch_california_housing(as_frame=True, return_X_y=True)
    return _shuffle_and_pack(
        name="california_housing",
        X=pd.DataFrame(X_raw),
        y=pd.Series(y_raw),
        task="regression",
        description="California housing (real-world, no ground-truth relevance).",
        random_seed=random_seed,
    )


def load_diabetes_benchmark(random_seed: int = 42) -> FSBenchmark:
    """
    Diabetes dataset (442 samples, 10 features), bundled with scikit-learn.
    No ground-truth relevance.
    :param random_seed: Seed for the row shuffle.
    :return: FSBenchmark without ground-truth relevant features.
    """
    X_raw, y_raw = load_diabetes(as_frame=True, scaled=True, return_X_y=True)
    return _shuffle_and_pack(
        name="diabetes",
        X=pd.DataFrame(X_raw),
        y=pd.Series(y_raw),
        task="regression",
        description="Diabetes (real-world, no ground-truth relevance).",
        random_seed=random_seed,
    )


# Identifier/position columns removed before use. eye_movements: lineNo is a running row index and
# assgNo/titleNo/wordNo identify the reading assignment, sentence and word; with random row splits they
# let a model read labels off neighbouring rows (1-NN on lineNo alone beats LightGBM on all features).
_OPENML_DROP_COLUMNS: dict[str, list[str]] = {
    "eye_movements": ["lineNo", "assgNo", "titleNo", "wordNo"],
}

# OpenML-hosted real-world benchmarks: name -> (data_id, task, sparse, description).
# data_ids verified against the OpenML API; fetch_openml caches downloads locally.
_OPENML_BENCHMARKS: dict[str, tuple[int, str, bool, str]] = {
    "aloi": (
        1592,
        "classification",
        True,
        "ALOI (AL): 108000 small object images, 128 features, 1000 classes.",
    ),
    "eye_movements": (
        1044,
        "classification",
        False,
        "Eye Movements (EY): eye movement trajectories, 3 classes.",
    ),
    "gesture_phase": (
        4538,
        "classification",
        False,
        "Gesture Phase Segmentation (GE): processed gesture features, 5 classes.",
    ),
    "helena": (
        41169,
        "classification",
        False,
        "Helena (HE): anonymized AutoML challenge dataset, 100 classes.",
    ),
    "higgs": (
        23512,
        "classification",
        False,
        "HIGGS (HI): simulated particle collisions, standard 98k-sample OpenML subset, binary.",
    ),
    "house_16h": (
        574,
        "regression",
        False,
        "House 16H (HO): house pricing regression, 16 features.",
    ),
    "jannis": (
        41168,
        "classification",
        False,
        "Jannis (JA): anonymized AutoML challenge dataset, 4 classes.",
    ),
    "otto": (
        45548,
        "classification",
        False,
        "Otto Group (OT): product categories, 93 features, 9 classes.",
    ),
    "year": (
        44027,
        "regression",
        False,
        "Year (YE): YearPredictionMSD, release year from audio features, 90 features.",
    ),
    # --- Held-out confirmatory suite: OpenML-CTR23 (Fischer et al., 2023; study 353) ---
    # Never used during CSFS development. Pre-registered selection rule and the per-dataset
    # scoring decisions: exp_configs/fs_grid_confirmatory.yaml.
    "ctr23_geographical_origin_of_music": (
        44965,
        "regression",
        False,
        "CTR23 geographical origin of music: latitude from audio features, 116 features.",
    ),
    "ctr23_superconductivity": (
        44964,
        "regression",
        False,
        "CTR23 superconductivity: critical temperature from material properties, 81 features.",
    ),
    "ctr23_wave_energy": (
        44975,
        "regression",
        False,
        "CTR23 wave energy: total farm power from buoy positions/powers, 48 features.",
    ),
    "ctr23_pumadyn32nh": (
        44981,
        "regression",
        False,
        "CTR23 pumadyn32nh: simulated robot-arm angular acceleration, 32 features.",
    ),
    "ctr23_fifa": (
        45012,
        "regression",
        False,
        "CTR23 FIFA: player wage from player attributes, 28 features.",
    ),
    "ctr23_cpu_activity": (
        44978,
        "regression",
        False,
        "CTR23 CPU activity: user-mode CPU time from system activity, 21 features.",
    ),
    "ctr23_kings_county": (
        44989,
        "regression",
        False,
        "CTR23 Kings County: house sale price, 21 features.",
    ),
    "ctr23_sarcos": (
        44976,
        "regression",
        False,
        "CTR23 SARCOS: robot-arm inverse dynamics (torque), 21 features.",
    ),
    "ctr23_video_transcoding": (
        44974,
        "regression",
        False,
        "CTR23 video transcoding: transcoding time from video/codec parameters, 18 features.",
    ),
    "ctr23_miami_housing": (
        44983,
        "regression",
        False,
        "CTR23 Miami housing: house sale price, 15 features.",
    ),
    "ctr23_naval_propulsion_plant": (
        44969,
        "regression",
        False,
        "CTR23 naval propulsion plant: compressor decay state coefficient, 14 features.",
    ),
    "ctr23_grid_stability": (
        44973,
        "regression",
        False,
        "CTR23 grid stability: electrical grid stability margin, 12 features.",
    ),
}


def load_openml_benchmark(name: str, random_seed: int = 42) -> FSBenchmark:
    """
    Load one of the OpenML-hosted real-world benchmarks defined in _OPENML_BENCHMARKS.
    Downloads on first use (cached by scikit-learn afterwards). No ground-truth relevance.
    :param name: Benchmark name (key of _OPENML_BENCHMARKS).
    :param random_seed: Seed for the row shuffle.
    :return: FSBenchmark without ground-truth relevant features.
    """
    data_id, task, is_sparse, description = _OPENML_BENCHMARKS[name]
    if is_sparse:
        # Sparse ARFF cannot be loaded as a DataFrame directly
        data = fetch_openml(data_id=data_id, as_frame=False)
        X_arr = data.data
        if scipy.sparse.issparse(X_arr):
            X_arr = cast(Any, X_arr).toarray()
        X = pd.DataFrame(
            np.asarray(X_arr, dtype=np.float32), columns=list(data.feature_names)
        )
        y = pd.Series(data.target)
    else:
        data = fetch_openml(data_id=data_id, as_frame=True)
        X = _ensure_numeric_features(pd.DataFrame(data.data))
        y = pd.Series(data.target)
    drop_cols = _OPENML_DROP_COLUMNS.get(name, [])
    missing = [c for c in drop_cols if c not in X.columns]
    if missing:
        raise ValueError(f"{name}: columns to drop not found: {missing}")
    X = X.drop(columns=drop_cols)
    # Drop rows with missing features (e.g. higgs has a single NaN row); not all
    # estimators/selectors in the benchmark accept NaN natively.
    complete = ~X.isna().any(axis=1)
    if not complete.all():
        X, y = X.loc[complete].reset_index(drop=True), y.loc[complete].reset_index(drop=True)
    return _shuffle_and_pack(
        name=name, X=X, y=y, task=task, description=description, random_seed=random_seed
    )


def load_covertype_benchmark(random_seed: int = 42) -> FSBenchmark:
    """
    Covertype dataset (CO): 581012 samples, 54 features, 7 forest cover type classes.
    Downloads on first use (cached by scikit-learn afterwards). No ground-truth relevance.
    :param random_seed: Seed for the row shuffle.
    :return: FSBenchmark without ground-truth relevant features.
    """
    X_raw, y_raw = fetch_covtype(as_frame=True, return_X_y=True)
    return _shuffle_and_pack(
        name="covertype",
        X=pd.DataFrame(X_raw),
        y=pd.Series(y_raw),
        task="classification",
        description="Covertype (CO): forest cover types, 54 cartographic features, 7 classes.",
        random_seed=random_seed,
    )


def load_microsoft_benchmark(
    data_dir: Optional[str | Path] = None,
    fold: str = "Fold1",
    random_seed: int = 42,
) -> FSBenchmark:
    """
    Microsoft MSLR-WEB10K (MI): ~1.2M query-document pairs with 136 features; the
    relevance label (0-4) is treated as a regression target (as in Gorishniy et al., 2021).

    Requires a manual download: get MSLR-WEB10K.zip from
    https://www.microsoft.com/en-us/research/project/mslr/ and extract it so that
    <data_dir>/<fold>/{train.txt,vali.txt,test.txt} exist. All three files of the fold
    are concatenated (the project applies its own splits).

    :param data_dir: Directory with the extracted folds. Default: <DATASETS_DIR>/MSLR-WEB10K.
    :param fold: Which of the five folds to load (each fold contains the full data).
    :param random_seed: Seed for the row shuffle.
    :return: FSBenchmark without ground-truth relevant features.
    """
    data_dir = Path(data_dir) if data_dir is not None else Paths.DATASETS / "MSLR-WEB10K"
    files = [data_dir / fold / split for split in ("train.txt", "vali.txt", "test.txt")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(
            f"MSLR-WEB10K files not found: {missing}. Download MSLR-WEB10K.zip from "
            "https://www.microsoft.com/en-us/research/project/mslr/ and extract it to "
            f"{data_dir} (so that {data_dir / fold / 'train.txt'} exists)."
        )
    parts = load_svmlight_files([str(f) for f in files], n_features=136, query_id=True)
    X_parts, y_parts = parts[0::3], parts[1::3]
    # Densify into a preallocated array part by part to avoid holding all dense parts
    # plus their concatenated copy in memory at once (~1.2M x 136 in total)
    X_arr = np.empty((sum(p.shape[0] for p in X_parts), 136), dtype=np.float32)
    row = 0
    for p in X_parts:
        X_arr[row : row + p.shape[0]] = cast(Any, p).todense()
        row += p.shape[0]
    y_arr = np.concatenate([np.asarray(p) for p in y_parts])
    X = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(1, 137)])
    return _shuffle_and_pack(
        name="microsoft",
        X=X,
        y=pd.Series(y_arr),
        task="regression",
        description=(
            "Microsoft MSLR-WEB10K (MI): search result relevance (0-4) as regression "
            "target, 136 features."
        ),
        random_seed=random_seed,
    )


BENCHMARK_REGISTRY = {
    "friedman1": make_friedman1_benchmark,
    "correlated_clusters": make_correlated_clusters_benchmark,
    # Variants with increasing redundancy depth (copies per cluster), to stress the
    # clustering quality and the cluster-collapse tier. n_informative stays at 4.
    "correlated_clusters_k2": partial(
        make_correlated_clusters_benchmark, n_copies_per_informative=2,
        name="correlated_clusters_k2",
    ),
    "correlated_clusters_k4": partial(
        make_correlated_clusters_benchmark, n_copies_per_informative=4,
        name="correlated_clusters_k4",
    ),
    "correlated_clusters_k8": partial(
        make_correlated_clusters_benchmark, n_copies_per_informative=8,
        name="correlated_clusters_k8",
    ),
    "linear_redundant": make_linear_redundant_benchmark,
    "california_housing": load_california_housing_benchmark,
    "diabetes": load_diabetes_benchmark,
    "covertype": load_covertype_benchmark,
    "microsoft": load_microsoft_benchmark,
    **{name: partial(load_openml_benchmark, name) for name in _OPENML_BENCHMARKS},
}


def get_benchmark(name: str, **kwargs) -> FSBenchmark:
    """
    Instantiate a benchmark by name.
    :param name: One of BENCHMARK_REGISTRY's keys.
    :param kwargs: Passed to the respective factory (e.g., n_samples, random_seed).
    :return: FSBenchmark instance.
    """
    if name not in BENCHMARK_REGISTRY:
        raise ValueError(
            f"Unknown benchmark '{name}'. Available: {sorted(BENCHMARK_REGISTRY)}"
        )
    return BENCHMARK_REGISTRY[name](**kwargs)


def selection_scores(
    selected_features: list[str],
    relevant_features: list[str],
    all_features: list[str],
    redundancy_groups: Optional[list[list[str]]] = None,
    signal_loadings: Optional[pd.DataFrame] = None,
) -> dict[str, float]:
    """
    Computes selection quality metrics of a feature selection result against ground truth.

    A selected feature counts as a true positive if it is relevant itself or belongs to
    a redundancy group that contains a relevant feature (selecting any representative
    of an informative cluster is correct).

    :param selected_features: Features chosen by the selector.
    :param relevant_features: Ground-truth relevant features.
    :param all_features: All candidate features of the dataset.
    :param redundancy_groups: Optional groups of mutually redundant features.
    :param signal_loadings: Optional loadings of the signal features on the latent
        informative directions (rows: features). If given, scoring is span-based, the
        analogue of group scoring for exact linear redundancy: a selected feature is a true
        positive if it is a signal feature; recall is rank(selected signal loadings) /
        rank(all signal loadings), i.e. the share of the informative subspace covered;
        redundant_picks counts selected signal features that add no rank.
    :return: Dict with precision, recall, f1, n_selected and (if redundancy_groups or
        signal_loadings are given) group_recall (fraction of informative groups / subspace
        covered) and redundant_picks (number of selected features that duplicate already
        covered information).
    """
    selected = set(selected_features)
    relevant = set(relevant_features)
    unknown = selected - set(all_features)
    if unknown:
        raise ValueError(f"Selected features not in all_features: {sorted(unknown)}")

    if signal_loadings is not None:
        sig = [f for f in selected_features if f in signal_loadings.index]
        full_rank = np.linalg.matrix_rank(signal_loadings.values)
        rank = np.linalg.matrix_rank(signal_loadings.loc[sig].values) if sig else 0
        precision = len(sig) / len(selected) if selected else 0.0
        recall = rank / full_rank if full_rank else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_selected": float(len(selected)),
            "group_recall": recall,
            "redundant_picks": float(len(sig) - rank),
        }

    # Map each feature to its redundancy group id (or its own singleton group)
    feature_to_group: dict[str, int] = {}
    groups: list[set[str]] = []
    if redundancy_groups is not None:
        for group in redundancy_groups:
            groups.append(set(group))
            for f in group:
                feature_to_group[f] = len(groups) - 1
    for f in all_features:
        if f not in feature_to_group:
            groups.append({f})
            feature_to_group[f] = len(groups) - 1

    relevant_group_ids = {feature_to_group[f] for f in relevant}

    true_positives = [f for f in selected if feature_to_group[f] in relevant_group_ids]
    precision = len(true_positives) / len(selected) if selected else 0.0

    covered_group_ids = {feature_to_group[f] for f in true_positives}
    recall = (
        len(covered_group_ids) / len(relevant_group_ids) if relevant_group_ids else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    scores = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_selected": float(len(selected)),
    }
    if redundancy_groups is not None:
        scores["group_recall"] = recall
        scores["redundant_picks"] = float(len(true_positives) - len(covered_group_ids))
    return scores
