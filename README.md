# CSFS — Cluster-based Sequential Feature Selection for Renewable Energy Prediction

A research-focused Python toolkit for preprocessing, feature selection and AutoML-driven model training for renewable
energy forecasting (WT and PV power).

Table of contents

- [Project Description](#project-description)
- [Why it is useful](#why-it-is-useful)
- [Getting started](#getting-started)
    - [General Requirements](#general-requirements)
    - [Necessary steps](#necessary-steps)
- [Usage examples](#usage-examples)
    - [Re-run the experiments from the paper](#re-run-the-experiments-from-the-paper)
    - [Run a custom experiment](#run-a-custom-experiment)
    - [Run a feature selection benchmark](#run-a-feature-selection-benchmark)
    - [Generate report](#generate-report)
- [Statistical non-inferiority testing](#statistical-non-inferiority-testing)
- [Deep learning models (PyTorch)](#deep-learning-models-pytorch)
- [Testing](#testing)
- [Source directory layout](#source-directory-layout)
- [CSFS algorithm pseudocode](#csfs-algorithm-pseudocode)
- [If you need help...](#if-you-need-help)

## Project Description

This project provides the implementation of Cluster-based Sequential Feature Selection (CSFS) and supporting utilities
to build reproducible experiments for renewable energy forecasting. It integrates dataset utilities, pre-processing,
feature selection algorithms (SFS, CSFS and simple filter methods), and AutoML-backed model selection (via FLAML) with
light wrappers for common model types (MLP, GP, LightGBM, XGBoost, RandomForest, linear) as well as PyTorch deep learning
models (FT-Transformer, residual MLP).

Primary capabilities

- Load datasets and standardize preprocessing pipelines
- Extract feature sets by tag (forecast-available, digital-twin, cyclical/circular, etc.)
- Run SFS and CSFS feature selection with configurable hyperparameter tuning
- Strong feature selection baselines from the literature: MRMR, Boruta, PowerSHAP, stability selection
- Formal statistical non-inferiority testing for safe feature cluster removal (bootstrap quantile, paired t-test, Wilcoxon signed-rank; absolute/relative margins; Bonferroni correction)
- Evaluate feature selection methods on synthetic benchmark datasets with known ground-truth relevant features
  and on the real-world tabular benchmark suite of Cherepanova et al. (2023) (regression and classification)
- Log experiments to a filesystem logger
- Reproducing analysis in the paper

## Why it is useful

- The proposed feature selection method is easy to use (inherits from scikit-learn modules)
- Reproducibility of the claims
- Flexible: multiple domains (wind and pv energy) and model types
- Scalable experiments with parallel runs
- Ready-to-extend: extensible by adding new datasets, models, or feature selection methods

## Getting started

### General Requirements

- Python >= 3.11 (`.python-version` pins 3.13)
- The project metadata is defined in `pyproject.toml`.
- The lockfile `uv.lock` ensures cross-platform compatibility of dependencies. We recommend using
  the [uv package manager](https://docs.astral.sh/uv/).

### Necessary steps

We provide two options to set up and run the project:
- Using Docker (recommended for ease of setup and isolation)
- Manual local setup (if you prefer to run directly on your machine)

#### 1. Set up project and dependencies (using uv)

<details>
<summary><strong>Docker</strong></summary>

No manual setup needed.

</details>

<details>
<summary><strong>Local</strong></summary>

1. Clone the repository.
2. If necessary, install uv: See the
   official [uv install instructions](https://docs.astral.sh/uv/getting-started/installation/)
3. In the project root directory, run `uv sync` command to create and update the virtual environment `.venv`

</details>

#### 2. Download datasets

- You can skip this step if you just want to use the provided logs from the experiments in the paper, instead of
  re-running them.
- The project itself does not include the datasets, but they are publicly available:
    - PVOD dataset: https://www.doi.org/10.11922/sciencedb.01094
        - Needs to be downloaded and extracted.
        - The folder must be named `PVOD`
    - EDP dataset: https://www.edp.com/en/innovation/data
        - The EDP OpenData website offers several datasets. We require to download the following (one excel file each):
            - "Wind Turbine SCADA Signals 2016"
            - "On-site MetMast SCADA 2016"
            - "SCADA Signals of the Wind Turb" (2017 SCADA Signals)
            - "SCADA Data of Meteorological Mast on Site 2017"
            - "Logbook of Historical Failures" (Failure Logbook 2016)
            - "Record of failures history from 2017"
        - All Excel files need to be placed in a single folder called `edp`.

#### 3. Configuration

Create an .env file in the project root directory and set the following variables:

- `LOGS_DIR`: This is where the logs and results of the experiments will be saved, including for instance the best hyperparameters, metrics, selected features, ...
- `DATASETS_DIR`: The dataset path should contain the two subfolders `edp` and `PVOD` with the respective downloaded (and extracted) datasets. Folder can be empty if you only want to use the provided logs from the experiments in the paper.
- `EXP_CONFIG_DIR`: Should contain a base configuration `base.yaml` and a sub-directory `matrices` with configurable experiment parameter ranges and constraints.
- `REPORT_DIR`: This is where the reports (as Jupyter Notebooks) will be saved.
- `LITERATURE_STUDY_DIR`: Contains the csv-files with the literature study.

An example .env file is provided: `.env.example`

## Usage examples

### Re-run the experiments from the paper

Every experiment in the paper is listed in [`paper/experiments.yaml`](paper/experiments.yaml) with
its configs, results location and analysis commands. [`src/reproduce.py`](src/reproduce.py) is the
single entry point. There are two levels:

**Level 1: regenerate every table, figure and number from the archived raw results.** This takes
minutes and needs neither the datasets nor a GPU. The results archive (benchmark JSONs plus the
FSLogger artifacts the analyses read, without model files) is on Zenodo:
[10.5281/zenodo.24533778](https://doi.org/10.5281/zenodo.24533778).

```bash
uv run ./src/reproduce.py fetch --url "https://zenodo.org/records/24533778/files/results.tar.gz?download=1" \
    --sha256 1a99e5401373174099bfa629b94892ec65127317b3c13b1e2c41cb908b8d6e8d
uv run ./src/reproduce.py verify all     # every expected run present and complete
uv run ./src/reproduce.py analyze all    # writes into ${REPORT_DIR}
# Docker: docker compose run --rm reproduce analyze all
```

`fetch` puts `fs_benchmark_results/` into the repository and `logs/` into `${LOGS_DIR}`.
`verify` expands each experiment's grid or matrix with the launchers' own code and checks every
expected run. `analyze` skips the downtime analysis (issue 14), which refits models on the raw
EDP data; pass `--with-datasets` to include it.

**Level 2: re-run an experiment with the configs that produced the archive.** This takes hours to
days.

```bash
uv run ./src/reproduce.py list                       # experiment ids, roles, run status
uv run ./src/reproduce.py run X3 --workers 56        # benchmark grid (resumable)
uv run ./src/reproduce.py run RE4 --max-cpus 128     # renewables: needs the EDP/PVOD datasets
```

Benchmark grids are idempotent: a run whose output JSON exists is skipped. To start over, delete
or move the results directory first. Pin estimator threads with `FS_ESTIMATOR_N_JOBS=2` so that
`--workers` controls the real parallelism. Renewables matrices run one after another; `reproduce.py`
refuses to start while another `run_paper_experiments.py` launcher is running. To check the raw
data before a renewables re-run, use
`cd $DATASETS_DIR && sha256sum -c <repo>/paper/dataset_checksums.sha256`.

**Determinism.** Benchmark runs have HPO off and are seeded, so a re-run reproduces the archived
selection. Renewables runs tune hyperparameters with FLAML under both `max_iter: 25` and a
`train_time_limit` of 60 s, so the number of HPO trials can depend on the hardware. Level-2
renewables re-runs therefore reproduce the archived numbers within seed noise, not bit for bit.
Runs started after issue 04 record the git commit that produced them (benchmark JSON
`git_commit`, renewables `code_version.json`).

The earlier ECML experiment matrix `exp_configs/matrices/paper_grid.yaml`, its
`run_paper_experiments` Docker service and `report/02_experiment_results.ipynb` are legacy. They
do not belong to this paper and no longer run against the current code (`clustering.method:
correlation` was removed).

### Run a custom experiment

You can also run custom experiments by specifying the desired configuration in `${EXP_CONFIG_DIR}/custom_config.yaml`.

<details>
<summary><strong>Docker</strong></summary>

```bash
docker compose run --rm main --config_name custom_config
```

</details>

<details>
<summary><strong>Local</strong></summary>

```bash
uv run ./src/main.py --config_name custom_config
```

</details>

### Run a feature selection benchmark

Benchmarks with known ground-truth relevant features (and redundancy clusters) allow direct evaluation of
selection quality (precision/recall/F1, redundant picks) in addition to downstream predictive performance —
useful for fast method development iterations without the full renewable energy pipeline.

Synthetic benchmarks with ground truth: `friedman1`, `correlated_clusters` (probes the CSFS cluster mechanism
directly; fixed cluster-size variants `correlated_clusters_k2`/`_k4`/`_k8`), `linear_redundant`
(see `src/data/benchmarks.py`).

In addition, the real-world benchmark suite of Cherepanova et al. (2023) / Gorishniy et al. (2021) is available
(no ground-truth relevance; downstream performance evaluation only). Regression: `california_housing`,
`house_16h`, `year`, `microsoft`; classification: `aloi`, `covertype`, `eye_movements`, `gesture_phase`,
`helena`, `higgs` (standard 98k-sample OpenML subset), `jannis`, `otto`; plus the small `diabetes` regression
dataset. For `eye_movements`, the identifier columns `lineNo`, `assgNo`, `titleNo` and `wordNo` are dropped,
since with random row splits they leak the label. A further set of OpenML-CTR23 regression datasets
(`ctr23_*`, e.g. `ctr23_superconductivity`, `ctr23_wave_energy`; full list in `_OPENML_BENCHMARKS`) is
available as well. All except `microsoft` are downloaded automatically on first use (cached afterwards); for `microsoft`,
download MSLR-WEB10K.zip manually from the [MSLR project page](https://www.microsoft.com/en-us/research/project/mslr/)
and extract it to `${DATASETS_DIR}/MSLR-WEB10K` (or pass `--data-dir`). For classification benchmarks, the
primary metric defaults to `accuracy` (configurable via `--scoring`; regression default: `neg_rmse`).

```bash
uv run ./src/run_fs_benchmark.py --benchmark correlated_clusters --fs-method CSFS \
    --model lgbm --n-features 4 --clustering-method hierarchical \
    --clustering-distance pearson --clustering-linkage average --clustering-group-size 3 \
    --ni-test t_test --ni-margin 0.02 --ni-margin-mode relative

uv run ./src/run_fs_benchmark.py --benchmark eye_movements --fs-method CSFS \
    --model lgbm --n-features 5 --scoring accuracy --clustering-method hierarchical \
    --clustering-distance spearman --clustering-linkage complete --clustering-group-size 3
```

The results (selected features, selection quality where ground truth exists, runtime, test scores) are printed
and saved as JSON to the log directory.

#### Feature clustering for CSFS

Clustering is configured along two orthogonal axes (implementation: `src/feature_selection/clustering.py`).
All hyperparameters are explicit — each method validates that exactly the parameters it needs are provided:

- **Algorithm** (`--clustering-method` / `clustering.method`): `singletons`, `random`, `feature_importance`,
  `hierarchical` (scipy linkage: `--clustering-linkage` median/average/complete; note that median linkage is
  non-monotone and can produce dendrogram inversions), `kmedoids` (deterministic PAM; the cluster medoid is the
  first feature of each cluster), `community` (Louvain on the feature similarity graph;
  `--clustering-edge-threshold` and `--clustering-resolution`), `varclus` (divisive PCA variable clustering).
- **Distance measure** (`--clustering-distance` / `clustering.distance`, for hierarchical/kmedoids/community):
  `pearson`, `spearman`, `kendall`, `mutual_info` (Joe-transformed to a correlation scale),
  `distance_correlation` (via `dcor`), `shap` (similarity of SHAP attribution patterns of a LightGBM model —
  redundancy as the model sees it).

Cluster granularity is controlled uniformly via `--clustering-group-size` g, mapping to
k = ceil(n_features / g) clusters (`community` controls granularity via edge threshold and resolution instead).
Expensive distance measures (kendall, mutual_info, distance_correlation) can be estimated on a row subsample
via `--distance-sample-size`. sin/cos pairs from cyclical encoding always end up in the same cluster.

`--collapse-redundant` enables the CSFS cluster-collapse tier: if no whole-cluster removal passes the
non-inferiority test, CSFS tests keeping only a representative (the cluster medoid) per multi-feature cluster —
collapsing a mutually redundant cluster of size k in one iteration instead of k-1 feature-level iterations
(first-acceptance applies across tiers, consistent with fast mode). Note that a small non-inferiority margin
(e.g. `--ni-margin 0.05 --ni-margin-mode relative`) is typically required for collapses of noisy redundant
copies to pass, since dropping all but one copy loses their noise-averaging benefit.

In addition to SFS/CSFS and the filter methods, the following baselines from the literature are available as
`--fs-method` (and as `feature_selection.method` in experiment configs):

- `mrmr` — Minimum Redundancy Maximum Relevance (Peng et al., 2005), F-statistic or mutual information relevance
- `boruta` — Boruta all-relevant selection (Kursa & Rudnicki, 2010), via the `boruta` reference package
- `powershap` — PowerSHAP (Verhaeghe et al., 2022); native reimplementation on the maintained `shap` package,
  since the reference `powershap` package is incompatible with numpy >= 2
- `stability` — Stability selection (Meinshausen & Buehlmann, 2010) with Lasso or Random Forest base selectors

Method-specific options are set via `feature_selection.baseline` in the experiment config (see the commented
block in `exp_configs/base.yaml`) or via the corresponding CLI flags of `run_fs_benchmark.py`. Implementations:
`src/feature_selection/baselines.py`.

### Generate report
*Legacy (ECML paper). For this paper's tables and figures use `reproduce.py analyze` (see above).*

Requires that the experiments finished and the resulting logs are stored in `${LOGS_DIR}`. Alternatively, you can download the original logs from our [Figshare repository](https://figshare.com/s/43f9aebe17725b29eeed).

The two Jupyter Notebooks and a pickled results pandas dataframe will be saved to `${REPORT_DIR}`. The first notebook takes only a few seconds, while the second notebook takes about 4 minutes on a MacBook Air M2.

<details>
<summary><strong>Docker</strong></summary>

```bash
docker compose run --rm generate_report
```

</details>

<details>
<summary><strong>Local</strong></summary>

```bash
uv run ./src/evaluate_notebooks.py
```

</details>

## Statistical non-inferiority testing

The "safe removal" decision in CSFS is based on a formally defined one-sided non-inferiority test
(H0: the candidate feature set is worse than the baseline by at least the margin delta; H1: it is not).
See `src/feature_selection/stat_tests.py` for the formal definitions. The test is configurable in
`exp_configs/base.yaml` under `feature_selection.non_inferiority`:

- `test`: `bootstrap_quantile` (original CSFS criterion, default), `t_test` (one-sided paired t-test),
  or `wilcoxon` (one-sided Wilcoxon signed-rank test)
- `margin` / `margin_mode`: non-inferiority margin, either in absolute score units or relative to the
  magnitude of the baseline score (transfers across datasets)
- `alpha`: significance level
- `alpha_adjustment`: `none` or `bonferroni` (controls the family-wise error across the candidate clusters
  of one iteration)

All test diagnostics (p-values, lower confidence bounds, effective margins and alpha levels) are logged
under `non_inferiority/<iteration>/<candidate>/` for later analysis.

## Deep learning models (PyTorch)

In addition to the FLAML/sklearn models, two PyTorch tabular models are available as model names in the
experiment configuration (`model.name`) and are fully integrated with the FLAML HPO machinery:

- `ft_transformer`: FT-Transformer (Gorishniy et al., 2021) — a Transformer-based state-of-the-art deep
  learning model for tabular data (per-feature tokenization + Transformer encoder + [CLS] head)
- `torch_mlp`: residual MLP (ResNet-style)

Both standardize inputs/targets internally, train with AdamW and early stopping on a temporal validation
split, and run on CUDA/MPS/CPU (auto-detected). See `src/models/torch_models.py`.

## Testing

```bash
uv run pytest
```

Covers the non-inferiority tests, benchmark generators, selection-quality metrics, the PyTorch models
(including FLAML integration), and end-to-end CSFS runs on synthetic ground-truth benchmarks.

## Source directory layout

- `config/` — constants and path helpers (`config/constants.py`)
- `data/` — dataset loading and preprocessing utilities; `data/benchmarks.py` contains the feature selection benchmark datasets
- `evaluation/` — log extraction and report helpers for the legacy ECML report
- `experiments/` - contains scripts for managing and launching experiments
- `feature_selection/` — CSFS, SFS and filter-based feature selection implementations; `feature_selection/stat_tests.py` contains the formal non-inferiority tests; `feature_selection/baselines.py` contains the MRMR/Boruta/PowerSHAP/stability baselines
- `models/` — model wrappers and FLAML estimator integrations with HPO search spaces; `models/torch_models.py` contains the PyTorch tabular models
- `mplstyles/` - Matplotlib configuration files
- `notebooks/` - Notebooks with literature review and (legacy ECML) experiment results analysis
- `results_analysis/` - Utils used in the notebooks for results analysis
- `training/` — logging helpers for logging to filesystem during training and feature selection
- `utils/` — evaluation, plotting and misc. helpers
- `main.py` — CLI entrypoint to run a single experiment
- `run_paper_experiments.py` — CLI tool for running multiple experiments in parallel, e.g., to reproduce the paper results
- `run_single_experiment.py` - Contains logic for execution of a single experiment (used in `main.py`)
- `run_fs_benchmark.py` — CLI tool for evaluating feature selection methods on benchmark datasets with ground-truth relevant features
- `run_fs_benchmark_grid.py` — parallel, resumable sweep driver for `run_fs_benchmark.py` over a grid spec (`exp_configs/fs_grid_*.yaml`)
- `reproduce.py` — single entry point for reproducing the paper (`list`/`verify`/`analyze`/`run`/`fetch`/`pack`), driven by `paper/experiments.yaml`
- `analyze_*.py`, `report_renewables.py` — per-experiment analyses that write the paper's tables and figures to `${REPORT_DIR}` (called by `reproduce.py analyze`)
- `paper_figures.py`, `paper_style.py` — redraw the paper figures from the saved tables in a shared style
- `make_avail_matrices.py` — derives the availability-filtered wind matrices (issue 15)
- `evaluate_notebooks.py` — legacy ECML report runner (papermill)

Unit and integration tests live in `tests/` (top level, run with `uv run pytest`).

## CSFS algorithm pseudocode

![](./CSFS%20Pseudocode.png "Pseudocode for the Cluster-based Sequential Feature Selection Algorithm")

## If you need help...

...please open an issue on the [GitHub repository](https://github.com/dan-grm/csfs-mlwa2026/issues). Include details about your environment, steps to reproduce, and any
error messages.
