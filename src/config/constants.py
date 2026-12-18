from pathlib import Path
from typing import Literal, get_args

import dotenv
import os


class Paths:
    """
    Clean organisation of relevant paths of the project to avoid things like "C:\\Users\\MaxMustermann\\Projects\\..."
    """

    PROJECT = Path(__file__).resolve().parents[2]

    # Load environment variables from .env file
    dotenv.load_dotenv(PROJECT / ".env", override=True)

    LOGS = Path(os.getenv("LOGS_DIR", "logs"))
    DATASETS = Path(os.getenv("DATASETS_DIR", "datasets"))
    EDP_DATASET_PATH = DATASETS / "edp"
    PVOD_PATH = DATASETS / "PVOD"
    REPORT = Path(os.getenv("REPORT_DIR", "report"))
    LITERATURE_STUDY = Path(os.getenv("LITERATURE_STUDY_DIR", "literature_study"))

    EXP_CONFIG_PATH = Path(os.getenv("EXP_CONFIG_DIR", "exp_configs"))

    MPLSTYLES = PROJECT / "src" / "mplstyles"


# Canonical enums. Each is declared once as a ``Literal`` so that both static type
# checkers and pydantic can use it; the ``Constants`` lists below are derived from
# these via ``get_args`` so there is exactly one place to extend when adding a
# method or model. Mirrors the idiom already used in feature_selection.stat_tests.
FSMethod = Literal[
    "SFS",
    "CSFS",
    "mutual_info",
    "f_value",
    "RF_FI",
    "mrmr",
    "boruta",
    "powershap",
    "stability",
]
Domain = Literal["wind", "pv"]
ModelName = Literal[
    "mlp", "lgbm", "gp", "xgboost", "rf", "ft_transformer", "torch_mlp", "linear"
]
FeatureSetType = Literal[
    "forecast_available",
    "digital_twin",
    "literature_minimal_fa",
    "literature_minimal_dt",
    "literature_typical_fa",
    "literature_typical_dt",
]
HPOMode = Literal["off", "on", "per_iteration", "per_feature_set"]
ClusteringMethod = Literal[
    "singletons",
    "random",
    "feature_importance",
    "hierarchical",
    "kmedoids",
    "community",
    "varclus",
]
ClusteringDistance = Literal[
    "pearson",
    "spearman",
    "kendall",
    "mutual_info",
    "distance_correlation",
    "shap",
]
LinkageMethod = Literal["median", "average", "complete"]
# Selection direction. Previously spelled inline at run_single_experiment.py and
# feature_selection.SequentialFeatureSelector; named here so the spec can reuse it.
Direction = Literal["forward", "backward"]


class Constants:
    """
    Constants used throughout the project.
    """

    CUSTOM_PARAMS = {
        "mlp": {
            "validation_fraction": 0.2,
        },
        "gp": {
            "normalize_y": True,
        },
    }
    FS_METHODS = list(get_args(FSMethod))
    DOMAINS = list(get_args(Domain))
    MODELS = list(get_args(ModelName))
    FEATURE_SET_TYPES = list(get_args(FeatureSetType))
    HPO_MODES = list(get_args(HPOMode))
    CLUSTERING_METHODS = list(get_args(ClusteringMethod))
    CLUSTERING_DISTANCES = list(get_args(ClusteringDistance))
    LINKAGE_METHODS = list(get_args(LinkageMethod))
    METRICS = {
        # metrics to be used as primary score (higher is better)
        "neg_rmse": ("rmse", "-"),
        "neg_mse": ("mse", "-"),
        # robust primary score for heavy-tailed targets (e.g. house_16h), where
        # RMSE-based decisions are dominated by a handful of extreme samples
        "neg_mae": ("mae", "-"),
        # additional metrics for evaluation
        "mse": ("mse", "+"),
        "r2": ("r2", "+"),
        "mae": ("mae", "+"),
        "rmse": ("rmse", "+"),
        "mdae": ("mdae", "+"),
        "me": ("me", "+"),
        "mde": ("mde", "+"),  # median error
        "ame": ("ame", "+"),
        "amde": ("amde", "+"),  # absolute median error
    }
    # Classification metrics (all already "higher is better", so usable as primary
    # score). For imbalanced datasets use macro_f1 or balanced_accuracy as primary:
    # accuracy can rate a selection that sacrifices minority classes as non-inferior.
    CLF_METRICS = {
        "accuracy": ("accuracy", "+"),
        "balanced_accuracy": ("balanced_accuracy", "+"),
        "macro_f1": ("macro_f1", "+"),
    }

    # Set this to True to log to the File System
    USE_FS_LOGGER = True
    # Setting for Matplotlib figures
    MATPLOTLIB_USETEX = (
        True  # Latex must be installed and be added to Path environment variable
    )
    MATPLOTLIB_FONTFAMILY = "Libertine"  # "DejaVu Sans"
    MAPTLOTLIB_FIGURE_AUTOLAYOUT = True
    # Default seed if none provided in the specific configs of the experiments
    DEFAULT_SEED = 42
