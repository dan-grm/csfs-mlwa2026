"""
Strong feature selection baselines for comparison with CSFS.

Implements the baselines requested in the ECML PKDD reviews:

- MRMRSelector: Minimum Redundancy Maximum Relevance (Peng et al., 2005), greedy
  quotient criterion: at each step the feature maximizing
  relevance(f, y) / mean redundancy(f, selected) is added, with relevance = mutual
  information (default) or F-statistic and redundancy = mean absolute Pearson
  correlation.
- BorutaSelector: Boruta all-relevant feature selection (Kursa & Rudnicki, 2010),
  wrapping the reference implementation BorutaPy with a Random Forest.
- PowerSHAPSelector: PowerSHAP (Verhaeghe et al., 2022). Native reimplementation on
  top of the maintained `shap` package, because the reference `powershap` package
  pins a shap version that is incompatible with numpy >= 2: a known-irrelevant
  uniform random feature is added, the model is trained over several iterations with
  different seeds/splits, and a feature is selected if its mean(|SHAP|) impact
  distribution exceeds the random feature's mean impact significantly.
- StabilitySelector: Stability selection (Meinshausen & Buehlmann, 2010): the Lasso
  path over a fixed penalty grid is computed on many random subsamples; features are
  ranked by their maximum selection probability over the penalty region with at most
  q = n_features_to_select expected selections (a Random Forest top-k base is also
  available).

All selectors are scikit-learn compatible (fit/transform) and follow the CSFS
convention that get_support()/get_feature_names_out() return *feature names*.
They expect X as a pandas DataFrame.
"""

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.linear_model import lasso_path
from sklearn.preprocessing import StandardScaler


class _NamedSelectorMixin(BaseEstimator, TransformerMixin):
    """Common transform/support API; subclasses must set self.selected_features_ in fit."""

    selected_features_: list[str]
    n_features_to_select: int

    def _check_fitted(self):
        if not hasattr(self, "selected_features_"):
            raise RuntimeError("Selector has not been fitted yet.")

    def get_support(self) -> list[str]:
        self._check_fitted()
        return self.selected_features_

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return self.get_support()

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        return X.loc[:, self.get_support()]

    @staticmethod
    def _validate_X_y(X, y) -> tuple[pd.DataFrame, np.ndarray]:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X must be a pandas DataFrame")
        y = np.asarray(y).ravel()
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")
        return X, y

    def _validate_n_features_to_select(self, features: list[str]) -> None:
        if not 1 <= self.n_features_to_select <= len(features):
            raise ValueError("n_features_to_select must be in [1, n_features].")


class MRMRSelector(_NamedSelectorMixin):
    """
    Minimum Redundancy Maximum Relevance (Peng et al., 2005), greedy quotient criterion.

    Relevance is the mutual information ('mi', default) or the F-statistic ('f') of
    each feature with the target; redundancy is always the mean absolute Pearson
    correlation with the already selected features (not MI, so this is neither the
    pure MIQ nor the pure FCQ scheme of Ding & Peng: with 'f' it equals FCQ, with
    'mi' it is an MI-relevance / correlation-redundancy hybrid). The first feature is
    the most relevant one; each subsequent feature maximizes
    relevance / (mean redundancy + eps).

    :param n_features_to_select: Number of features to select.
    :param relevance: 'f' (F-statistic, linear) or 'mi' (mutual information, captures
        nonlinear dependence; recommended for nonlinear targets).
    :param random_seed: Seed for the mutual information estimator.
    """

    def __init__(
        self,
        n_features_to_select: int,
        relevance: Literal["f", "mi"] = "mi",
        random_seed: Optional[int] = None,
    ):
        self.n_features_to_select = n_features_to_select
        self.relevance = relevance
        self.random_seed = random_seed

    def fit(self, X: pd.DataFrame, y=None):
        X, y = self._validate_X_y(X, y)
        features = X.columns.tolist()
        self._validate_n_features_to_select(features)

        if self.relevance == "f":
            relevance = f_regression(X.values, y)[0]
        elif self.relevance == "mi":
            relevance = mutual_info_regression(
                X.values, y, random_state=self.random_seed
            )
        else:
            raise ValueError(f"Unknown relevance '{self.relevance}'")
        relevance = pd.Series(relevance, index=features).clip(lower=0)

        corr = X.corr().abs().fillna(0.0)
        eps = 1e-12

        selected = [relevance.idxmax()]
        while len(selected) < self.n_features_to_select:
            remaining = [f for f in features if f not in selected]
            redundancy = corr.loc[remaining, selected].mean(axis=1)
            quotient = relevance[remaining] / (redundancy + eps)
            selected.append(quotient.idxmax())

        self.relevance_ = relevance
        self.selected_features_ = selected
        return self


class BorutaSelector(_NamedSelectorMixin):
    """
    Boruta all-relevant feature selection (Kursa & Rudnicki, 2010) via BorutaPy with
    a Random Forest. Real features are compared against permuted "shadow" copies; a
    feature is confirmed if its importance significantly exceeds the best shadow.

    Boruta determines the number of relevant features itself. If
    n_features_to_select is given, the BorutaPy ranking (confirmed first, then
    tentative/rejected, ties broken by Random Forest importance) is cut at k so the
    method is comparable to fixed-size selectors.

    :param n_features_to_select: Optional fixed selection size (see above).
    :param max_iter: Maximum Boruta iterations.
    :param alpha: Significance level of the Boruta two-sided binomial tests.
    :param max_depth: Max depth of the Random Forest trees (Boruta recommends 3-7).
    :param random_seed: Random seed.
    :param n_jobs: Parallel jobs for the Random Forest.
    """

    def __init__(
        self,
        n_features_to_select: Optional[int] = None,
        max_iter: int = 100,
        alpha: float = 0.05,
        max_depth: int = 7,
        random_seed: Optional[int] = None,
        n_jobs: int = 1,
    ):
        self.n_features_to_select = n_features_to_select
        self.max_iter = max_iter
        self.alpha = alpha
        self.max_depth = max_depth
        self.random_seed = random_seed
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y=None):
        X, y = self._validate_X_y(X, y)
        features = X.columns.tolist()

        rf = RandomForestRegressor(
            max_depth=self.max_depth,
            n_jobs=self.n_jobs,
            random_state=self.random_seed,
        )
        boruta = BorutaPy(
            rf,
            n_estimators="auto",
            max_iter=self.max_iter,
            alpha=self.alpha,
            random_state=self.random_seed,
            verbose=0,
        )
        boruta.fit(X.values, y)

        self.support_mask_ = boruta.support_.copy()
        self.ranking_ = boruta.ranking_.copy()
        confirmed = [f for f, s in zip(features, boruta.support_) if s]

        if self.n_features_to_select is None:
            self.selected_features_ = confirmed
        else:
            self._validate_n_features_to_select(features)
            # Tie-break the Boruta ranking by RF importance on the full feature set
            importance_rf = RandomForestRegressor(
                max_depth=self.max_depth,
                n_estimators=200,
                n_jobs=self.n_jobs,
                random_state=self.random_seed,
            ).fit(X.values, y)
            order = sorted(
                range(len(features)),
                key=lambda i: (self.ranking_[i], -importance_rf.feature_importances_[i]),
            )
            self.selected_features_ = [
                features[i] for i in order[: self.n_features_to_select]
            ]
            if len(confirmed) != self.n_features_to_select:
                logging.info(
                    f"[BorutaSelector] Boruta confirmed {len(confirmed)} features, "
                    f"selection cut to n_features_to_select={self.n_features_to_select} via ranking."
                )
        return self


class PowerSHAPSelector(_NamedSelectorMixin):
    """
    PowerSHAP feature selection (Verhaeghe et al., 2022), reimplemented on the
    maintained `shap` package (the reference `powershap` package is incompatible
    with numpy >= 2).

    Procedure: a uniform random feature (known to be irrelevant) is appended to X.
    Over `power_iterations` runs with different seeds, the model is trained on a
    random train split and the mean absolute SHAP value per feature is computed on
    the held-out split. For each real feature, the empirical p-value is the fraction
    of iterations in which its impact does not exceed the random feature's mean
    impact. Features with p < alpha are selected.

    Note: the p-value is continuity-corrected, (failures + 1) / (power_iterations + 1),
    so its minimum is 1 / (power_iterations + 1). With the default power_iterations=10
    this is 1/11 > alpha = 0.01, so the significance test never rejects and no feature
    is "significant". Under a fixed budget (n_features_to_select given) the selection
    is therefore the ranking by p-value, i.e. by the number of iterations in which a
    feature beats the random feature's mean impact, with ties broken by mean |SHAP|.

    :param estimator_name: Tree-based model used for SHAP computation: 'lgbm',
        'xgboost', or 'rf' (TreeExplainer requirement).
    :param power_iterations: Number of training repetitions.
    :param alpha: Significance level for the empirical p-values.
    :param val_fraction: Fraction of samples held out per iteration for SHAP computation.
    :param n_features_to_select: Optional fixed selection size; if given, features are
        ranked by (p-value, -mean impact) and cut at k.
    :param random_seed: Base random seed (iteration i uses random_seed + i).
    :param n_jobs: Parallel jobs for the model.
    """

    def __init__(
        self,
        estimator_name: Literal["lgbm", "xgboost", "rf"] = "lgbm",
        power_iterations: int = 10,
        alpha: float = 0.01,
        val_fraction: float = 0.2,
        n_features_to_select: Optional[int] = None,
        random_seed: Optional[int] = None,
        n_jobs: int = 1,
    ):
        self.estimator_name = estimator_name
        self.power_iterations = power_iterations
        self.alpha = alpha
        self.val_fraction = val_fraction
        self.n_features_to_select = n_features_to_select
        self.random_seed = random_seed
        self.n_jobs = n_jobs

    def _make_model(self, seed: int):
        if self.estimator_name == "lgbm":
            from lightgbm import LGBMRegressor

            return LGBMRegressor(random_state=seed, n_jobs=self.n_jobs, verbose=-1)
        elif self.estimator_name == "xgboost":
            from xgboost import XGBRegressor

            return XGBRegressor(random_state=seed, n_jobs=self.n_jobs)
        elif self.estimator_name == "rf":
            return RandomForestRegressor(random_state=seed, n_jobs=self.n_jobs)
        raise ValueError(
            f"estimator_name must be a tree-based model ('lgbm', 'xgboost', 'rf') "
            f"for TreeExplainer-based SHAP computation, got '{self.estimator_name}'."
        )

    def fit(self, X: pd.DataFrame, y=None):
        import shap

        X, y = self._validate_X_y(X, y)
        features = X.columns.tolist()
        base_seed = self.random_seed if self.random_seed is not None else 0
        random_col = "__powershap_random__"
        if random_col in features:
            raise ValueError(f"X must not contain a column named '{random_col}'.")

        impacts = np.zeros((self.power_iterations, len(features) + 1))
        n_val = max(1, int(len(X) * self.val_fraction))
        for i in range(self.power_iterations):
            seed = base_seed + i
            rng = np.random.default_rng(seed)
            X_i = X.copy()
            X_i[random_col] = rng.uniform(size=len(X))

            perm = rng.permutation(len(X_i))
            val_idx, train_idx = perm[:n_val], perm[n_val:]
            model = self._make_model(seed)
            model.fit(X_i.iloc[train_idx], y[train_idx])
            shap_values = shap.TreeExplainer(model).shap_values(X_i.iloc[val_idx])
            impacts[i] = np.abs(shap_values).mean(axis=0)

        random_mean_impact = impacts[:, -1].mean()
        p_values = {}
        for j, feature in enumerate(features):
            # Fraction of iterations where the feature's impact fails to exceed the
            # random feature's mean impact (continuity-corrected to avoid p == 0)
            failures = np.sum(impacts[:, j] <= random_mean_impact)
            p_values[feature] = (failures + 1) / (self.power_iterations + 1)

        self.p_values_ = pd.Series(p_values)
        self.mean_impacts_ = pd.Series(impacts[:, :-1].mean(axis=0), index=features)
        self.random_mean_impact_ = float(random_mean_impact)

        significant = [f for f in features if self.p_values_[f] < self.alpha]
        if self.n_features_to_select is None:
            self.selected_features_ = significant
        else:
            self._validate_n_features_to_select(features)
            order = sorted(
                features, key=lambda f: (self.p_values_[f], -self.mean_impacts_[f])
            )
            self.selected_features_ = order[: self.n_features_to_select]
            if len(significant) != self.n_features_to_select:
                logging.info(
                    f"[PowerSHAPSelector] {len(significant)} features significant at "
                    f"alpha={self.alpha}, selection cut to "
                    f"n_features_to_select={self.n_features_to_select} via ranking."
                )
        return self


class StabilitySelector(_NamedSelectorMixin):
    """
    Stability selection (Meinshausen & Buehlmann, 2010): a base selector is applied to
    many random subsamples; features are ranked by their selection probability.

    Base selectors:
    - 'lasso' (plain Lasso, no randomized weights): X is standardized and y centered on
      the data passed to ``fit``. A grid of 50 log-spaced penalties runs from lambda_max
      (the smallest penalty with all coefficients zero on the full data) down to
      1e-3 * lambda_max. On each subsample (rows drawn without replacement, re-centered
      so the Lasso has an implicit intercept) the full Lasso path over this grid is
      computed (``lasso_path``); a feature counts as selected at a penalty if its
      coefficient is nonzero. This gives the selection probability Pi[j, lambda]
      (``stability_path_``). The grid is restricted to the region Lambda where the mean
      number of selected features per subsample is <= q = n_features_to_select (the
      error-control setting of M&B, Theorem 1); the largest penalty is always kept.
      The stability score is max over Lambda of Pi[j, lambda].
    - 'rf': Random Forest importance top-k per subsample (k = n_features_to_select);
      the score is the top-k frequency.

    Ranking: by score, then (ties) by the mean of Pi[j, lambda] over Lambda (larger =
    the feature enters the path earlier) for 'lasso' / the mean importance for 'rf',
    then by |corr(x_j, y)|. Ties are never broken by column order.

    Exposed for analysis: ``selection_frequencies_`` (the stability score),
    ``ranking_`` (all features, best first), and for 'lasso' ``stability_path_``
    (n_features x n_lambdas DataFrame), ``lambdas_`` (decreasing) and
    ``lambda_region_`` (boolean mask of Lambda over ``lambdas_``).

    :param n_features_to_select: Number of features to select (also q above).
    :param base_method: 'lasso' or 'rf'.
    :param n_subsamples: Number of random subsamples.
    :param sample_fraction: Fraction of samples drawn (without replacement) per subsample.
    :param random_seed: Random seed.
    :param n_jobs: Parallel jobs for base models ('rf' only).
    """

    N_LAMBDAS = 50
    LAMBDA_MIN_RATIO = 1e-3

    def __init__(
        self,
        n_features_to_select: int,
        base_method: Literal["lasso", "rf"] = "lasso",
        n_subsamples: int = 50,
        sample_fraction: float = 0.5,
        random_seed: Optional[int] = None,
        n_jobs: int = 1,
    ):
        self.n_features_to_select = n_features_to_select
        self.base_method = base_method
        self.n_subsamples = n_subsamples
        self.sample_fraction = sample_fraction
        self.random_seed = random_seed
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y=None):
        X, y = self._validate_X_y(X, y)
        features = X.columns.tolist()
        self._validate_n_features_to_select(features)
        if self.base_method not in ["lasso", "rf"]:
            raise ValueError("base_method must be 'lasso' or 'rf'")

        rng = np.random.default_rng(self.random_seed)
        n_sub = max(2, int(len(X) * self.sample_fraction))
        X_std = StandardScaler().fit_transform(X.values.astype(float))
        y_c = y.astype(float) - y.mean()
        abs_corr = self._abs_corr(X_std, y_c)

        if self.base_method == "lasso":
            score, tie_break = self._fit_lasso(X_std, y_c, rng, n_sub, features)
        else:
            score, tie_break = self._fit_rf(X.values, y, rng, n_sub)

        self.selection_frequencies_ = pd.Series(score, index=features)
        order = np.lexsort((-abs_corr, -tie_break, -score))  # last key is primary
        self.ranking_ = [features[i] for i in order]
        self.selected_features_ = self.ranking_[: self.n_features_to_select]
        return self

    @staticmethod
    def _abs_corr(X_std: np.ndarray, y_c: np.ndarray) -> np.ndarray:
        y_norm = np.linalg.norm(y_c)
        x_norm = np.linalg.norm(X_std, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.abs(X_std.T @ y_c) / (x_norm * y_norm)
        return np.nan_to_num(corr, nan=0.0, posinf=0.0)

    def _fit_lasso(self, X_std, y_c, rng, n_sub, features):
        n = len(X_std)
        # sklearn's Lasso objective: (1 / (2n)) ||y - Xw||^2 + alpha ||w||_1
        lambda_max = np.max(np.abs(X_std.T @ y_c)) / n
        if lambda_max <= 0:
            lambda_max = 1.0  # degenerate (constant y or X): every path is all-zero
        lambdas = np.geomspace(
            lambda_max, lambda_max * self.LAMBDA_MIN_RATIO, self.N_LAMBDAS
        )

        selected = np.zeros((len(features), len(lambdas)))
        for _ in range(self.n_subsamples):
            idx = rng.choice(n, size=n_sub, replace=False)
            X_sub = X_std[idx] - X_std[idx].mean(axis=0)
            y_sub = y_c[idx] - y_c[idx].mean()
            _, coefs, _ = lasso_path(X_sub, y_sub, alphas=lambdas, max_iter=10000)
            selected += np.abs(coefs) > 1e-10
        path = selected / self.n_subsamples

        mean_selected = path.sum(axis=0)
        region = mean_selected <= self.n_features_to_select
        region[0] = True

        self.lambdas_ = lambdas
        self.stability_path_ = pd.DataFrame(path, index=features, columns=lambdas)
        self.lambda_region_ = region
        return path[:, region].max(axis=1), path[:, region].mean(axis=1)

    def _fit_rf(self, X_values, y, rng, n_sub):
        counts = np.zeros(X_values.shape[1])
        importance_sum = np.zeros(X_values.shape[1])
        for _ in range(self.n_subsamples):
            idx = rng.choice(len(X_values), size=n_sub, replace=False)
            model = RandomForestRegressor(
                n_estimators=100,
                n_jobs=self.n_jobs,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            model.fit(X_values[idx], y[idx])
            importance_sum += model.feature_importances_
            top_k = np.argsort(model.feature_importances_)[-self.n_features_to_select :]
            counts[top_k] += 1.0
        return counts / self.n_subsamples, importance_sum / self.n_subsamples


BASELINE_FS_METHODS = ["mrmr", "boruta", "powershap", "stability"]
