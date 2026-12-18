"""
Formal non-inferiority testing for cluster-based sequential feature selection (CSFS).

Setting
-------
During CSFS, a candidate feature set (the current set with one feature cluster removed
in backward mode, or one cluster added in forward mode) is compared against a baseline
feature set (the current set). Both are evaluated with the same model on the same
validation data, yielding *paired* score samples:

    b_1, ..., b_n   (baseline scores)
    t_1, ..., t_n   (candidate scores)

The pairs (b_i, t_i) share the i-th resampling unit — either the i-th bootstrap
replicate of the validation set (drawn with identical indices for both feature sets)
or the i-th cross-validation fold. All scores follow the convention
"higher is better" (e.g., negative RMSE).

Hypotheses
----------
Let d_i = t_i - b_i and let Delta denote the (unknown) true score difference between
candidate and baseline. Given a non-inferiority margin delta >= 0, the one-sided
non-inferiority test is

    H0: Delta <= -delta      (candidate is inferior by at least delta)
    H1: Delta >  -delta      (candidate is non-inferior)

H0 is rejected at significance level alpha; only then may the candidate cluster be
"safely" removed (backward) or preferred (forward).

Available tests
---------------
- "bootstrap_quantile": The empirical alpha-quantile of the paired differences d_i is
  used as a one-sided lower percentile-bootstrap confidence bound for Delta;
  non-inferiority is declared iff this bound is >= -delta. This is the original CSFS
  criterion. It is assumption-free but only approximate for small n.
- "t_test": One-sided paired t-test on the margin-shifted differences d_i + delta
  (H1: mean > 0). Exact under normality of the differences; with bootstrap replicates
  the d_i are not independent, so this test is best suited for cross-validation folds
  or repeated-fit scores.
- "wilcoxon": One-sided Wilcoxon signed-rank test on d_i + delta (H1: location > 0).
  Distribution-free alternative to the t-test; same caveat regarding dependence
  between bootstrap replicates.

Margin specification
--------------------
The margin can be given in absolute score units ("absolute") or relative to the
magnitude of the aggregated baseline score ("relative"): delta = margin * |median(b)|.
Relative margins transfer across datasets and target scales, which matters when the
same configuration is run on multiple benchmark datasets.

Multiple comparisons
--------------------
Within one CSFS iteration, up to m candidate clusters are tested against the same
baseline. To control the family-wise probability of erroneously declaring any inferior
cluster non-inferior, the significance level can be Bonferroni-adjusted to alpha / m.
"""

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from scipy import stats

NonInferiorityMethod = Literal["bootstrap_quantile", "t_test", "wilcoxon"]
MarginMode = Literal["absolute", "relative"]
AlphaAdjustment = Literal["none", "bonferroni"]

NON_INFERIORITY_METHODS = get_args(NonInferiorityMethod)
MARGIN_MODES = get_args(MarginMode)
ALPHA_ADJUSTMENTS = get_args(AlphaAdjustment)
# Reference set the non-inferiority test compares a candidate removal against:
# 'moving'   - the previous iteration's selected set (per-step guarantee only; the
#              moving baseline can drift down across iterations as small per-step
#              losses compound, which is unbounded vs. the original feature set).
# 'original' - the static full-feature set evaluated at iteration 0 (enforces
#              cumulative non-inferiority vs. the original; can be overly strict).
# 'best'     - high-water-mark anchor: max(original, best accepted set so far). Bounds
#              cumulative drift like 'original' but banks genuine improvements from
#              dropping uninformative features. Recommended.
NIAnchor = Literal["moving", "original", "best"]
NI_ANCHORS = get_args(NIAnchor)


@dataclass(frozen=True)
class NonInferiorityResult:
    """
    Outcome of a one-sided non-inferiority test.

    :param non_inferior: True iff H0 (inferiority) was rejected at level alpha.
    :param method: Test method used.
    :param p_value: p-value of the test. For 'bootstrap_quantile' this is the empirical
        fraction of differences <= -margin (descriptive dual of the quantile criterion).
    :param lower_bound: One-sided lower (1 - alpha) confidence bound for the true score
        difference Delta. NaN if not available for the method.
    :param margin: Absolute margin delta actually used (after resolving relative margins).
    :param alpha: Significance level actually used (after multiplicity adjustment).
    :param n_samples: Number of paired score samples.
    """

    non_inferior: bool
    method: str
    p_value: float
    lower_bound: float
    margin: float
    alpha: float
    n_samples: int


def resolve_margin(
    margin: float, margin_mode: MarginMode, baseline_scores: np.ndarray
) -> float:
    """
    Resolves the configured margin to an absolute margin delta >= 0.
    :param margin: Configured margin. Interpreted in score units ('absolute') or as a
        fraction of |median(baseline_scores)| ('relative').
    :param margin_mode: 'absolute' or 'relative'.
    :param baseline_scores: Baseline score samples; only used for 'relative'.
    :return: Absolute non-inferiority margin delta.
    """
    if margin < 0:
        raise ValueError("margin must be >= 0")
    if margin_mode == "absolute":
        return float(margin)
    elif margin_mode == "relative":
        return float(margin * np.abs(np.median(baseline_scores)))
    raise ValueError(f"Unknown margin_mode '{margin_mode}'")


def adjust_alpha(
    alpha: float, n_comparisons: int, alpha_adjustment: AlphaAdjustment
) -> float:
    """
    Adjusts the significance level for multiple comparisons within one CSFS iteration.
    :param alpha: Nominal significance level.
    :param n_comparisons: Number of candidate comparisons in the current family (>= 1).
    :param alpha_adjustment: 'none' or 'bonferroni'.
    :return: Adjusted significance level.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if n_comparisons < 1:
        raise ValueError("n_comparisons must be >= 1")
    if alpha_adjustment == "none":
        return float(alpha)
    elif alpha_adjustment == "bonferroni":
        return float(alpha / n_comparisons)
    raise ValueError(f"Unknown alpha_adjustment '{alpha_adjustment}'")


def _bootstrap_quantile_test(
    differences: np.ndarray, margin: float, alpha: float
) -> tuple[bool, float, float]:
    lower_bound = float(np.quantile(differences, alpha))
    non_inferior = lower_bound >= -margin
    p_value = float(np.mean(differences <= -margin))
    return non_inferior, p_value, lower_bound


def _t_test(
    differences: np.ndarray, margin: float, alpha: float
) -> tuple[bool, float, float]:
    n = differences.size
    if n < 2:
        raise ValueError("t_test requires at least 2 paired score samples.")
    mean = float(np.mean(differences))
    sd = float(np.std(differences, ddof=1))
    se = sd / np.sqrt(n)
    if sd == 0.0:
        # All differences identical; the decision is deterministic.
        p_value = 0.0 if mean > -margin else 1.0
        lower_bound = mean
    else:
        t_stat = (mean + margin) / se
        p_value = float(stats.t.sf(t_stat, df=n - 1))
        lower_bound = mean - float(stats.t.ppf(1 - alpha, df=n - 1)) * se
    return p_value <= alpha, p_value, lower_bound


def _wilcoxon_test(
    differences: np.ndarray, margin: float, alpha: float
) -> tuple[bool, float, float]:
    if differences.size < 2:
        raise ValueError("wilcoxon requires at least 2 paired score samples.")
    shifted = differences + margin
    if np.all(shifted == 0):
        # No evidence for H1 (location > 0): remain conservative.
        return False, 1.0, float(np.quantile(differences, alpha))
    p_value = float(
        stats.wilcoxon(shifted, alternative="greater", zero_method="wilcox").pvalue
    )
    # The signed-rank test has no closed-form bound on Delta; report the empirical
    # alpha-quantile of the differences as a descriptive lower bound.
    lower_bound = float(np.quantile(differences, alpha))
    return p_value <= alpha, p_value, lower_bound


def non_inferiority_test(
    baseline_scores: np.ndarray,
    test_scores: np.ndarray,
    margin: float = 0.0,
    alpha: float = 0.05,
    method: NonInferiorityMethod = "bootstrap_quantile",
    margin_mode: MarginMode = "absolute",
    n_comparisons: int = 1,
    alpha_adjustment: AlphaAdjustment = "none",
) -> NonInferiorityResult:
    """
    Performs a one-sided non-inferiority test of paired candidate scores against
    baseline scores (higher is better). See module docstring for the formal definition.

    :param baseline_scores: Baseline score samples b_i, shape (n,).
    :param test_scores: Candidate score samples t_i, shape (n,), paired with baseline.
    :param margin: Non-inferiority margin (>= 0); interpreted according to margin_mode.
    :param alpha: Nominal significance level in (0, 1).
    :param method: 'bootstrap_quantile', 't_test', or 'wilcoxon'.
    :param margin_mode: 'absolute' or 'relative' (fraction of |median(baseline)|).
    :param n_comparisons: Size of the comparison family for multiplicity adjustment.
    :param alpha_adjustment: 'none' or 'bonferroni'.
    :return: NonInferiorityResult with the decision and test diagnostics.
    """
    baseline_scores = np.asarray(baseline_scores, dtype=float).ravel()
    test_scores = np.asarray(test_scores, dtype=float).ravel()
    if baseline_scores.shape != test_scores.shape:
        raise ValueError(
            f"baseline_scores and test_scores must have the same shape, "
            f"got {baseline_scores.shape} and {test_scores.shape}."
        )
    if baseline_scores.size == 0:
        raise ValueError("Score arrays must not be empty.")
    if not (np.all(np.isfinite(baseline_scores)) and np.all(np.isfinite(test_scores))):
        raise ValueError("Score arrays must not contain NaN or infinite values.")
    if method not in NON_INFERIORITY_METHODS:
        raise ValueError(
            f"Unknown method '{method}'. Must be one of {NON_INFERIORITY_METHODS}."
        )

    abs_margin = resolve_margin(margin, margin_mode, baseline_scores)
    eff_alpha = adjust_alpha(alpha, n_comparisons, alpha_adjustment)

    differences = test_scores - baseline_scores

    if method == "bootstrap_quantile":
        non_inferior, p_value, lower_bound = _bootstrap_quantile_test(
            differences, abs_margin, eff_alpha
        )
    elif method == "t_test":
        non_inferior, p_value, lower_bound = _t_test(
            differences, abs_margin, eff_alpha
        )
    else:  # wilcoxon
        non_inferior, p_value, lower_bound = _wilcoxon_test(
            differences, abs_margin, eff_alpha
        )

    return NonInferiorityResult(
        non_inferior=bool(non_inferior),
        method=method,
        p_value=p_value,
        lower_bound=lower_bound,
        margin=abs_margin,
        alpha=eff_alpha,
        n_samples=int(differences.size),
    )
