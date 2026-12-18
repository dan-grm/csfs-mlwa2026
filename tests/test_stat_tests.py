import numpy as np
import pytest

from feature_selection.stat_tests import (
    adjust_alpha,
    non_inferiority_test,
    resolve_margin,
)

METHODS = ["bootstrap_quantile", "t_test", "wilcoxon"]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("method", METHODS)
def test_clearly_non_inferior(method, rng):
    baseline = rng.normal(0.0, 0.1, size=200)
    test = baseline + 0.5
    result = non_inferiority_test(baseline, test, margin=0.0, alpha=0.05, method=method)
    assert result.non_inferior
    assert result.n_samples == 200
    assert result.method == method


@pytest.mark.parametrize("method", METHODS)
def test_clearly_inferior(method, rng):
    baseline = rng.normal(0.0, 0.1, size=200)
    test = baseline - 1.0
    result = non_inferiority_test(baseline, test, margin=0.0, alpha=0.05, method=method)
    assert not result.non_inferior


@pytest.mark.parametrize("method", METHODS)
def test_margin_rescues_decision(method, rng):
    baseline = rng.normal(0.0, 0.1, size=200)
    test = baseline - 0.5
    inferior = non_inferiority_test(baseline, test, margin=0.0, method=method)
    rescued = non_inferiority_test(baseline, test, margin=1.0, method=method)
    assert not inferior.non_inferior
    assert rescued.non_inferior
    assert rescued.margin == 1.0


def test_relative_margin_resolution():
    baseline = np.full(100, -100.0)  # e.g. neg_rmse scores
    assert resolve_margin(0.05, "relative", baseline) == pytest.approx(5.0)
    assert resolve_margin(0.05, "absolute", baseline) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        resolve_margin(-0.1, "absolute", baseline)
    with pytest.raises(ValueError):
        resolve_margin(0.1, "unknown", baseline)


@pytest.mark.parametrize("method", METHODS)
def test_relative_margin_changes_decision(method, rng):
    baseline = rng.normal(-100.0, 0.5, size=200)
    test = baseline - 3.0  # worse by 3 score units
    absolute = non_inferiority_test(
        baseline, test, margin=0.05, margin_mode="absolute", method=method
    )
    relative = non_inferiority_test(
        baseline, test, margin=0.05, margin_mode="relative", method=method
    )
    assert not absolute.non_inferior  # margin 0.05 << 3
    assert relative.non_inferior  # margin = 0.05 * 100 = 5 > 3
    assert relative.margin == pytest.approx(0.05 * np.abs(np.median(baseline)), rel=1e-6)


def test_alpha_adjustment():
    assert adjust_alpha(0.05, 10, "bonferroni") == pytest.approx(0.005)
    assert adjust_alpha(0.05, 10, "none") == pytest.approx(0.05)
    with pytest.raises(ValueError):
        adjust_alpha(0.05, 0, "bonferroni")
    with pytest.raises(ValueError):
        adjust_alpha(1.5, 1, "none")
    with pytest.raises(ValueError):
        adjust_alpha(0.05, 1, "unknown")

    result = non_inferiority_test(
        np.zeros(50),
        np.ones(50),
        alpha=0.05,
        n_comparisons=5,
        alpha_adjustment="bonferroni",
    )
    assert result.alpha == pytest.approx(0.01)


def test_bootstrap_quantile_matches_original_criterion(rng):
    """The default method must reproduce the original CSFS decision rule exactly."""
    for _ in range(20):
        baseline = rng.normal(0.0, 1.0, size=100)
        test = baseline + rng.normal(0.0, 0.5, size=100)
        margin = float(rng.uniform(0.0, 0.5))
        beta = float(rng.uniform(0.01, 0.2))
        differences = test - baseline
        original = np.quantile(differences, beta) >= -margin
        result = non_inferiority_test(
            baseline, test, margin=margin, alpha=beta, method="bootstrap_quantile"
        )
        assert result.non_inferior == original


def test_t_test_zero_variance():
    baseline = np.zeros(20)
    better = non_inferiority_test(baseline, baseline + 0.1, method="t_test")
    assert better.non_inferior and better.p_value < 1e-10
    worse = non_inferiority_test(baseline, baseline - 0.1, method="t_test")
    assert not worse.non_inferior and worse.p_value > 1 - 1e-10


def test_wilcoxon_all_zero_differences_is_conservative():
    baseline = np.linspace(0, 1, 30)
    result = non_inferiority_test(baseline, baseline.copy(), margin=0.0, method="wilcoxon")
    assert not result.non_inferior
    assert result.p_value == 1.0


def test_input_validation():
    with pytest.raises(ValueError):
        non_inferiority_test(np.zeros(10), np.zeros(11))
    with pytest.raises(ValueError):
        non_inferiority_test(np.array([np.nan, 1.0]), np.zeros(2))
    with pytest.raises(ValueError):
        non_inferiority_test(np.zeros(0), np.zeros(0))
    with pytest.raises(ValueError):
        non_inferiority_test(np.zeros(10), np.zeros(10), method="unknown")
    with pytest.raises(ValueError):
        non_inferiority_test(np.zeros(10), np.zeros(10), alpha=0.0)
    with pytest.raises(ValueError):
        non_inferiority_test(np.zeros(1), np.zeros(1), method="t_test")
