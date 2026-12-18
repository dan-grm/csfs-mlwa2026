import numpy as np
import pytest

from config.constants import Constants
from utils.eval import CustomScorers


def test_accuracy_1d():
    y_true = np.array([0, 1, 1, 2])
    y_pred = np.array([0, 1, 0, 2])
    assert CustomScorers.accuracy(y_true, y_pred) == pytest.approx(0.75)


def test_accuracy_2d_bootstrap_axis():
    y_true = np.array([[0, 1, 1, 0], [1, 1, 0, 0]])
    y_pred = np.array([[0, 1, 0, 0], [1, 1, 0, 0]])
    result = CustomScorers.accuracy(y_true, y_pred, axis=1)
    assert np.allclose(result, [0.75, 1.0])


def test_macro_f1_1d():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    assert CustomScorers.macro_f1(y_true, y_pred) == pytest.approx(1.0)
    y_pred_bad = np.array([1, 1, 0, 0])
    assert CustomScorers.macro_f1(y_true, y_pred_bad) == pytest.approx(0.0)


def test_macro_f1_2d_bootstrap():
    y_true = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
    y_pred = np.array([[0, 0, 1, 1], [1, 1, 0, 0]])
    result = CustomScorers.macro_f1(y_true, y_pred, axis=1)
    assert np.allclose(result, [1.0, 0.0])


def test_clf_metrics_resolvable_via_get_scorer():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    for key, (func_name, sign) in Constants.CLF_METRICS.items():
        scorer = CustomScorers.get_scorer(func_name, sign)
        value = scorer(y_true, y_pred, None)
        assert 0.0 <= float(value) <= 1.0
