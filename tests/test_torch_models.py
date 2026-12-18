import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from models.torch_models import (
    FTTransformerRegressor,
    TorchMLPRegressor,
    TorchTabularRegressor,
)


@pytest.fixture
def linear_data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 5)).astype(np.float32)
    w = np.array([2.0, -1.0, 0.5, 0.0, 3.0])
    y = X @ w + 0.05 * rng.standard_normal(400)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(5)]), y


def _fast_kwargs():
    return dict(
        n_blocks=1,
        max_epochs=40,
        patience=10,
        batch_size=64,
        lr=5e-3,
        device="cpu",
        random_state=0,
    )


def test_torch_mlp_learns_linear_function(linear_data):
    X, y = linear_data
    model = TorchMLPRegressor(d_hidden=32, **_fast_kwargs())
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (len(X),)
    rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
    assert rmse < 0.5 * float(np.std(y))  # clearly better than predicting the mean


def test_ft_transformer_fits_and_predicts(linear_data):
    X, y = linear_data
    model = FTTransformerRegressor(d_token=16, n_heads=4, **_fast_kwargs())
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (len(X),)
    assert np.all(np.isfinite(preds))
    rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
    assert rmse < float(np.std(y))  # better than predicting the mean


def test_predict_accepts_numpy_and_chunks(linear_data):
    X, y = linear_data
    model = TorchMLPRegressor(d_hidden=16, **_fast_kwargs())
    model.fit(X.values, y)
    preds = model.predict(X.values)
    assert preds.shape == (len(X),)


def test_sklearn_clone_compatible():
    model = FTTransformerRegressor(d_token=32, n_heads=4, lr=2e-3)
    cloned = clone(model)
    assert cloned.get_params() == model.get_params()
    assert cloned.d_token == 32
    assert cloned.n_heads == 4
    assert cloned.lr == 2e-3

    model = TorchMLPRegressor(d_hidden=64, residual=False)
    cloned = clone(model)
    assert cloned.d_hidden == 64
    assert cloned.residual is False


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        TorchMLPRegressor().predict(np.zeros((3, 2)))


def test_invalid_token_head_combination():
    model = TorchTabularRegressor(arch="ft_transformer", d_token=30, n_heads=8)
    with pytest.raises(ValueError):
        model.fit(np.random.rand(50, 3), np.random.rand(50))


def test_reproducibility_with_random_state(linear_data):
    X, y = linear_data
    preds = []
    for _ in range(2):
        model = TorchMLPRegressor(d_hidden=16, **_fast_kwargs())
        model.fit(X, y)
        preds.append(model.predict(X))
    np.testing.assert_allclose(preds[0], preds[1], rtol=1e-5)


def test_flaml_integration_smoke(linear_data):
    """The torch models must be tunable through the existing FLAML machinery."""
    from models.models import get_automl_with_registered_models

    X, y = linear_data
    automl = get_automl_with_registered_models(["torch_mlp"])
    automl.fit(
        X,
        y,
        estimator_list=["torch_mlp"],
        task="regression",
        metric="mse",
        max_iter=2,
        time_budget=None,
        eval_method="holdout",
        split_ratio=0.2,
        split_type="time",
        n_jobs=1,
        verbose=0,
        custom_hp={
            "torch_mlp": {
                "max_epochs": {"domain": 8},
                "device": {"domain": "cpu"},
            }
        },
    )
    assert automl.model is not None
    preds = automl.predict(X)
    assert preds.shape == (len(X),)
