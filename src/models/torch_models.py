"""
PyTorch tabular models with a scikit-learn-compatible interface.

Provides two architectures behind a common regressor wrapper:

- "mlp": Multi-layer perceptron with optional residual blocks (ResNet-style, following
  Gorishniy et al., 2021, "Revisiting Deep Learning Models for Tabular Data").
- "ft_transformer": FT-Transformer (Gorishniy et al., 2021): each numerical feature is
  embedded into a d_token-dimensional token via a per-feature affine map, a [CLS] token
  is prepended, the token sequence is processed by a Transformer encoder, and the
  prediction head acts on the final [CLS] representation.

The wrappers standardize X and y internally, train with AdamW and early stopping on a
temporal validation split (last fraction of the training data, consistent with the
time-series setting of this project), and implement fit/predict/get_params/set_params
so they can be used directly by sklearn utilities, the CSFS machinery, and FLAML
(via the custom estimators registered in models.models).
"""

import copy
from typing import Literal, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn


def resolve_device(device: str = "auto") -> torch.device:
    """
    Resolve the compute device.
    :param device: 'auto', 'cpu', 'cuda', or 'mps'. 'auto' prefers cuda > mps > cpu.
    :return: torch.device
    """
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _ResidualBlock(nn.Module):
    def __init__(self, d_hidden: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _TabularMLP(nn.Module):
    """MLP with optional residual blocks for tabular regression."""

    def __init__(
        self,
        n_features: int,
        d_hidden: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.1,
        residual: bool = True,
    ):
        super().__init__()
        self.input = nn.Linear(n_features, d_hidden)
        if residual:
            blocks = [_ResidualBlock(d_hidden, dropout) for _ in range(n_blocks)]
        else:
            blocks = []
            for _ in range(n_blocks):
                blocks.extend(
                    [nn.Linear(d_hidden, d_hidden), nn.ReLU(), nn.Dropout(dropout)]
                )
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(d_hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.input(x))).squeeze(-1)


class _FeatureTokenizer(nn.Module):
    """Per-feature affine embedding of numerical features into d_token dimensions."""

    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.empty(n_features, d_token))
        nn.init.normal_(self.weight, std=1 / d_token**0.5)
        nn.init.normal_(self.bias, std=1 / d_token**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features) -> tokens: (batch, n_features, d_token)
        return x.unsqueeze(-1) * self.weight + self.bias


class _FTTransformer(nn.Module):
    """FT-Transformer for numerical tabular regression."""

    def __init__(
        self,
        n_features: int,
        d_token: int = 64,
        n_blocks: int = 3,
        n_heads: int = 8,
        ffn_factor: float = 4 / 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_token % n_heads != 0:
            raise ValueError(
                f"d_token ({d_token}) must be divisible by n_heads ({n_heads})."
            )
        self.tokenizer = _FeatureTokenizer(n_features, d_token)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=1 / d_token**0.5)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=int(d_token * ffn_factor),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_blocks, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)  # (batch, n_features, d_token)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        encoded = self.encoder(tokens)
        return self.head(encoded[:, 0]).squeeze(-1)


class TorchTabularRegressor(BaseEstimator, RegressorMixin):
    """
    Scikit-learn-compatible PyTorch regressor for tabular data.

    X and y are standardized internally. Training uses AdamW with MSE loss and early
    stopping on a temporal validation split (the last val_fraction of the training
    samples, preserving order, consistent with time-series usage in this project).

    :param arch: 'mlp' or 'ft_transformer'.
    :param d_hidden: Hidden width (mlp only).
    :param residual: Use residual blocks (mlp only).
    :param d_token: Token dimension (ft_transformer only).
    :param n_heads: Attention heads (ft_transformer only).
    :param ffn_factor: Feed-forward width factor (ft_transformer only).
    :param n_blocks: Number of blocks / encoder layers.
    :param dropout: Dropout probability.
    :param lr: Learning rate (AdamW).
    :param weight_decay: Weight decay (AdamW).
    :param batch_size: Mini-batch size.
    :param max_epochs: Maximum number of training epochs.
    :param patience: Early stopping patience (epochs without validation improvement).
    :param val_fraction: Fraction of training samples used for early stopping.
    :param device: 'auto', 'cpu', 'cuda', or 'mps'.
    :param random_state: Seed for weight init and batch shuffling.
    :param n_jobs: Ignored; accepted for FLAML compatibility.
    """

    def __init__(
        self,
        arch: Literal["mlp", "ft_transformer"] = "mlp",
        d_hidden: int = 128,
        residual: bool = True,
        d_token: int = 64,
        n_heads: int = 8,
        ffn_factor: float = 4 / 3,
        n_blocks: int = 2,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int = 16,
        val_fraction: float = 0.15,
        device: str = "auto",
        random_state: Optional[int] = None,
        n_jobs: Optional[int] = None,
    ):
        self.arch = arch
        self.d_hidden = d_hidden
        self.residual = residual
        self.d_token = d_token
        self.n_heads = n_heads
        self.ffn_factor = ffn_factor
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.device = device
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _build_net(self, n_features: int) -> nn.Module:
        if self.arch == "mlp":
            return _TabularMLP(
                n_features=n_features,
                d_hidden=int(self.d_hidden),
                n_blocks=int(self.n_blocks),
                dropout=float(self.dropout),
                residual=bool(self.residual),
            )
        elif self.arch == "ft_transformer":
            return _FTTransformer(
                n_features=n_features,
                d_token=int(self.d_token),
                n_blocks=int(self.n_blocks),
                n_heads=int(self.n_heads),
                ffn_factor=float(self.ffn_factor),
                dropout=float(self.dropout),
            )
        raise ValueError(f"Unknown arch '{self.arch}'")

    @staticmethod
    def _to_array(X) -> np.ndarray:
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.values
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def fit(self, X, y, **fit_params):
        X = self._to_array(X)
        y = np.asarray(y, dtype=np.float32).ravel()
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        if self.random_state is not None:
            torch.manual_seed(self.random_state)
        device = resolve_device(self.device)

        # Standardization (fit on the training part only; avoid leaking val statistics
        # is not critical here since val is only used for early stopping, but cheap)
        n_val = (
            int(len(X) * self.val_fraction) if 0 < self.val_fraction < 1 else 0
        )
        n_train = len(X) - n_val
        if n_train < 2:
            raise ValueError("Not enough samples to train.")
        self.x_mean_ = X[:n_train].mean(axis=0)
        self.x_std_ = X[:n_train].std(axis=0) + 1e-8
        self.y_mean_ = float(y[:n_train].mean())
        self.y_std_ = float(y[:n_train].std() + 1e-8)

        X_norm = (X - self.x_mean_) / self.x_std_
        y_norm = (y - self.y_mean_) / self.y_std_

        X_train = torch.from_numpy(X_norm[:n_train]).to(device)
        y_train = torch.from_numpy(y_norm[:n_train]).to(device)
        if n_val > 0:
            X_val = torch.from_numpy(X_norm[n_train:]).to(device)
            y_val = torch.from_numpy(y_norm[n_train:]).to(device)

        self.n_features_in_ = X.shape[1]
        net = self._build_net(self.n_features_in_).to(device)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay)
        )
        loss_fn = nn.MSELoss()
        generator = torch.Generator()
        if self.random_state is not None:
            generator.manual_seed(self.random_state)

        best_val_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0
        batch_size = int(self.batch_size)

        for epoch in range(int(self.max_epochs)):
            net.train()
            permutation = torch.randperm(n_train, generator=generator)
            for start in range(0, n_train, batch_size):
                idx = permutation[start : start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(net(X_train[idx]), y_train[idx])
                loss.backward()
                optimizer.step()

            if n_val > 0:
                net.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(net(X_val), y_val))
                if val_loss < best_val_loss - 1e-7:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(net.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= int(self.patience):
                        break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        self.device_ = device
        return self

    def predict(self, X) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("Estimator has not been fitted yet.")
        X = self._to_array(X)
        X_norm = (X - self.x_mean_) / self.x_std_
        preds = []
        # Chunked inference to bound memory (bootstrap evaluation creates large inputs)
        chunk = max(int(self.batch_size) * 16, 4096)
        with torch.no_grad():
            for start in range(0, len(X_norm), chunk):
                batch = torch.from_numpy(X_norm[start : start + chunk]).to(self.device_)
                preds.append(self.net_(batch).cpu().numpy())
        y_norm = np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)
        return y_norm * self.y_std_ + self.y_mean_


class FTTransformerRegressor(TorchTabularRegressor):
    """FT-Transformer regressor (TorchTabularRegressor with arch fixed)."""

    def __init__(
        self,
        d_token: int = 64,
        n_heads: int = 8,
        ffn_factor: float = 4 / 3,
        n_blocks: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int = 16,
        val_fraction: float = 0.15,
        device: str = "auto",
        random_state: Optional[int] = None,
        n_jobs: Optional[int] = None,
    ):
        super().__init__(
            arch="ft_transformer",
            d_token=d_token,
            n_heads=n_heads,
            ffn_factor=ffn_factor,
            n_blocks=n_blocks,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            val_fraction=val_fraction,
            device=device,
            random_state=random_state,
            n_jobs=n_jobs,
        )


class TorchMLPRegressor(TorchTabularRegressor):
    """Torch MLP/ResNet regressor (TorchTabularRegressor with arch fixed)."""

    def __init__(
        self,
        d_hidden: int = 128,
        residual: bool = True,
        n_blocks: int = 2,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int = 16,
        val_fraction: float = 0.15,
        device: str = "auto",
        random_state: Optional[int] = None,
        n_jobs: Optional[int] = None,
    ):
        super().__init__(
            arch="mlp",
            d_hidden=d_hidden,
            residual=residual,
            n_blocks=n_blocks,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            val_fraction=val_fraction,
            device=device,
            random_state=random_state,
            n_jobs=n_jobs,
        )
