"""Small recurrent network (GRU) for the optional neural extension (Step 5).

The network follows the same protocol as every other method: at each Monday origin it is
retrained from scratch on the history before the origin (expanding window) and forecasts the
next seven days at once (direct multi-output), without updates during the week.

Preprocessing uses the past only, as for the classical models: burst cap (Q5 rule), causal
fill, log transform, then each input window and its targets are expressed relative to the
window's last-week mean (a level normalisation playing the role of the differencing of Q11),
and scaled with a ``StandardScaler`` fitted on the training windows of that origin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .cleaning import BurstRule
from .config import SEED
from .experiment import Forecaster
from .models import prepare_log_input

HORIZON = 7


@dataclass(frozen=True)
class RNNSpec:
    """Settings of the GRU forecaster.

    Attributes:
        name: Label used in tables.
        lookback: Days in each input window.
        hidden: Size of the GRU hidden state.
        epochs: Full-batch training epochs.
        learning_rate: Adam learning rate.
        weight_decay: L2 penalty (Adam ``weight_decay``).
        seed: Random seed reset before every fit.
    """

    name: str
    lookback: int = 28
    hidden: int = 16
    epochs: int = 200
    learning_rate: float = 0.01
    weight_decay: float = 1e-4
    seed: int = SEED


class GRUNet(nn.Module):
    """One-layer GRU whose last hidden state is mapped to the seven forecasts."""

    def __init__(self, hidden: int, horizon: int = HORIZON) -> None:
        """Build the network.

        Args:
            hidden: Size of the hidden state.
            horizon: Number of outputs (forecast days).
        """
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of windows ``(batch, lookback, 1)`` to ``(batch, horizon)``."""
        _, last = self.gru(x)
        return self.head(last[-1])


def count_parameters(spec: RNNSpec) -> int:
    """Number of trainable parameters of the network defined by ``spec``."""
    return sum(p.numel() for p in GRUNet(spec.hidden).parameters() if p.requires_grad)


def make_windows(z: np.ndarray, lookback: int, horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut a log series into level-normalised input windows and seven-day targets.

    Args:
        z: Complete log series (history only).
        lookback: Window length.
        horizon: Target length.

    Returns:
        ``(inputs, targets, references)``: inputs ``(n, lookback)`` and targets
        ``(n, horizon)`` minus each window's reference level (mean of its last 7 days).
    """
    n = len(z) - lookback - horizon + 1
    inputs = np.stack([z[i:i + lookback] for i in range(n)])
    targets = np.stack([z[i + lookback:i + lookback + horizon] for i in range(n)])
    references = inputs[:, -7:].mean(axis=1, keepdims=True)
    return inputs - references, targets - references, references


def make_rnn_forecaster(spec: RNNSpec, rule: BurstRule) -> Forecaster:
    """Turn an :class:`RNNSpec` into a forecaster for ``experiment.run_backtest``.

    Args:
        spec: Network and training settings.
        rule: Burst rule fitted on training.

    Returns:
        A function ``(history, horizon) -> seven forecasts in requests per day``.
    """

    def forecaster(history: pd.Series, horizon: int) -> np.ndarray:
        z = prepare_log_input(history, rule).to_numpy(dtype=float)
        inputs, targets, _ = make_windows(z, spec.lookback, horizon)
        scaler = StandardScaler().fit(inputs.reshape(-1, 1))  # fitted on past windows only
        scale = lambda a: scaler.transform(a.reshape(-1, 1)).reshape(a.shape)
        x = torch.tensor(scale(inputs)[..., None], dtype=torch.float32)
        y = torch.tensor(scale(targets), dtype=torch.float32)
        torch.manual_seed(spec.seed)
        net = GRUNet(spec.hidden, horizon)
        optimiser = torch.optim.Adam(net.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
        loss_fn = nn.L1Loss()  # absolute error on the log scale, consistent with MAE scoring
        net.train()
        for _ in range(spec.epochs):
            optimiser.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            optimiser.step()
        last = z[-spec.lookback:]
        reference = last[-7:].mean()
        net.eval()
        with torch.no_grad():
            scaled = net(torch.tensor(scale(last - reference)[None, :, None], dtype=torch.float32)).numpy()[0]
        log_forecast = scaler.inverse_transform(scaled.reshape(-1, 1)).ravel() + reference
        return np.exp(log_forecast)

    return forecaster
