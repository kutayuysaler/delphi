"""Walk-forward backtesting and honest forecast-quality metrics.

This is the credibility core of Delphi: before it shows a forecast, it replays
history with an expanding window, scores each origin against what actually
happened, and benchmarks the model against a random walk. The prediction band
is then built from those out-of-sample errors — calibrated by construction,
not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Series


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs((actual - forecast) / actual)) * 100)


def mase(actual: np.ndarray, forecast: np.ndarray, scale_series: np.ndarray) -> float:
    """Mean Absolute Scaled Error: MAE relative to in-sample one-step naive.

    < 1 means the model beats a random walk; lower is better. This is the
    forecasting-literature standard for "did we actually add value?".
    """
    naive_mae = np.mean(np.abs(np.diff(scale_series)))
    return float(mae(actual, forecast) / naive_mae) if naive_mae > 0 else float("nan")


def pinball_loss(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, level: float) -> float:
    """Average pinball/quantile loss across the two interval quantiles."""
    alpha = (1 - level) / 2

    def q_loss(y: np.ndarray, q: np.ndarray, tau: float) -> float:
        d = y - q
        return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))

    return (q_loss(actual, lower, alpha) + q_loss(actual, upper, 1 - alpha)) / 2


@dataclass
class BacktestResult:
    horizon: int
    n_origins: int
    errors: np.ndarray          # [n_origins, horizon] of (actual - forecast) at the level
    metrics: dict               # aggregate metrics for the model
    naive_metrics: dict         # aggregate metrics for the random-walk baseline


def walk_forward(
    series: Series,
    make_forecaster,
    horizon: int = 12,
    min_train: int = 48,
    step: int = 6,
) -> BacktestResult:
    """Expanding-window backtest. ``make_forecaster`` is a zero-arg factory."""
    y = series.values
    scale = y.to_numpy(dtype=float)
    origins = range(min_train, len(y) - horizon + 1, step)

    errs, actual_all, model_all, naive_all = [], [], [], []
    for o in origins:
        train = y.iloc[:o]
        actual = y.iloc[o:o + horizon].to_numpy(dtype=float)
        pred = make_forecaster().fit(train).predict(horizon)
        naive = np.repeat(float(train.iloc[-1]), horizon)
        errs.append(actual - pred)
        actual_all.append(actual)
        model_all.append(pred)
        naive_all.append(naive)

    if not errs:
        raise ValueError("not enough history to backtest; lower --n-months or min_train")

    errors = np.asarray(errs)
    a = np.concatenate(actual_all)
    m = np.concatenate(model_all)
    n = np.concatenate(naive_all)

    model_mae, naive_mae = mae(a, m), mae(a, n)
    metrics = {
        "rmse": rmse(a, m), "mae": model_mae, "mape": mape(a, m),
        "mase": mase(a, m, scale),
        "skill_vs_naive": (naive_mae - model_mae) / naive_mae * 100 if naive_mae else float("nan"),
    }
    naive_metrics = {
        "rmse": rmse(a, n), "mae": naive_mae, "mape": mape(a, n),
        "mase": mase(a, n, scale),
    }
    return BacktestResult(horizon=horizon, n_origins=len(errs),
                          errors=errors, metrics=metrics, naive_metrics=naive_metrics)


def intervals_from_backtest(bt: BacktestResult, level: float = 0.80) -> tuple[np.ndarray, np.ndarray]:
    """Per-horizon empirical (conformal-style) prediction band from walk-forward
    errors. Distribution-free and calibrated by construction. Returned as
    *offsets* to add to a point forecast: ``lower = point + lo``, ``upper = point + hi``.
    """
    alpha = (1 - level) / 2
    lo = np.quantile(bt.errors, alpha, axis=0)
    hi = np.quantile(bt.errors, 1 - alpha, axis=0)
    return lo, hi
