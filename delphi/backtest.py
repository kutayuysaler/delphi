"""Walk-forward backtesting and honest forecast-quality metrics.

This is the credibility core of Delphi: before it shows a forecast, it replays
history with an expanding window, scores each origin against what actually
happened, and benchmarks the model against a random walk. The prediction band
is then built from those out-of-sample errors — calibrated by construction,
not assumed.

Interval calibration happens in **log space** (multiplicative bands): on a
growing price series, level-space (USD) errors scale with the price level, so
a band calibrated on earlier, cheaper origins would be systematically too
narrow for later ones. Log errors are scale-free — the band stays the right
width *in percentage terms* as the series grows. (Delphi's own holdout
coverage check is what exposes this if you get it wrong.)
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
    log_errors: np.ndarray      # [n_origins, horizon] of log(actual) - log(forecast)
    actuals: np.ndarray         # [n_origins, horizon] of realized values
    naive_errors: np.ndarray    # [n_origins, horizon] of (actual - naive forecast)
    scale_mae: float            # in-sample one-step naive MAE (the MASE denominator)
    metrics: dict               # aggregate metrics for the model
    naive_metrics: dict         # aggregate metrics for the random-walk baseline


def metrics_on(bt: BacktestResult, origins: slice = slice(None), which: str = "model") -> dict:
    """Aggregate metrics over a subset of backtest origins.

    The subset version powers nested selection: pick the winning model on the
    *earlier* origins, then report its skill on the *later* origins it was not
    selected on — so the reported skill carries no winner's-curse optimism.
    """
    a = bt.actuals[origins].ravel()
    e = (bt.errors if which == "model" else bt.naive_errors)[origins].ravel()
    f = a - e
    n_e = bt.naive_errors[origins].ravel()
    model_mae = mae(a, f)
    naive_mae = float(np.mean(np.abs(n_e)))
    return {
        "rmse": rmse(a, f),
        "mae": model_mae,
        "mape": mape(a, f),
        "mase": float(model_mae / bt.scale_mae) if bt.scale_mae > 0 else float("nan"),
        "skill_vs_naive": ((naive_mae - model_mae) / naive_mae * 100
                           if naive_mae else float("nan")),
    }


def walk_forward(
    series: Series,
    make_forecaster,
    horizon: int = 12,
    min_train: int = 48,
    step: int = 6,
) -> BacktestResult:
    """Expanding-window backtest. ``make_forecaster`` is a zero-arg factory."""
    y = series.values
    if (y.to_numpy(dtype=float) <= 0).any():
        raise ValueError(
            "Delphi models positive-valued series (prices, indices); "
            "got non-positive values"
        )
    scale = y.to_numpy(dtype=float)
    origins = range(min_train, len(y) - horizon + 1, step)

    errs, log_errs, actual_all, naive_all = [], [], [], []
    for o in origins:
        train = y.iloc[:o]
        actual = y.iloc[o:o + horizon].to_numpy(dtype=float)
        pred = make_forecaster().fit(train).predict(horizon)
        naive = np.repeat(float(train.iloc[-1]), horizon)
        errs.append(actual - pred)
        log_errs.append(np.log(actual) - np.log(pred))
        actual_all.append(actual)
        naive_all.append(naive)

    if not errs:
        raise ValueError("not enough history to backtest; lower --n-months or min_train")

    errors = np.asarray(errs)
    log_errors = np.asarray(log_errs)
    actuals = np.asarray(actual_all)
    naive_errors = actuals - np.asarray(naive_all)
    scale_mae = float(np.mean(np.abs(np.diff(scale))))

    bt = BacktestResult(horizon=horizon, n_origins=len(errs),
                        errors=errors, log_errors=log_errors,
                        actuals=actuals, naive_errors=naive_errors,
                        scale_mae=scale_mae, metrics={}, naive_metrics={})
    bt.metrics = metrics_on(bt)
    bt.naive_metrics = metrics_on(bt, which="naive")
    return bt


def intervals_from_backtest(bt: BacktestResult, level: float = 0.80) -> tuple[np.ndarray, np.ndarray]:
    """Per-horizon empirical prediction band from walk-forward *log* errors.

    Distribution-free, calibrated by construction, and scale-invariant (the
    band grows with the level of the series). Returned as multiplicative
    factors: ``lower = point * lo``, ``upper = point * hi``. Asymmetric —
    captures any bias in the signed errors.
    """
    alpha = (1 - level) / 2
    lo = np.exp(np.quantile(bt.log_errors, alpha, axis=0))
    hi = np.exp(np.quantile(bt.log_errors, 1 - alpha, axis=0))
    return lo, hi


def conformal_factors(bt: BacktestResult, level: float = 0.80) -> tuple[np.ndarray, np.ndarray]:
    """Split-conformal band with the finite-sample correction, per horizon.

    Conformity score is the absolute walk-forward *log* error; the half-width
    at each horizon is the ``ceil((n+1)*level)/n`` order statistic of those
    scores (taken with ``method="higher"``), which guarantees >= ``level``
    coverage under exchangeability. Walk-forward errors are temporally
    dependent, so for a time series the guarantee is approximate — but the
    finite-sample correction makes this the more conservative band. Symmetric
    in log space: ``lower = point * lo``, ``upper = point * hi``.
    """
    n = bt.log_errors.shape[0]
    q = min(1.0, np.ceil((n + 1) * level) / n)
    half = np.quantile(np.abs(bt.log_errors), q, axis=0, method="higher")
    return np.exp(-half), np.exp(half)


def holdout_coverage(
    bt: BacktestResult,
    level: float = 0.80,
    calib_frac: float = 0.6,
    method: str = "conformal",
) -> float:
    """Honest coverage estimate: build the band from the *earlier* origins,
    measure how often the *later* origins' errors fall inside it. Computed on
    log errors (matching how the bands are built).

    ``method="conformal"`` (default) checks the finite-sample-corrected band —
    the one that actually makes a falsifiable >= ``level`` coverage claim.
    ``method="empirical"`` checks plain signed-error quantiles, which with few
    calibration origins are expected to undercover somewhat. Returns a
    percentage, or NaN when there are too few origins to split.
    """
    n = bt.log_errors.shape[0]
    k = max(2, int(n * calib_frac))
    if n - k < 1:
        return float("nan")
    calib, test = bt.log_errors[:k], bt.log_errors[k:]
    if method == "conformal":
        q = min(1.0, np.ceil((k + 1) * level) / k)
        half = np.quantile(np.abs(calib), q, axis=0, method="higher")
        lo, hi = -half, half
    else:
        alpha = (1 - level) / 2
        lo = np.quantile(calib, alpha, axis=0)
        hi = np.quantile(calib, 1 - alpha, axis=0)
    return float(((test >= lo) & (test <= hi)).mean() * 100)
