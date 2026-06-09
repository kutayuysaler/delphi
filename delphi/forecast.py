"""End-to-end pipeline: data -> backtest -> fit -> forecast with calibrated band."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import (
    BacktestResult,
    conformal_factors,
    intervals_from_backtest,
    walk_forward,
)
from .data import Series, load_series
from .leaderboard import evaluate_models
from .models import MODEL_REGISTRY


@dataclass
class Forecast:
    series: Series
    horizon: int
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    index: pd.DatetimeIndex
    level: float
    backtest: BacktestResult
    model_name: str
    interval_method: str = "conformal"
    selected_from: int | None = None  # set when the model won an auto bake-off


def run_forecast(
    source: str = "synthetic",
    region: str = "Sample City",
    horizon: int = 12,
    level: float = 0.80,
    n_months: int = 180,
    csv_path: str | None = None,
    min_train: int = 48,
    step: int = 6,
    intervals: str = "conformal",
    model: str = "auto",
    series_id: str | None = None,
) -> Forecast:
    """Load a series, backtest, then forecast ``horizon`` months ahead.

    ``model="auto"`` (default) backtests every registered model and lets the
    walk-forward MAE winner produce the headline forecast — the leaderboard
    isn't just a report, it picks the forecaster. Pass a registry key
    (``"gbm"``, ``"sarimax"``, ...) to pin one. Intervals always come from the
    chosen model's *own* walk-forward errors.

    ``intervals`` selects the band construction, both derived from the same
    walk-forward log errors: ``"conformal"`` (default — split-conformal with
    the finite-sample correction; holds its promised coverage out of sample)
    or ``"empirical"`` (signed-error quantiles — asymmetric, captures bias,
    but can undercover when calibration origins are few).
    """
    series = load_series(source, region, n_months, csv_path, series_id)
    y = series.values

    selected_from = None
    if model == "auto":
        results = evaluate_models(series, horizon=horizon, min_train=min_train, step=step)
        factory, bt = min(results, key=lambda fb: fb[1].metrics["mae"])
        selected_from = len(results)
    else:
        try:
            factory = MODEL_REGISTRY[model]
        except KeyError:
            raise ValueError(
                f"unknown model {model!r}; choose auto or one of: "
                + ", ".join(MODEL_REGISTRY)
            ) from None
        bt = walk_forward(series, factory, horizon=horizon, min_train=min_train, step=step)

    if intervals == "conformal":
        lo, hi = conformal_factors(bt, level=level)
    elif intervals == "empirical":
        lo, hi = intervals_from_backtest(bt, level=level)
    else:
        raise ValueError(f"unknown interval method: {intervals!r}")

    point = factory().fit(y).predict(horizon)
    future = pd.date_range(start=y.index[-1] + pd.offsets.MonthBegin(1),
                           periods=horizon, freq="MS")

    # bands are multiplicative (calibrated in log space) so they scale with the level
    return Forecast(
        series=series, horizon=horizon,
        point=point, lower=point * lo, upper=point * hi,
        index=future, level=level, backtest=bt, model_name=factory.name,
        interval_method=intervals, selected_from=selected_from,
    )
