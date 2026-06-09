"""End-to-end pipeline: data -> backtest -> fit -> forecast with calibrated band."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import BacktestResult, intervals_from_backtest, walk_forward
from .data import Series, load_series
from .models import GBMForecaster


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


def run_forecast(
    source: str = "synthetic",
    region: str = "Sample City",
    horizon: int = 12,
    level: float = 0.80,
    n_months: int = 180,
    csv_path: str | None = None,
    min_train: int = 48,
    step: int = 6,
) -> Forecast:
    """Load a series, backtest the model, then forecast ``horizon`` months ahead
    with a prediction band derived from the walk-forward errors."""
    series = load_series(source, region, n_months, csv_path)
    y = series.values

    bt = walk_forward(series, GBMForecaster, horizon=horizon, min_train=min_train, step=step)
    lo, hi = intervals_from_backtest(bt, level=level)

    point = GBMForecaster().fit(y).predict(horizon)
    future = pd.date_range(start=y.index[-1] + pd.offsets.MonthBegin(1),
                           periods=horizon, freq="MS")

    return Forecast(
        series=series, horizon=horizon,
        point=point, lower=point + lo, upper=point + hi,
        index=future, level=level, backtest=bt, model_name=GBMForecaster.name,
    )
