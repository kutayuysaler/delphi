"""End-to-end pipeline: data -> backtest -> fit -> forecast with calibrated band."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import math

from .backtest import (
    BacktestResult,
    conformal_factors,
    intervals_from_backtest,
    metrics_on,
    walk_forward,
)
from .data import Series, load_series
from .leaderboard import evaluate_models
from .models import MODEL_REGISTRY, NaiveForecaster

# Nested selection: the winner is chosen on the first SELECTION_FRAC of
# backtest origins; its reported skill comes from the remaining ones.
SELECTION_FRAC = 0.6
MIN_VALIDATION_ORIGINS = 2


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
    selected_from: int | None = None              # set when the model won an auto bake-off
    selection_split: tuple[int, int] | None = None  # (selection, validation) origin counts
    validation_metrics: dict | None = None          # winner's metrics on validation origins
    validation_naive_metrics: dict | None = None
    fallback_to_naive: bool = False  # no candidate beat the random walk out-of-sample


def _auto_select(results: list, k: int) -> tuple:
    """Nested selection with a no-skill fallback.

    Pick the walk-forward MAE winner on the first ``k`` (selection) origins.
    If that winner shows *negative* skill on the validation origins — i.e. it
    failed to beat 'assume nothing changes' on data it wasn't selected on —
    fall back to the naive baseline itself rather than ship a model that
    demonstrated no edge. Falling back to the null model is not re-selection:
    it's declining to be clever without proof.
    """
    def _mae(bt_: BacktestResult, sl: slice) -> float:
        v = metrics_on(bt_, sl)["mae"]
        return v if math.isfinite(v) else float("inf")  # diverged models never win

    factory, bt = min(results, key=lambda fb: _mae(fb[1], slice(0, k)))
    vm = metrics_on(bt, slice(k, None))
    vn = metrics_on(bt, slice(k, None), which="naive")

    fallback = vm["skill_vs_naive"] < 0
    if fallback:
        naive = next(((f_, b_) for f_, b_ in results if f_ is NaiveForecaster), None)
        if naive is None:  # null model not in the roster — keep the winner, flagged off
            fallback = False
        else:
            factory, bt = naive
            vm = metrics_on(bt, slice(k, None))
            vn = metrics_on(bt, slice(k, None), which="naive")
    return factory, bt, vm, vn, fallback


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
    isn't just a report, it picks the forecaster. Selection is **nested**
    whenever there are enough origins: the winner is chosen on the earlier
    origins only, and the metrics surfaced in the report come from the later
    validation origins it was not selected on, so the reported skill carries
    no winner's-curse optimism. Pass a registry key (``"gbm"``, ``"sarimax"``,
    ...) to pin one. Intervals always come from the chosen model's *own*
    walk-forward errors (all origins — calibration needs the sample size, and
    interval width is not what selection optimized).

    ``intervals`` selects the band construction, both derived from the same
    walk-forward log errors: ``"conformal"`` (default — split-conformal with
    the finite-sample correction; holds its promised coverage out of sample)
    or ``"empirical"`` (signed-error quantiles — asymmetric, captures bias,
    but can undercover when calibration origins are few).
    """
    series = load_series(source, region, n_months, csv_path, series_id)
    y = series.values

    selected_from = None
    selection_split = None
    validation_metrics = None
    validation_naive_metrics = None
    fallback_to_naive = False
    if model == "auto":
        results = evaluate_models(series, horizon=horizon, min_train=min_train, step=step)
        selected_from = len(results)
        n = results[0][1].n_origins
        k = max(2, int(n * SELECTION_FRAC))

        if n - k >= MIN_VALIDATION_ORIGINS:
            (factory, bt, validation_metrics,
             validation_naive_metrics, fallback_to_naive) = _auto_select(results, k)
            selection_split = (k, n - k)
        else:  # too few origins to split — select on everything, flag the optimism
            def _mae(bt_: BacktestResult, sl: slice) -> float:
                v = metrics_on(bt_, sl)["mae"]
                return v if math.isfinite(v) else float("inf")

            factory, bt = min(results, key=lambda fb: _mae(fb[1], slice(None)))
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
        selection_split=selection_split,
        validation_metrics=validation_metrics,
        validation_naive_metrics=validation_naive_metrics,
        fallback_to_naive=fallback_to_naive,
    )
