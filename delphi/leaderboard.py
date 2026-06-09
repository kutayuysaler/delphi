"""Model leaderboard: every forecaster through the same walk-forward gauntlet.

This is the eval harness behind ``delphi backtest`` — it runs each candidate
model through an identical expanding-window backtest and ranks them, so the
choice of headline model is itself a measured, reproducible claim.
"""
from __future__ import annotations

import math

from .backtest import holdout_coverage, walk_forward
from .data import Series
from .models import (
    DriftForecaster,
    GBMForecaster,
    NaiveForecaster,
    SARIMAXForecaster,
    SeasonalNaiveForecaster,
)


def default_models() -> list:
    """Candidate forecasters; SARIMAX joins only if statsmodels is installed."""
    cands: list = [GBMForecaster]
    try:
        import statsmodels  # noqa: F401

        cands.append(SARIMAXForecaster)
    except ImportError:
        pass
    cands += [DriftForecaster, SeasonalNaiveForecaster, NaiveForecaster]
    return cands


def evaluate_models(
    series: Series,
    horizon: int = 12,
    min_train: int = 48,
    step: int = 6,
    models: list | None = None,
) -> list[tuple]:
    """Run every candidate through an identical walk-forward backtest.

    Returns ``[(factory, BacktestResult), ...]`` — the raw material for both
    the leaderboard table and auto-selection of the headline model.
    """
    return [
        (factory, walk_forward(series, factory, horizon=horizon,
                               min_train=min_train, step=step))
        for factory in (models or default_models())
    ]


def run_leaderboard(
    series: Series,
    horizon: int = 12,
    level: float = 0.80,
    min_train: int = 48,
    step: int = 6,
    models: list | None = None,
) -> list[dict]:
    """Backtest every model identically and return rows sorted by MAE (best first)."""
    rows = []
    for factory, bt in evaluate_models(series, horizon=horizon, min_train=min_train,
                                       step=step, models=models):
        rows.append({
            "model": factory.name,
            "mae": bt.metrics["mae"],
            "mape": bt.metrics["mape"],
            "mase": bt.metrics["mase"],
            "skill_vs_naive": bt.metrics["skill_vs_naive"],
            "coverage": holdout_coverage(bt, level=level),
            "n_origins": bt.n_origins,
        })
    rows.sort(key=lambda r: r["mae"])
    return rows


def render_leaderboard(rows: list[dict], series: Series, horizon: int, level: float) -> str:
    pct = int(round(level * 100))
    head = (
        f"WALK-FORWARD LEADERBOARD  ({series.name}, h={horizon} months, "
        f"{rows[0]['n_origins']} origins)\n"
        f"{'model':<28} {'MAPE':>7} {'MASE':>6} {'vs naive':>9} {f'{pct}% holdout cov.':>17}"
    )
    lines = [head, "-" * len(head.splitlines()[-1])]
    for r in rows:
        if not math.isfinite(r["mape"]):
            # a model can blow up (e.g. SARIMAX extrapolating near-zero rates);
            # say so instead of printing inf — it sorts last and never auto-wins
            lines.append(f"{r['model']:<28} {'— diverged on this series —':>42}")
            continue
        cov = f"{r['coverage']:.1f}%" if r["coverage"] == r["coverage"] else "n/a"
        lines.append(
            f"{r['model']:<28} {r['mape']:>6.2f}% {r['mase']:>6.2f} "
            f"{r['skill_vs_naive']:>+8.1f}% {cov:>17}"
        )
    lines.append("")
    lines.append("vs naive = % lower MAE than the random-walk forecast at the same horizon.")
    lines.append(f"holdout cov. = how often later origins landed inside the {pct}% finite-")
    lines.append("sample conformal band built from earlier origins only — an honest,")
    lines.append("out-of-sample calibration check.")
    return "\n".join(lines)
