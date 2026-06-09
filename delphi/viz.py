"""Forecast chart: recent history, the forecast path, and the calibrated band.

Design notes: the chart zooms to a trailing window (default 48 months) so a
12-month forecast reads as a real projection instead of a sliver next to 15
years of history; the endpoint is annotated with the forecast value; the
subtitle carries the backtest verdict so the chart is honest standalone.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: works in CI and on servers
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .forecast import Forecast  # noqa: E402

INK = "#1c2333"       # history line
ACCENT = "#2563eb"    # forecast line / band
MUTED = "#7c8698"     # gridlines, secondary text


def _fmt_val(v: float) -> str:
    decimals = 0 if abs(v) >= 100 else 2
    return f"{v:,.{decimals}f}"


def make_figure(fc: Forecast, lookback: int = 48):
    """Build and return the matplotlib figure for a forecast."""
    y = fc.series.values
    hist = y.iloc[-lookback:] if len(y) > lookback else y
    metrics = fc.validation_metrics or fc.backtest.metrics
    skill = metrics["skill_vs_naive"]
    pct = int(round(fc.level * 100))

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(hist.index, hist.to_numpy(), color=INK, lw=2.0, label="history",
            solid_capstyle="round")
    ax.plot(fc.index, fc.point, color=ACCENT, lw=2.6, label="forecast",
            solid_capstyle="round")
    ax.fill_between(fc.index, fc.lower, fc.upper, color=ACCENT, alpha=0.14,
                    linewidth=0, label=f"{pct}% band (from real past misses)")
    ax.plot(fc.index, fc.lower, color=ACCENT, lw=0.8, alpha=0.45)
    ax.plot(fc.index, fc.upper, color=ACCENT, lw=0.8, alpha=0.45)

    # the "today" seam
    ax.axvline(y.index[-1], color=MUTED, ls=(0, (4, 4)), lw=1.0, alpha=0.8)
    ax.scatter([y.index[-1]], [float(y.iloc[-1])], color=INK, s=26, zorder=5)

    # endpoint annotation, with breathing room on the right
    ax.annotate(
        _fmt_val(float(fc.point[-1])),
        xy=(fc.index[-1], float(fc.point[-1])),
        xytext=(10, 0), textcoords="offset points",
        color=ACCENT, fontsize=11, fontweight="bold", va="center",
    )
    ax.set_xlim(hist.index[0], fc.index[-1] + pd.DateOffset(months=max(3, fc.horizon // 3)))

    verdict = (
        f"beats the random walk by {skill:.0f}% MAE"
        if skill > 0 else "does NOT beat a random walk — skepticism advised"
    )
    ax.set_title(
        f"{fc.horizon}-month forecast · {fc.model_name} · "
        f"walk-forward backtest: {verdict}",
        loc="left", fontsize=9.5, color=MUTED, pad=10,
    )
    fig.suptitle(fc.series.name, x=0.065, y=0.97, ha="left",
                 fontsize=15, fontweight="bold", color=INK)

    ax.set_ylabel(fc.series.units or "value", color=MUTED, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", alpha=0.22, lw=0.7)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    fig.text(0.065, 0.015,
             "Delphi — the forecasting agent that refuses to predict without backtesting",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    return fig


def plot_forecast(fc: Forecast, path: str, lookback: int = 48) -> str:
    fig = make_figure(fc, lookback=lookback)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
