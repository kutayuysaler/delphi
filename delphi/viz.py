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

    if getattr(fc, "fallback_to_naive", False):
        verdict = "no model beat the random walk — showing the no-change baseline"
    elif skill > 0:
        verdict = f"beats the random walk by {skill:.0f}% MAE"
    else:
        verdict = "does NOT beat a random walk — skepticism advised"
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
             "Delphi — the forecasting agent that refuses to predict without backtesting"
             f"  ·  data: {fc.series.source}",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    return fig


def plot_forecast(fc: Forecast, path: str, lookback: int = 48) -> str:
    fig = make_figure(fc, lookback=lookback)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def make_plotly_figure(fc: Forecast, lookback: int = 48):
    """Interactive dark-native chart for the dashboard (requires plotly).

    Transparent backgrounds so it sits on the app's own dark surface; hover
    gives exact values; the forecast trace starts from the last observation so
    the seam reads as one continuous path.
    """
    import plotly.graph_objects as go

    y = fc.series.values
    hist = y.iloc[-lookback:] if len(y) > lookback else y
    last_t, last_v = y.index[-1], float(y.iloc[-1])
    metrics = fc.validation_metrics or fc.backtest.metrics
    skill = metrics["skill_vs_naive"]
    pct = int(round(fc.level * 100))
    vfmt = ",.0f" if abs(float(fc.point[-1])) >= 100 else ",.2f"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(fc.index), y=list(fc.upper), mode="lines",
        line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=list(fc.index), y=list(fc.lower), mode="lines", fill="tonexty",
        fillcolor="rgba(96,165,250,0.15)", line=dict(width=0),
        name=f"{pct}% band (real past misses)",
        hovertemplate=f"%{{y:{vfmt}}}<extra>band edge</extra>"))
    fig.add_trace(go.Scatter(
        x=list(hist.index), y=list(hist.to_numpy()), mode="lines",
        name="history", line=dict(color="#cbd5e1", width=2.2),
        hovertemplate=f"%{{y:{vfmt}}}<extra>history</extra>"))
    fig.add_trace(go.Scatter(
        x=[last_t, *fc.index], y=[last_v, *fc.point], mode="lines",
        name="forecast", line=dict(color="#60a5fa", width=3),
        hovertemplate=f"%{{y:{vfmt}}}<extra>forecast</extra>"))

    fig.add_shape(type="line", x0=last_t, x1=last_t, y0=0, y1=1,
                  yref="paper", line=dict(color="rgba(148,163,184,0.45)",
                                          width=1, dash="dash"))
    fig.add_annotation(x=fc.index[-1], y=float(fc.point[-1]),
                       text=f"<b>{float(fc.point[-1]):{vfmt}}</b>",
                       showarrow=False, xanchor="left", xshift=10,
                       font=dict(color="#60a5fa", size=14))

    if getattr(fc, "fallback_to_naive", False):
        verdict = "no model beat the random walk — showing the no-change baseline"
    elif skill > 0:
        verdict = f"beats the random walk by {skill:.0f}% MAE"
    else:
        verdict = "does NOT beat a random walk"
    fig.update_layout(
        title=dict(text=f"{fc.series.name}  ·  {fc.series.source}  ·  "
                        f"walk-forward: {verdict}",
                   font=dict(size=13, color="#94a3b8"), x=0.01),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0,
                    font=dict(size=11)),
        margin=dict(l=10, r=80, t=70, b=10),
        height=470,
        xaxis=dict(gridcolor="rgba(148,163,184,0.10)", zeroline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.10)", zeroline=False,
                   title=fc.series.units or None),
    )
    return fig
