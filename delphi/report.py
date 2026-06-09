"""Grounded report builder.

This is the deterministic core of Delphi's "won't bullshit you" promise: the
report contains no figure that isn't a backtest metric, a data fact, or a model
output. The optional LLM layer (see :mod:`delphi.agent.llm`) only ever rewrites
*these same facts* into prose — it is never the source of a number.
"""
from __future__ import annotations

from .forecast import Forecast


def grounded_facts(fc: Forecast, question: str | None = None) -> dict:
    """Collect every number the report is allowed to state, computed from data."""
    y = fc.series.values
    last = float(y.iloc[-1])
    end = float(fc.point[-1])
    bt = fc.backtest
    return {
        "question": question,
        "series_name": fc.series.name,
        "units": fc.series.units,
        "source": fc.series.source,
        "n_obs": len(y),
        "history_start": str(y.index[0].date()),
        "history_end": str(y.index[-1].date()),
        "horizon": fc.horizon,
        "forecast_end_date": str(fc.index[-1].date()),
        "last_value": last,
        "forecast_value": end,
        "pct_change": (end / last - 1) * 100,
        "level": fc.level,
        "interval_low": float(fc.lower[-1]),
        "interval_high": float(fc.upper[-1]),
        "model": fc.model_name,
        "interval_method": fc.interval_method,
        "backtest_origins": bt.n_origins,
        "mae": bt.metrics["mae"],
        "rmse": bt.metrics["rmse"],
        "mape": bt.metrics["mape"],
        "mase": bt.metrics["mase"],
        "naive_mape": bt.naive_metrics["mape"],
        "naive_mase": bt.naive_metrics["mase"],
        "skill_vs_naive": bt.metrics["skill_vs_naive"],
    }


def _fmt(v: float, units: str) -> str:
    return f"{v:,.0f} {units}".strip()


def render_text(f: dict) -> str:
    """A plain-text, fully grounded forecast report."""
    verdict = "beats" if f["skill_vs_naive"] > 0 else "does NOT beat"
    pct = int(round(f["level"] * 100))
    lines = [
        f"Question: {f['question'] or '(none — using region/horizon flags)'}",
        f"Series:   {f['series_name']}  [source: {f['source']}]",
        f"History:  {f['n_obs']} months, {f['history_start']} -> {f['history_end']}",
        "",
        f"FORECAST  ({f['horizon']} months -> {f['forecast_end_date']})",
        f"  last observed : {_fmt(f['last_value'], f['units'])}",
        f"  point         : {_fmt(f['forecast_value'], f['units'])}  ({f['pct_change']:+.1f}%)",
        f"  {pct}% interval  : {_fmt(f['interval_low'], f['units'])} – {_fmt(f['interval_high'], f['units'])}",
        "",
        f"BACKTEST  (walk-forward, {f['backtest_origins']} origins, model: {f['model']})",
        f"  MAPE          : {f['mape']:.2f}%   (random walk: {f['naive_mape']:.2f}%)",
        f"  MASE          : {f['mase']:.2f}    (random walk: {f['naive_mase']:.2f}; lower is better)",
        f"  verdict       : model {verdict} the random-walk forecast by {f['skill_vs_naive']:.1f}% MAE",
        "",
    ]
    if f.get("interval_method") == "conformal":
        lines += [
            f"The {pct}% band is a split-conformal interval (finite-sample corrected)",
            "built from this model's absolute walk-forward errors at each horizon.",
        ]
    else:
        lines += [
            f"The {pct}% band is the empirical range of this model's walk-forward",
            "errors at each horizon — a measured interval, not an assumption.",
        ]
    return "\n".join(lines)


def render_markdown(f: dict) -> str:
    """A Markdown version of the grounded report (handy for the dashboard/README)."""
    verdict = "beats" if f["skill_vs_naive"] > 0 else "does **not** beat"
    pct = int(round(f["level"] * 100))
    return "\n".join([
        f"**{f['series_name']}** · source: `{f['source']}` · {f['n_obs']} months "
        f"({f['history_start']} → {f['history_end']})",
        "",
        f"### Forecast — {f['horizon']} months → {f['forecast_end_date']}",
        f"- Last observed: **{_fmt(f['last_value'], f['units'])}**",
        f"- Point forecast: **{_fmt(f['forecast_value'], f['units'])}** ({f['pct_change']:+.1f}%)",
        f"- {pct}% interval: {_fmt(f['interval_low'], f['units'])} – {_fmt(f['interval_high'], f['units'])}",
        "",
        f"### Backtest — walk-forward, {f['backtest_origins']} origins",
        f"- MAPE: **{f['mape']:.2f}%** (random walk: {f['naive_mape']:.2f}%)",
        f"- MASE: **{f['mase']:.2f}** (random walk: {f['naive_mase']:.2f}; lower is better)",
        f"- Verdict: model {verdict} the random-walk forecast by **{f['skill_vs_naive']:.1f}%** MAE",
    ])
