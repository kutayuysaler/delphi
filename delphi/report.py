"""Grounded report builder.

This is the deterministic core of Delphi's "won't bullshit you" promise: the
report contains no figure that isn't a backtest metric, a data fact, or a model
output. The optional LLM layer (see :mod:`delphi.agent.llm`) only ever rewrites
*these same facts* into prose — it is never the source of a number.
"""
from __future__ import annotations

import textwrap

import pandas as pd

from .forecast import Forecast


def _yoy_at_horizon(fc: Forecast) -> float | None:
    """Implied year-over-year % change at the forecast horizon's end, computed
    against the value 12 months prior (a historical value when horizon <= 12,
    an earlier forecast point when horizon > 12)."""
    combined = pd.concat([fc.series.values, pd.Series(fc.point, index=fc.index)])
    ref = fc.index[-1] - pd.DateOffset(months=12)
    base = combined.get(ref)
    if base is None or base != base or base <= 0:
        return None
    return float((float(fc.point[-1]) / float(base) - 1) * 100)


def grounded_facts(fc: Forecast, question: str | None = None) -> dict:
    """Collect every number the report is allowed to state, computed from data.

    Under nested auto-selection the headline metrics come from the winner's
    *validation* origins (the ones it was not selected on) — see
    ``metrics_scope`` and ``selection_split``.
    """
    y = fc.series.values
    last = float(y.iloc[-1])
    end = float(fc.point[-1])
    bt = fc.backtest
    metrics = fc.validation_metrics or bt.metrics
    naive_metrics = fc.validation_naive_metrics or bt.naive_metrics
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
        "yoy_at_horizon_pct": _yoy_at_horizon(fc),
        "level": fc.level,
        "interval_low": float(fc.lower[-1]),
        "interval_high": float(fc.upper[-1]),
        "model": fc.model_name,
        "candidates": fc.selected_from,
        "fallback_to_naive": fc.fallback_to_naive,
        "model_selection": (
            f"auto (best walk-forward MAE of {fc.selected_from} candidates)"
            if fc.selected_from else "fixed"
        ),
        "metrics_scope": "validation" if fc.validation_metrics else "full",
        "selection_split": list(fc.selection_split) if fc.selection_split else None,
        "interval_method": fc.interval_method,
        "backtest_origins": bt.n_origins,
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "mape": metrics["mape"],
        "mase": metrics["mase"],
        "naive_mape": naive_metrics["mape"],
        "naive_mase": naive_metrics["mase"],
        "skill_vs_naive": metrics["skill_vs_naive"],
    }


def _fmt(v: float, units: str) -> str:
    decimals = 0 if abs(v) >= 100 else 2  # 332 index points, but 4.24 %
    return f"{v:,.{decimals}f} {units}".strip()


def render_plain(f: dict) -> str:
    """A 3–4 sentence summary for non-specialists. Same facts, zero jargon —
    this is generated from the computed numbers, exactly like the rest of the
    report, so the friendly version can't drift from the honest one."""
    pct = int(round(f["level"] * 100))
    chg = f["pct_change"]
    if chg > 0.5:
        direction = f"rise about {chg:.0f}%"
    elif chg < -0.5:
        direction = f"fall about {abs(chg):.0f}%"
    else:
        direction = "stay roughly flat"

    sentences = [
        (f"{f['series_name']} is forecast to {direction} over the next "
         f"{f['horizon']} months, to around {_fmt(f['forecast_value'], f['units'])}. "
         f"Based on how wrong this method has actually been before, the true value "
         f"should land between {_fmt(f['interval_low'], f['units'])} and "
         f"{_fmt(f['interval_high'], f['units'])} about {pct}% of the time."),
        (f"Before showing you this, Delphi re-ran the same method at "
         f"{f['backtest_origins']} points in the past and compared its predictions "
         f"to what really happened: it was typically off by {f['mape']:.1f}%, versus "
         f"{f['naive_mape']:.1f}% for simply assuming nothing changes."),
    ]
    if f.get("fallback_to_naive"):
        sentences.append(
            f"All {f['candidates']} forecasting methods competed — and none kept a real "
            "edge over simply assuming no change on data they hadn't seen. So rather "
            "than pretend, this forecast IS that humble no-change baseline, with "
            "honestly-sized uncertainty around it."
        )
    elif f["skill_vs_naive"] > 0:
        sentences.append(
            f"So the method has earned some trust here — its past misses were "
            f"{f['skill_vs_naive']:.0f}% smaller than the lazy guess."
        )
    else:
        sentences.append(
            "Honestly, the lazy no-change guess did better in the past — "
            "treat this forecast with extra skepticism."
        )
    if (f.get("metrics_scope") == "validation" and f.get("candidates")
            and not f.get("fallback_to_naive")):
        sentences.append(
            f"({f['candidates']} forecasting methods competed for this job on older "
            f"data; {f['model']} won, and the track record above comes from newer "
            f"data it had never seen during the tryout.)"
        )
    return " ".join(sentences)


def render_text(f: dict, color: bool = False) -> str:
    """A plain-text, fully grounded forecast report. ``color=True`` adds ANSI
    styling for terminals (the content is byte-identical otherwise)."""
    if color:
        def C(s: str, code: str) -> str:
            return f"\033[{code}m{s}\033[0m"
    else:
        def C(s: str, code: str) -> str:
            return s
    BOLD, GREEN, RED, DIM = "1", "32", "31", "2"

    beats = f["skill_vs_naive"] > 0
    verdict = "beats" if beats else "does NOT beat"
    pct = int(round(f["level"] * 100))
    lines = [
        f"Question: {f['question'] or '(none — using region/horizon flags)'}",
        f"Series:   {f['series_name']}  [source: {f['source']}]",
        f"History:  {f['n_obs']} months, {f['history_start']} -> {f['history_end']}",
        "",
        C("IN PLAIN ENGLISH", BOLD),
        textwrap.fill(render_plain(f), width=76,
                      initial_indent="  ", subsequent_indent="  "),
        "",
        C(f"FORECAST  ({f['horizon']} months -> {f['forecast_end_date']})", BOLD),
        f"  last observed : {_fmt(f['last_value'], f['units'])}",
        f"  point         : {_fmt(f['forecast_value'], f['units'])}  ({f['pct_change']:+.1f}%)",
        f"  {pct}% interval  : {_fmt(f['interval_low'], f['units'])} – {_fmt(f['interval_high'], f['units'])}",
    ]
    if f.get("yoy_at_horizon_pct") is not None:
        lines.append(f"  implied YoY   : {f['yoy_at_horizon_pct']:+.1f}% at horizon end")
    lines += [
        "",
        C(f"BACKTEST  (walk-forward, {f['backtest_origins']} origins, model: {f['model']})", BOLD),
        f"  MAPE          : {f['mape']:.2f}%   (random walk: {f['naive_mape']:.2f}%)",
        f"  MASE          : {f['mase']:.2f}    (random walk: {f['naive_mase']:.2f}; lower is better)",
        (C("  verdict       : no candidate beat the random walk out-of-sample", RED)
         if f.get("fallback_to_naive") else
         C(f"  verdict       : model {verdict} the random-walk forecast by {f['skill_vs_naive']:.1f}% MAE",
           GREEN if beats else RED)),
    ]
    if f.get("model_selection", "").startswith("auto"):
        if f.get("fallback_to_naive"):
            k, v = f["selection_split"]
            lines.append(
                C(f"  selection     : auto — the selection winner LOST its edge on the {v}", RED)
            )
            lines.append(
                C("                  validation origins, so Delphi declines to be clever:", RED)
            )
            lines.append(
                C("                  this forecast is the no-change baseline, stated plainly.", RED)
            )
        elif f.get("metrics_scope") == "validation":
            k, v = f["selection_split"]
            lines.append(
                f"  selection     : auto — won the {k} earlier selection origins"
            )
            lines.append(
                f"  scoring       : metrics above are from the {v} later validation origins"
            )
            lines.append(
                "                  (nested selection — no winner's curse in the reported skill)"
            )
        else:
            lines.append(f"  selection     : {f['model_selection']}")
            lines.append(
                "                  (selected on this same backtest — treat skill as slightly optimistic)"
            )
    lines += [
        "",
    ]
    if f.get("interval_method") == "conformal":
        lines += [
            C(f"The {pct}% band is a split-conformal interval (finite-sample corrected)", DIM),
            C("built from this model's absolute walk-forward errors at each horizon.", DIM),
        ]
    else:
        lines += [
            C(f"The {pct}% band is the empirical range of this model's walk-forward", DIM),
            C("errors at each horizon — a measured interval, not an assumption.", DIM),
        ]
    return "\n".join(lines)


def render_markdown(f: dict) -> str:
    """A Markdown version of the grounded report (handy for the dashboard/README)."""
    verdict = "beats" if f["skill_vs_naive"] > 0 else "does **not** beat"
    pct = int(round(f["level"] * 100))
    return "\n".join([
        f"> **In plain English:** {render_plain(f)}",
        "",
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
    ] + ([
        f"- Selection: nested — winner picked on {f['selection_split'][0]} early origins, "
        f"scored on the {f['selection_split'][1]} later ones (no winner's curse)",
    ] if f.get("metrics_scope") == "validation" else []))
