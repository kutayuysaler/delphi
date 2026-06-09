"""Delphi dashboard — backtested forecasts with an honest report card.

    pip install -e '.[app]'
    streamlit run app/dashboard.py
"""
from __future__ import annotations

import streamlit as st

from delphi.forecast import run_forecast
from delphi.leaderboard import run_leaderboard
from delphi.data import load_series
from delphi.report import grounded_facts, render_plain
from delphi.viz import make_plotly_figure

st.set_page_config(page_title="Delphi — backtested forecasting",
                   page_icon="🔮", layout="wide")

st.markdown("""
<style>
  /* hide default Streamlit chrome so it reads as a product, not a script */
  #MainMenu, footer, [data-testid="stToolbar"], .stDeployButton { display: none; }
  header[data-testid="stHeader"] { background: transparent; }
  div.block-container { padding-top: 1.6rem; max-width: 1100px; }
  [data-testid="stMetricValue"] { font-size: 2.1rem; }
  [data-testid="stSidebarHeader"] { padding-bottom: 0; }
</style>
""", unsafe_allow_html=True)

SERIES_PRESETS = {
    "Housing — pick a region (synthetic, offline)": ("synthetic", None),
    "US inflation — CPI (live FRED)": ("fred", "CPIAUCSL"),
    "US unemployment rate (live FRED)": ("fred", "UNRATE"),
    "Fed funds rate (live FRED)": ("fred", "FEDFUNDS"),
}

with st.sidebar:
    st.title("🔮 Delphi")
    st.caption("The forecasting agent that refuses to predict without backtesting.")
    preset = st.selectbox("Data", list(SERIES_PRESETS))
    source, series_id = SERIES_PRESETS[preset]
    region = st.text_input("Region", "Austin",
                           disabled=(source != "synthetic"))
    horizon = st.slider("Forecast horizon (months)", 6, 36, 12, step=3)
    level = st.select_slider("Confidence band", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], 0.8)
    model = st.selectbox(
        "Model", ["auto", "gbm", "sarimax", "drift"],
        help="auto = five methods compete on older data; the winner forecasts "
             "and is scored on newer data it never saw.",
    )
    st.divider()
    st.caption("Every number on this page is computed from the data — "
               "nothing is invented.")


@st.cache_data(show_spinner="Replaying history (walk-forward backtest)…")
def _forecast(source, series_id, region, horizon, level, model):
    return run_forecast(source=source, region=region, horizon=horizon,
                        level=level, model=model, series_id=series_id)


@st.cache_data(show_spinner="Running the five-model bake-off…")
def _leaderboard(source, series_id, region, horizon, level):
    series = load_series(source, region, 180, None, series_id)
    return run_leaderboard(series, horizon=horizon, level=level)


try:
    fc = _forecast(source, series_id, region, horizon, level, model)
except Exception as exc:
    st.error(f"Could not load this series: {exc}")
    st.stop()

facts = grounded_facts(fc)
tab_fc, tab_lb, tab_how = st.tabs(["Forecast", "Model bake-off", "How it works"])


def _compact(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"{v / 1e6:.2f}M"
    if abs(v) >= 10_000:
        return f"{v / 1e3:,.0f}K"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:,.2f}"


with tab_fc:
    chg = facts["pct_change"]
    pct = int(round(level * 100))
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast in {horizon} months", _compact(facts["forecast_value"]),
              delta=f"{chg:+.1f}%")
    c1.caption(f"{pct}% range: **{_compact(facts['interval_low'])} – "
               f"{_compact(facts['interval_high'])}** — sized from real past misses")
    c2.metric("Typical miss (backtested)", f"{facts['mape']:.1f}%",
              delta=f"{facts['mape'] - facts['naive_mape']:+.1f}pp vs lazy guess",
              delta_color="inverse")
    c2.caption(f"measured over {facts['backtest_origins']} walk-forward replays")
    c3.metric("Skill vs random walk", f"{facts['skill_vs_naive']:+.0f}%",
              help="How much smaller this model's backtested misses were than "
                   "'assume nothing changes'. Positive = it earned its keep.")
    c3.caption(f"model: {facts['model']}")

    st.plotly_chart(make_plotly_figure(fc), use_container_width=True,
                    config={"displayModeBar": False})
    with st.container(border=True):
        st.markdown(f"**In plain English** — {render_plain(facts)}")

    if facts["skill_vs_naive"] <= 0:
        st.warning("The lazy no-change guess beat this model in the backtest. "
                   "Delphi shows you that instead of hiding it.")

with tab_lb:
    st.subheader("Every model through the same walk-forward gauntlet")
    rows = _leaderboard(source, series_id, region, horizon, level)
    st.dataframe(
        [
            {
                "model": ("★ " if i == 0 else "") + r["model"],
                "typical miss (MAPE)": (f"{r['mape']:.2f}%" if r["mape"] == r["mape"]
                                        and r["mape"] != float("inf") else "diverged"),
                "MASE": (f"{r['mase']:.2f}" if r["mase"] == r["mase"]
                         and r["mase"] != float("inf") else "—"),
                "skill vs naive": (f"{r['skill_vs_naive']:+.1f}%"
                                   if r["skill_vs_naive"] == r["skill_vs_naive"]
                                   and r["skill_vs_naive"] != float("-inf") else "—"),
                f"{int(round(level*100))}% holdout coverage": (
                    f"{r['coverage']:.1f}%" if r["coverage"] == r["coverage"] else "n/a"),
            }
            for i, r in enumerate(rows)
        ],
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "skill vs naive = % smaller misses than 'assume nothing changes' over the same "
        "horizon. Holdout coverage = how often later reality landed inside a band built "
        "from earlier origins only — an out-of-sample check that the band keeps its promise."
    )

with tab_how:
    st.markdown(
        """
        #### The idea
        Anyone can draw a line going up. Delphi only shows a forecast after proving
        how that exact method performed on the past it never saw:

        1. **Walk-forward backtest** — rewind history, forecast forward using only
           what was knowable then, compare against what really happened. Repeat at
           ~21 past moments.
        2. **Beat the lazy guess or say so** — every model is benchmarked against
           *"assume nothing changes"* (the random walk). When the lazy guess wins,
           the report says so.
        3. **Bands from real misses** — the shaded band is sized from the method's
           actual past errors (split-conformal, finite-sample corrected), so "80%"
           is a checked claim, not a vibe.
        4. **Honest model selection** — five methods compete on older data; the
           winner forecasts and is scored on newer data it never saw during the
           tryout (nested selection — no winner's curse).

        #### The fine print
        - Bands are calibrated in **log space**, so they scale correctly with a
          growing series.
        - Real-data coverage can dip under the target across regime breaks (e.g.
          the 2021-22 inflation surge) — the bake-off tab reports it instead of
          hiding it.
        - The plain-English summary is generated from the same computed facts as
          the technical report; the friendly version cannot drift from the honest one.
        """
    )
