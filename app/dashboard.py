"""Delphi dashboard — backtested forecasts with an honest report card.

    pip install -e '.[app]'
    streamlit run app/dashboard.py
"""
from __future__ import annotations

import os
import tempfile

import streamlit as st

from delphi.data import load_series
from delphi.forecast import run_forecast
from delphi.leaderboard import run_leaderboard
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

WORLD_INFLATION = {
    "Euro area": "CP0000EZ19M086NEST",
    "Germany": "CP0000DEM086NEST",
    "France": "CP0000FRM086NEST",
    "Italy": "CP0000ITM086NEST",
    "Spain": "CP0000ESM086NEST",
    "Netherlands": "CP0000NLM086NEST",
    "Türkiye": "CP0000TRM086NEST",
}
MARKETS = {
    "S&P 500": "SP500",
    "US Dollar per Euro": "EXUSEU",
    "Japanese Yen per US Dollar": "EXJPUS",
    "US Dollar per British Pound": "EXUSUK",
    "US 10-year Treasury yield": "GS10",
}
US_MACRO = {
    "Inflation (CPI)": "CPIAUCSL",
    "Unemployment rate": "UNRATE",
    "Fed funds rate": "FEDFUNDS",
}
CATEGORIES = [
    "🏙️ US metro housing — Zillow",
    "🌍 World inflation — FRED",
    "💹 Markets — S&P 500, FX, rates",
    "🇺🇸 US macro — FRED",
    "🧪 Demo housing — offline",
    "📂 Your own CSV",
]

with st.sidebar:
    st.title("🔮 Delphi")
    st.caption("The forecasting agent that refuses to predict without backtesting.")
    category = st.selectbox(
        "Data", CATEGORIES,
        help="Everything except the demo is real, fetched live from trusted, "
             "keyless sources (Zillow ZHVI, FRED) and cached.",
    )

    source, series_id, region, csv_bytes = "fred", None, "New York", None
    if category.startswith("🏙️"):
        source = "zillow"
        region = st.text_input("US metro", "New York",
                               help="Matches Zillow metro names — try 'Austin, TX', "
                                    "'Miami', 'Chicago'. ~900 US metros.")
    elif category.startswith("🌍"):
        series_id = WORLD_INFLATION[st.selectbox("Economy", list(WORLD_INFLATION))]
    elif category.startswith("💹"):
        series_id = MARKETS[st.selectbox("Instrument", list(MARKETS))]
    elif category.startswith("🇺🇸"):
        series_id = US_MACRO[st.selectbox("Series", list(US_MACRO))]
    elif category.startswith("🧪"):
        source = "synthetic"
        region = st.text_input("City (any name — it seeds the demo)", "Atlantis")
    else:
        source = "csv"
        up = st.file_uploader("CSV with two columns: date, value (monthly)",
                              type=["csv"])
        if up is not None:
            csv_bytes = up.getvalue()

    horizon = st.slider("Forecast horizon (months)", 6, 36, 12, step=3)
    level = st.select_slider("Confidence band", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], 0.8)
    model = st.selectbox(
        "Model", ["auto", "gbm", "sarimax", "drift"],
        help="auto = five methods compete on older data; the winner forecasts and "
             "is scored on newer data it never saw. If nothing beats 'no change', "
             "Delphi shows the no-change baseline and says so.",
    )
    st.divider()
    st.caption("Every number on this page is computed from the data — "
               "nothing is invented.")


def _with_csv_path(csv_bytes_, fn):
    if csv_bytes_ is None:
        return fn(None)
    t = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    try:
        t.write(csv_bytes_)
        t.close()
        return fn(t.name)
    finally:
        os.unlink(t.name)


@st.cache_data(show_spinner="Replaying history (walk-forward backtest)…")
def _forecast(source, series_id, region, horizon, level, model, csv_bytes=None):
    return _with_csv_path(csv_bytes, lambda path: run_forecast(
        source=source, region=region, horizon=horizon, level=level,
        model=model, series_id=series_id, csv_path=path))


@st.cache_data(show_spinner="Running the five-model bake-off…")
def _leaderboard(source, series_id, region, horizon, level, csv_bytes=None):
    series = _with_csv_path(csv_bytes, lambda path: load_series(
        source, region, 180, path, series_id))
    return run_leaderboard(series, horizon=horizon, level=level)


if source == "csv" and csv_bytes is None:
    st.info("⬆️ Upload a two-column CSV (date, value) in the sidebar to forecast any "
            "monthly series — your city's prices, your revenue, anything positive-valued. "
            "This is how you explore data Delphi doesn't ship with (e.g. non-US cities).")
    st.stop()

try:
    fc = _forecast(source, series_id, region, horizon, level, model, csv_bytes)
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
    if source == "synthetic":
        st.caption("🧪 **Demo data** — a synthetic but realistic series seeded by the "
                   "city name, so the tool works offline. Switch to a live preset "
                   "for real data.")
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
    c3.caption("no model beat the baseline — showing the baseline"
               if facts["fallback_to_naive"] else f"model: {facts['model']}")

    st.plotly_chart(make_plotly_figure(fc), use_container_width=True,
                    config={"displayModeBar": False})
    with st.container(border=True):
        st.markdown(f"**In plain English** — {render_plain(facts)}")

    if facts["fallback_to_naive"]:
        st.warning("**No model earned the right to forecast here.** All five candidates "
                   "failed to beat 'assume nothing changes' on data they hadn't seen — "
                   "so Delphi shows the no-change baseline with honestly-sized "
                   "uncertainty instead of pretending. That's the feature.")
    elif facts["skill_vs_naive"] <= 0:
        st.warning("The lazy no-change guess beat this model in the backtest. "
                   "Delphi shows you that instead of hiding it.")

with tab_lb:
    st.subheader("Every model through the same walk-forward gauntlet")
    rows = _leaderboard(source, series_id, region, horizon, level, csv_bytes)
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
           *"assume nothing changes"* (the random walk). When nothing beats it,
           Delphi's forecast **is** that baseline, clearly labeled.
        3. **Bands from real misses** — the shaded band is sized from the method's
           actual past errors (split-conformal, finite-sample corrected), so "80%"
           is a checked claim, not a vibe.
        4. **Honest model selection** — five methods compete on older data; the
           winner forecasts and is scored on newer data it never saw during the
           tryout (nested selection — no winner's curse).

        #### Where the data comes from
        | Preset | What it is |
        |---|---|
        | US metro housing | **Real** — Zillow's public ZHVI index, ~900 US metros, monthly since 2000, keyless |
        | World inflation | **Real** — Eurostat HICP for the Euro area, Germany, France, Italy, Spain, Netherlands, Türkiye, via FRED |
        | Markets | **Real** — S&P 500, dollar/euro/yen/pound FX, 10-year Treasury yield, via FRED (daily averaged to monthly) |
        | US macro | **Real** — CPI, unemployment, fed funds, via FRED |
        | Your CSV | **Real (yours)** — any monthly `date,value` series |
        | Demo housing | **Synthetic** — a realistic generator seeded by the city name, so the app works offline |

        Every FRED series in the picker was verified live before shipping. Why not
        every world *city*? No free, keyless, monthly city-level housing index
        exists for the whole world — so Delphi ships real US metros, real world
        economies, real markets, and labels the demo generator as a demo.

        #### The fine print
        - Bands are calibrated in **log space**, so they scale correctly with a
          growing series.
        - Real-data coverage can dip under target across regime breaks (e.g. the
          2021-22 inflation surge) — the bake-off tab reports it instead of hiding it.
        - The plain-English summary is generated from the same computed facts as
          the technical report; the friendly version cannot drift from the honest one.
        """
    )
