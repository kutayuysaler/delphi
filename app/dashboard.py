"""Streamlit dashboard for Delphi.

    pip install 'delphi[app]'
    streamlit run app/dashboard.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from delphi.forecast import run_forecast
from delphi.report import grounded_facts, render_markdown

st.set_page_config(page_title="Delphi", layout="centered")
st.title("Delphi — backtested forecasting")
st.caption("A forecast that ships with its own walk-forward report card.")

col1, col2, col3, col4 = st.columns(4)
region = col1.text_input("Region", "Austin")
horizon = col2.slider("Horizon (months)", 3, 36, 12)
level = col3.slider("Interval", 0.50, 0.95, 0.80, 0.05)
model = col4.selectbox("Model", ["auto", "gbm", "sarimax", "drift"], index=1,
                       help="auto = walk-forward bake-off picks the forecaster (slower)")


@st.cache_data(show_spinner="walk-forward backtesting...")
def _run(region: str, horizon: int, level: float, model: str):
    return run_forecast(source="synthetic", region=region, horizon=horizon,
                        level=level, model=model)


fc = _run(region, horizon, level, model)
facts = grounded_facts(fc, question=f"Where is {region} headed over {horizon} months?")

fig, ax = plt.subplots(figsize=(9, 4.5))
y = fc.series.values
ax.plot(y.index, y.to_numpy(), color="#222", lw=1.5, label="history")
ax.plot(fc.index, fc.point, color="#1f6feb", lw=2, label="forecast")
ax.fill_between(fc.index, fc.lower, fc.upper, color="#1f6feb", alpha=0.18,
                label=f"{int(level*100)}% interval")
ax.legend(loc="upper left", frameon=False)
ax.grid(alpha=0.25)
st.pyplot(fig)

st.markdown(render_markdown(facts))

mase = facts["mase"]
(st.success if mase < 1 else st.warning)(
    f"MASE {mase:.3f} — the model {'beats' if mase < 1 else 'does not beat'} a random walk "
    f"({facts['skill_vs_naive']:+.1f}% MAE vs naive)."
)
