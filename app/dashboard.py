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

skill = facts["skill_vs_naive"]
(st.success if skill > 0 else st.warning)(
    f"The model {'beats' if skill > 0 else 'does NOT beat'} the random-walk forecast "
    f"({skill:+.1f}% MAE vs naive)."
)

with st.expander("How do I read this?"):
    st.markdown(
        "- **The blue line** is the most likely path; **the shaded band** is where the "
        "value should land about 80% of the time. The band is sized from this method's "
        "*actual past misses* on this series — not a textbook formula.\n"
        "- **Typical miss (MAPE)**: before forecasting, Delphi replayed history and "
        "measured how far off this method was, on average, at moments it hadn't seen.\n"
        "- **vs naive**: how much smaller those misses were than 'assume nothing "
        "changes' — the bar any forecast must clear to be worth anything.\n"
        "- **Model 'auto'**: five methods compete on older data; the winner forecasts, "
        "and its report card comes from newer data it never saw during selection."
    )
