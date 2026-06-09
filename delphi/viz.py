"""Plot a forecast: history, point path, and the calibrated prediction band."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: works in CI and on servers
import matplotlib.pyplot as plt  # noqa: E402

from .forecast import Forecast  # noqa: E402


def plot_forecast(fc: Forecast, path: str) -> str:
    y = fc.series.values
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y.index, y.to_numpy(), color="#222222", lw=1.6, label="history")
    ax.plot(fc.index, fc.point, color="#1f6feb", lw=2.0, label="forecast")
    ax.fill_between(fc.index, fc.lower, fc.upper, color="#1f6feb", alpha=0.18,
                    label=f"{int(round(fc.level * 100))}% interval")
    ax.axvline(y.index[-1], color="#999999", ls="--", lw=0.8)
    ax.set_title(fc.series.name)
    ax.set_ylabel(fc.series.units or "value")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
