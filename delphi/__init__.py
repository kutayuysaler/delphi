"""Delphi — a forecasting agent that refuses to predict without backtesting.

Turn a plain-English economic question into a forecast that ships with
calibrated prediction intervals, a walk-forward backtest, and a grounded
report whose every number is computed from the data.
"""

__version__ = "0.1.0"

from .forecast import run_forecast, Forecast  # noqa: E402,F401
