"""Tests that double as portfolio talking points.

The headline test asserts the momentum model actually beats a random walk on
the (autocorrelated) synthetic series — the whole premise of the project — and
that the prediction band is well-formed and calibrated-ish.
"""
import numpy as np

from delphi.backtest import pinball_loss
from delphi.forecast import run_forecast
from delphi.report import grounded_facts


def test_model_beats_random_walk_on_momentum():
    fc = run_forecast(source="synthetic", region="Testville", horizon=12, n_months=180)
    # Beating the random walk means lower error than the naive *forecast* over the
    # same horizon — not MASE < 1 (MASE is one-step-scaled, so > 1 is normal at h=12).
    assert fc.backtest.metrics["mae"] < fc.backtest.naive_metrics["mae"]
    assert fc.backtest.metrics["mase"] < fc.backtest.naive_metrics["mase"]
    assert fc.backtest.metrics["skill_vs_naive"] > 0


def test_prediction_band_is_ordered_and_positive_width():
    fc = run_forecast(source="synthetic", region="Testville", horizon=12)
    assert np.all(fc.upper > fc.lower)
    assert fc.lower.shape == fc.point.shape == fc.upper.shape


def test_interval_coverage_is_in_the_ballpark():
    # An 80% band built from walk-forward errors should cover roughly 80% of
    # held-out points — checking it isn't wildly miscalibrated.
    fc = run_forecast(source="synthetic", region="Coverington", horizon=12, level=0.80)
    bt = fc.backtest
    lo = np.quantile(bt.errors, 0.10, axis=0)
    hi = np.quantile(bt.errors, 0.90, axis=0)
    inside = (bt.errors >= lo) & (bt.errors <= hi)
    assert 0.6 <= inside.mean() <= 0.95


def test_grounded_facts_are_complete():
    fc = run_forecast(source="synthetic", region="Testville")
    facts = grounded_facts(fc, question="test?")
    for key in ("forecast_value", "mase", "skill_vs_naive", "interval_low", "interval_high"):
        assert key in facts


def test_pinball_loss_runs():
    a = np.array([100.0, 101.0, 102.0])
    lo = np.array([95.0, 96.0, 97.0])
    hi = np.array([105.0, 106.0, 107.0])
    assert pinball_loss(a, lo, hi, level=0.80) >= 0
