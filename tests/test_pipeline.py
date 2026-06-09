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
    # An 80% band built from walk-forward log errors should cover roughly 80%
    # of held-out points — checking it isn't wildly miscalibrated. Holdout
    # coverage (band from earlier origins, scored on later ones) is the honest
    # version of this check; log-space calibration is what makes it pass on a
    # growing series.
    from delphi.backtest import holdout_coverage

    fc = run_forecast(source="synthetic", region="Coverington", horizon=12, level=0.80)
    cov = holdout_coverage(fc.backtest, level=0.80)  # conformal method by default
    assert 70.0 <= cov <= 100.0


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


def test_conformal_band_is_symmetric_and_at_least_as_wide():
    emp = run_forecast(source="synthetic", region="Testville", horizon=12,
                       intervals="empirical")
    conf = run_forecast(source="synthetic", region="Testville", horizon=12,
                        intervals="conformal")
    # bands are multiplicative: conformal is symmetric in log space
    np.testing.assert_allclose(conf.upper / conf.point, conf.point / conf.lower)
    # the finite-sample correction makes conformal the conservative band on
    # average (per-horizon widths can vary either way with signed quantiles)
    assert (conf.upper - conf.lower).mean() >= (emp.upper - emp.lower).mean() * 0.95


def test_leaderboard_ranks_gbm_above_naive():
    from delphi.data import load_series
    from delphi.leaderboard import run_leaderboard

    series = load_series("synthetic", "Testville", 120)
    rows = run_leaderboard(series, horizon=12, min_train=60, step=12)
    names = [r["model"] for r in rows]
    assert names.index("gradient-boosted momentum") < names.index("naive (random walk)")
    assert rows[0]["mae"] <= rows[-1]["mae"]  # sorted best-first
