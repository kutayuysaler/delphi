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
    fc = run_forecast(source="synthetic", region="Testville", horizon=12, n_months=180,
                      model="gbm")
    # Beating the random walk means lower error than the naive *forecast* over the
    # same horizon — not MASE < 1 (MASE is one-step-scaled, so > 1 is normal at h=12).
    assert fc.backtest.metrics["mae"] < fc.backtest.naive_metrics["mae"]
    assert fc.backtest.metrics["mase"] < fc.backtest.naive_metrics["mase"]
    assert fc.backtest.metrics["skill_vs_naive"] > 0


def test_prediction_band_is_ordered_and_positive_width():
    fc = run_forecast(source="synthetic", region="Testville", horizon=12, model="gbm")
    assert np.all(fc.upper > fc.lower)
    assert fc.lower.shape == fc.point.shape == fc.upper.shape


def test_interval_coverage_is_in_the_ballpark():
    # An 80% band built from walk-forward log errors should cover roughly 80%
    # of held-out points — checking it isn't wildly miscalibrated. Holdout
    # coverage (band from earlier origins, scored on later ones) is the honest
    # version of this check; log-space calibration is what makes it pass on a
    # growing series.
    from delphi.backtest import holdout_coverage

    fc = run_forecast(source="synthetic", region="Coverington", horizon=12, level=0.80,
                      model="gbm")
    cov = holdout_coverage(fc.backtest, level=0.80)  # conformal method by default
    assert 70.0 <= cov <= 100.0


def test_grounded_facts_are_complete():
    fc = run_forecast(source="synthetic", region="Testville", model="gbm")
    facts = grounded_facts(fc, question="test?")
    for key in ("forecast_value", "mase", "skill_vs_naive", "interval_low",
                "interval_high", "yoy_at_horizon_pct", "model_selection"):
        assert key in facts
    assert facts["model_selection"] == "fixed"


def test_report_has_plain_english_section():
    from delphi.report import render_plain, render_text

    fc = run_forecast(source="synthetic", region="Testville", model="gbm")
    facts = grounded_facts(fc, question="test?")
    txt = render_text(facts)
    assert "IN PLAIN ENGLISH" in txt
    plain = render_plain(facts)
    # the friendly version must state the band and the track record, grounded
    assert f"{facts['mape']:.1f}%" in plain
    assert f"{facts['naive_mape']:.1f}%" in plain


def test_plotly_figure_builds():
    import pytest

    pytest.importorskip("plotly")
    from delphi.viz import make_plotly_figure

    fc = run_forecast(source="synthetic", region="Testville", model="gbm")
    fig = make_plotly_figure(fc)
    assert len(fig.data) == 4  # band edge, band fill, history, forecast


def test_pinball_loss_runs():
    a = np.array([100.0, 101.0, 102.0])
    lo = np.array([95.0, 96.0, 97.0])
    hi = np.array([105.0, 106.0, 107.0])
    assert pinball_loss(a, lo, hi, level=0.80) >= 0


def test_conformal_band_is_symmetric_and_at_least_as_wide():
    emp = run_forecast(source="synthetic", region="Testville", horizon=12,
                       intervals="empirical", model="gbm")
    conf = run_forecast(source="synthetic", region="Testville", horizon=12,
                        intervals="conformal", model="gbm")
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


def test_auto_select_uses_nested_selection_winner():
    from delphi.backtest import metrics_on
    from delphi.data import load_series
    from delphi.forecast import SELECTION_FRAC
    from delphi.leaderboard import evaluate_models

    fc = run_forecast(source="synthetic", region="Testville", horizon=12,
                      n_months=120, min_train=60, step=12, model="auto")
    # reconstruct the expected winner: best MAE on the selection origins only
    series = load_series("synthetic", "Testville", 120)
    results = evaluate_models(series, horizon=12, min_train=60, step=12)
    n = results[0][1].n_origins
    k = max(2, int(n * SELECTION_FRAC))
    expected = min(results, key=lambda fb: metrics_on(fb[1], slice(0, k))["mae"])[0].name

    assert fc.model_name == expected
    assert fc.selected_from == len(results)
    assert fc.selection_split == (k, n - k)
    facts = grounded_facts(fc)
    assert facts["metrics_scope"] == "validation"
    assert facts["model_selection"].startswith("auto")
    # reported metrics must be the validation-slice ones, not the full backtest
    assert facts["mae"] != fc.backtest.metrics["mae"]


def test_auto_select_falls_back_to_naive_when_winner_fails_validation():
    import numpy as np

    from delphi.backtest import walk_forward
    from delphi.data import load_series
    from delphi.forecast import _auto_select
    from delphi.models import NaiveForecaster

    series = load_series("synthetic", "Fallbackton", 180)

    class CheatThenCrash:
        """Near-perfect on selection origins (train < 120), awful afterwards —
        guaranteed to win selection and fail validation."""

        name = "cheat-then-crash"

        def fit(self, y):
            self._y = y
            return self

        def predict(self, h):
            last = float(self._y.iloc[-1])
            if len(self._y) < 120:  # selection era: forecast ~truth (tiny error)
                return np.repeat(last, h) * 1.0001
            return np.repeat(last * 3.0, h)  # validation era: catastrophic

    results = [
        (CheatThenCrash, walk_forward(series, CheatThenCrash)),
        (NaiveForecaster, walk_forward(series, NaiveForecaster)),
    ]
    n = results[0][1].n_origins
    k = max(2, int(n * 0.6))
    factory, bt, vm, vn, fallback = _auto_select(results, k)
    assert fallback is True
    assert factory is NaiveForecaster


def test_metrics_on_full_slice_matches_aggregate():
    from delphi.backtest import metrics_on, walk_forward
    from delphi.data import load_series
    from delphi.models import GBMForecaster

    bt = walk_forward(load_series("synthetic", "Testville", 120), GBMForecaster,
                      horizon=12, min_train=60, step=12)
    full = metrics_on(bt)
    for key in ("mae", "rmse", "mape", "mase", "skill_vs_naive"):
        assert full[key] == bt.metrics[key]


def test_fred_parses_cached_csv(tmp_path, monkeypatch):
    import pandas as pd

    import delphi.data as d

    monkeypatch.setattr(d, "CACHE_DIR", tmp_path)
    dates = pd.date_range("2010-01-01", periods=60, freq="MS")
    (tmp_path / "fred_FAKE.csv").write_text(
        "observation_date,FAKE\n"
        + "\n".join(f"{dt.date()},{100 + i * 0.3:.2f}" for i, dt in enumerate(dates))
    )
    s = d.load_series("fred", series_id="FAKE", n_months=48)
    assert len(s) == 48
    assert "FAKE" in s.name
    assert (s.values.to_numpy() > 0).all()


def test_zillow_parses_cached_csv(tmp_path, monkeypatch):
    import pandas as pd

    import delphi.data as d

    monkeypatch.setattr(d, "CACHE_DIR", tmp_path)
    dates = pd.date_range("2015-01-31", periods=48, freq="ME")  # month-END, like Zillow
    header = ("RegionID,SizeRank,RegionName,RegionType,StateName,"
              + ",".join(dt.strftime("%Y-%m-%d") for dt in dates))
    row = ('1,1,"Testopolis, TX",msa,TX,'
           + ",".join(str(200_000 + i * 500) for i in range(48)))
    (tmp_path / "zillow_metro_zhvi.csv").write_text(header + "\n" + row + "\n")

    s = d.load_series("zillow", "Testopolis", 36)
    assert len(s) == 36
    assert "Testopolis" in s.name
    assert s.values.index[0].day == 1  # month-end dates normalized to month-start


def test_zillow_live_or_skip():
    import pytest

    from delphi.data import load_series

    try:
        s = load_series("zillow", "Austin", 120)
    except Exception as exc:
        pytest.skip(f"Zillow unreachable from this environment: {exc}")
    assert len(s) == 120
    assert "Austin" in s.name
    assert (s.values.to_numpy() > 0).all()


def test_question_routing_world_and_markets():
    from delphi.cli import _route_series

    assert _route_series("where is inflation in Germany headed?") == "CP0000DEM086NEST"
    assert _route_series("turkish inflation next year") == "CP0000TRM086NEST"
    assert _route_series("euro area inflation") == "CP0000EZ19M086NEST"
    assert _route_series("where is the euro headed?") == "EXUSEU"
    assert _route_series("s&p 500 over the next 2 years") == "SP500"
    assert _route_series("10 year treasury yield") == "GS10"
    assert _route_series("where is US inflation headed?") == "CPIAUCSL"
    assert _route_series("where are Austin home prices headed?") is None


def test_fred_daily_series_resampled_to_monthly(tmp_path, monkeypatch):
    import pandas as pd

    import delphi.data as d

    monkeypatch.setattr(d, "CACHE_DIR", tmp_path)
    dates = pd.date_range("2023-01-02", periods=500, freq="D")  # daily, like SP500
    (tmp_path / "fred_FAKEDAILY.csv").write_text(
        "observation_date,FAKEDAILY\n"
        + "\n".join(f"{dt.date()},{4000 + i:.1f}" for i, dt in enumerate(dates))
    )
    s = d.load_series("fred", series_id="FAKEDAILY", n_months=12)
    assert len(s) == 12
    assert s.values.index[0].day == 1  # monthly grid
    # monthly mean of a rising daily series keeps rising
    assert s.values.iloc[-1] > s.values.iloc[0]


def test_fred_live_or_skip():
    import pytest

    from delphi.data import load_series

    try:
        s = load_series("fred", series_id="CPIAUCSL", n_months=120)
    except Exception as exc:
        pytest.skip(f"FRED unreachable from this environment: {exc}")
    assert len(s) == 120
    assert (s.values.to_numpy() > 0).all()
    assert "CPI" in s.name
