"""Forecasting models: naive baselines and a gradient-boosted momentum model.

Every forecaster shares one interface::

    f.fit(y) -> self
    f.predict(h) -> np.ndarray of length h   # point forecast of the *level*

Targets are modeled in log-return space (stationary) and reconstructed to
levels — standard practice for price series, and what lets the tree model
learn the autocorrelation a random walk ignores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


def log_returns(level: pd.Series) -> pd.Series:
    return np.log(level).diff().dropna()


class NaiveForecaster:
    """Random walk: tomorrow equals today. The baseline everything must beat."""

    name = "naive (random walk)"

    def fit(self, y: pd.Series) -> "NaiveForecaster":
        self._last = float(y.iloc[-1])
        return self

    def predict(self, h: int) -> np.ndarray:
        return np.repeat(self._last, h)


class DriftForecaster:
    """Random walk + drift (Hyndman's drift method) in log space."""

    name = "drift (random walk + drift)"

    def fit(self, y: pd.Series) -> "DriftForecaster":
        ly = np.log(y.to_numpy(dtype=float))
        self._last = ly[-1]
        self._slope = (ly[-1] - ly[0]) / (len(ly) - 1)
        return self

    def predict(self, h: int) -> np.ndarray:
        steps = np.arange(1, h + 1)
        return np.exp(self._last + self._slope * steps)


class SeasonalNaiveForecaster:
    """Repeat the value from 12 months ago. The seasonality-aware baseline."""

    name = "seasonal naive"

    def fit(self, y: pd.Series) -> "SeasonalNaiveForecaster":
        self._hist = list(y.to_numpy(dtype=float))
        return self

    def predict(self, h: int) -> np.ndarray:
        hist = list(self._hist)
        out = []
        for _ in range(h):
            out.append(hist[-12] if len(hist) >= 12 else hist[-1])
            hist.append(out[-1])
        return np.asarray(out)


class SARIMAXForecaster:
    """Classical econometric benchmark: SARIMAX(1,1,1)x(0,1,1,12) on log levels.

    Differencing handles the trend, the seasonal MA term the annual cycle.
    Imported lazily so the rest of the package works without statsmodels.
    """

    name = "SARIMAX(1,1,1)x(0,1,1,12)"

    def fit(self, y: pd.Series) -> "SARIMAXForecaster":
        import warnings

        from statsmodels.tsa.statespace.sarimax import SARIMAX

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._res = SARIMAX(
                np.log(y.to_numpy(dtype=float)),
                order=(1, 1, 1),
                seasonal_order=(0, 1, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
        return self

    def predict(self, h: int) -> np.ndarray:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.exp(np.asarray(self._res.forecast(h)))


class GBMForecaster:
    """Gradient-boosted trees on lagged log-returns, rolled forward recursively."""

    name = "gradient-boosted momentum"

    def __init__(
        self,
        lags: tuple[int, ...] = (1, 2, 3, 6, 12),
        n_estimators: int = 200,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        random_state: int = 0,
    ):
        self.lags = lags
        self.model = GradientBoostingRegressor(
            loss="squared_error",
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.9,
            random_state=random_state,
        )

    def _features(self, r: pd.Series) -> pd.DataFrame:
        df = pd.DataFrame(index=r.index)
        for lag in self.lags:
            df[f"lag_{lag}"] = r.shift(lag)
        df["roll3"] = r.shift(1).rolling(3).mean()
        df["roll6"] = r.shift(1).rolling(6).mean()
        df["roll12"] = r.shift(1).rolling(12).mean()
        df["vol6"] = r.shift(1).rolling(6).std()
        month = r.index.month
        df["sin"] = np.sin(2 * np.pi * month / 12)
        df["cos"] = np.cos(2 * np.pi * month / 12)
        return df

    def fit(self, y: pd.Series) -> "GBMForecaster":
        self._y = y.copy()
        r = log_returns(y)
        feats = self._features(r)
        self._cols = feats.columns.tolist()
        data = feats.assign(target=r).dropna()
        self.model.fit(data[self._cols].to_numpy(), data["target"].to_numpy())
        return self

    def predict(self, h: int) -> np.ndarray:
        r = log_returns(self._y).copy()
        level = float(self._y.iloc[-1])
        out = []
        for _ in range(h):
            next_idx = r.index[-1] + pd.offsets.MonthBegin(1)
            r_ext = pd.concat([r, pd.Series([np.nan], index=[next_idx])])
            x = np.nan_to_num(self._features(r_ext).iloc[[-1]][self._cols].to_numpy(), nan=0.0)
            r_hat = float(self.model.predict(x)[0])
            r_ext.iloc[-1] = r_hat
            r = r_ext
            level *= float(np.exp(r_hat))
            out.append(level)
        return np.asarray(out)


# CLI-facing names for every forecaster (``--model`` flag; "auto" selects the
# walk-forward winner — see delphi.forecast.run_forecast).
MODEL_REGISTRY = {
    "gbm": GBMForecaster,
    "sarimax": SARIMAXForecaster,
    "drift": DriftForecaster,
    "seasonal-naive": SeasonalNaiveForecaster,
    "naive": NaiveForecaster,
}
