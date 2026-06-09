"""Data loading for Delphi.

The default ``synthetic`` source generates a realistic, autocorrelated home
price series so the whole pipeline runs offline with zero credentials. Real
loaders (Zillow ZHVI, a generic CSV) are provided for when you want live data
— they are never on the default demo path, so a clone always "just works".
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path.home() / ".cache" / "delphi"


@dataclass
class Series:
    """A monthly economic time series plus provenance for grounded reporting."""

    values: pd.Series  # float values indexed by month-start timestamps
    name: str          # human label, e.g. "Austin home value index"
    units: str         # e.g. "USD"
    source: str        # e.g. "synthetic", "Zillow ZHVI"
    freq: str = "MS"   # month-start

    def __len__(self) -> int:
        return len(self.values)

    @property
    def start(self) -> pd.Timestamp:
        return self.values.index[0]

    @property
    def end(self) -> pd.Timestamp:
        return self.values.index[-1]


def _region_seed(region: str) -> int:
    """Stable per-region seed (``hash()`` is salted per process, so use md5)."""
    digest = hashlib.md5((region or "").lower().encode()).hexdigest()
    return int(digest[:8], 16)


def generate_synthetic_housing(
    region: str = "Sample City",
    n_months: int = 180,
    end: str | None = None,
    seed: int | None = None,
) -> Series:
    """Generate a realistic monthly home-price index.

    Housing returns are *persistent* (positive autocorrelation) and mildly
    seasonal, so a momentum-aware model can beat a random walk — exactly the
    edge Delphi is built to measure. Prices are built from an AR(1) log-return
    process with drift and seasonality, then exponentiated to levels.
    """
    rng = np.random.default_rng(_region_seed(region) if seed is None else seed)
    end_ts = (
        pd.Timestamp(end)
        if end
        else pd.Timestamp.today().normalize().replace(day=1)
    )
    idx = pd.date_range(end=end_ts, periods=n_months, freq="MS")

    drift = 0.0042 + rng.normal(0, 0.0010)          # ~5%/yr trend, varies by region
    phi = 0.62                                       # return persistence (momentum)
    sigma = 0.0040                                   # monthly shock size
    seasonal = 0.0045 * np.sin(2 * np.pi * (idx.month - 3) / 12)  # spring strength

    r = np.zeros(n_months)
    r[0] = drift
    eps = rng.normal(0, sigma, n_months)
    for t in range(1, n_months):
        r[t] = drift + phi * (r[t - 1] - drift) + seasonal[t] + eps[t]

    start_price = 150_000 + rng.uniform(0, 250_000)
    values = pd.Series(np.exp(np.log(start_price) + np.cumsum(r)), index=idx, name="value")

    return Series(
        values=values,
        name=f"{region} home value index",
        units="USD",
        source="synthetic",
    )


def load_csv(csv_path: str) -> Series:
    """Load a two-column ``date,value`` CSV into a monthly :class:`Series`."""
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least two columns: date, value")
    date_col, value_col = df.columns[:2]
    s = (
        pd.Series(df[value_col].to_numpy(dtype=float),
                  index=pd.to_datetime(df[date_col]))
        .sort_index()
        .asfreq("MS")
        .interpolate()
    )
    return Series(values=s, name=Path(csv_path).stem, units="", source=f"csv:{csv_path}")


def fetch_zillow(region_query: str, cache: bool = True) -> Series:
    """Download Zillow's metro ZHVI (all homes, smoothed & seasonally adjusted).

    Public CSV — no API key, but requires network and ``requests``. Kept off
    the default path so the synthetic source remains the zero-config default.
    Matching is a case-insensitive substring against Zillow's ``RegionName``.
    """
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pip install 'delphi[realdata]' to use --source zillow") from exc

    url = (
        "https://files.zillowstatic.com/research/public_csvs/zhvi/"
        "Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "zillow_metro_zhvi.csv"
    if cache and cache_path.exists():
        raw = pd.read_csv(cache_path)
    else:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)
        raw = pd.read_csv(cache_path)

    meta_cols = [c for c in raw.columns if not c[:4].isdigit()]
    matches = raw[raw["RegionName"].str.contains(region_query, case=False, na=False)]
    if matches.empty:
        raise ValueError(f"no Zillow metro matched {region_query!r}")
    row = matches.iloc[0]
    date_cols = [c for c in raw.columns if c not in meta_cols]
    s = (
        pd.Series(row[date_cols].to_numpy(dtype=float),
                  index=pd.to_datetime(date_cols))
        .dropna()
        .sort_index()
        .asfreq("MS")
        .interpolate()
    )
    return Series(values=s, name=f"{row['RegionName']} home value (ZHVI)",
                  units="USD", source="Zillow ZHVI")


def load_series(
    source: str = "synthetic",
    region: str = "Sample City",
    n_months: int = 180,
    csv_path: str | None = None,
) -> Series:
    """Dispatch to a data source. ``synthetic`` is the zero-config default."""
    if source == "synthetic":
        return generate_synthetic_housing(region=region, n_months=n_months)
    if source == "zillow":
        return fetch_zillow(region)
    if source == "csv":
        if not csv_path:
            raise ValueError("--source csv requires --csv PATH")
        return load_csv(csv_path)
    raise ValueError(f"unknown source: {source!r}")
