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


ZHVI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zhvi/"
    "Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
)


def fetch_zillow(region_query: str, cache: bool = True, timeout: int = 60) -> Series:
    """Real US metro home values from Zillow's public ZHVI file (~900 metros,
    monthly since 2000). Keyless, stdlib-only, cached (~4 MB download once).

    Matching is a case-insensitive substring against Zillow's ``RegionName``
    (e.g. "Austin" -> "Austin, TX"); Zillow pre-sorts by metro size, so the
    first match is the biggest. Zillow's dates are month-END — they are
    normalized to the month-start grid the rest of Delphi uses.
    """
    import urllib.request

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / "zillow_metro_zhvi.csv"
    if not (cache and path.exists()):
        req = urllib.request.Request(ZHVI_URL, headers={"User-Agent": "delphi-forecast/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            path.write_bytes(resp.read())

    raw = pd.read_csv(path)
    matches = raw[raw["RegionName"].str.contains(region_query, case=False, na=False)]
    if matches.empty:
        raise ValueError(
            f"no Zillow metro matched {region_query!r} — Zillow covers US metros "
            "only (try 'Austin, TX'). For other cities, use the synthetic demo "
            "or bring your own data with --source csv."
        )
    row = matches.iloc[0]
    date_cols = [c for c in raw.columns if c[:4].isdigit()]
    idx = pd.to_datetime(date_cols).to_period("M").to_timestamp()  # month-end -> MS grid
    s = (
        pd.Series(row[date_cols].to_numpy(dtype=float), index=idx)
        .dropna()
        .sort_index()
        .asfreq("MS")
        .interpolate()
    )
    return Series(values=s, name=f"{row['RegionName']} home value (ZHVI)",
                  units="USD", source="Zillow ZHVI")


# Every entry below was verified live against FRED before shipping — only
# series that fetch keylessly and are current make the catalog.
FRED_CATALOG = {
    # US macro
    "CPIAUCSL": ("US Consumer Price Index (CPIAUCSL)", "index 1982-84=100"),
    "UNRATE": ("US unemployment rate (UNRATE)", "%"),
    "FEDFUNDS": ("Effective federal funds rate (FEDFUNDS)", "%"),
    # world inflation — Eurostat HICP, monthly, via FRED
    "CP0000EZ19M086NEST": ("Euro area inflation (HICP)", "index 2015=100"),
    "CP0000DEM086NEST": ("Germany inflation (HICP)", "index 2015=100"),
    "CP0000FRM086NEST": ("France inflation (HICP)", "index 2015=100"),
    "CP0000ITM086NEST": ("Italy inflation (HICP)", "index 2015=100"),
    "CP0000ESM086NEST": ("Spain inflation (HICP)", "index 2015=100"),
    "CP0000NLM086NEST": ("Netherlands inflation (HICP)", "index 2015=100"),
    "CP0000TRM086NEST": ("Türkiye inflation (HICP)", "index 2015=100"),
    # markets — monthly (or daily averaged to monthly by the loader)
    "SP500": ("S&P 500 index", "points"),
    "EXUSEU": ("US Dollar per Euro (EXUSEU)", "USD"),
    "EXJPUS": ("Japanese Yen per US Dollar (EXJPUS)", "JPY"),
    "EXUSUK": ("US Dollar per British Pound (EXUSUK)", "USD"),
    "GS10": ("US 10-year Treasury yield (GS10)", "%"),
}


def fetch_fred(series_id: str, cache: bool = True, timeout: int = 30) -> Series:
    """Download a monthly series from FRED's keyless CSV endpoint (cached).

    Stdlib-only (urllib), no API key. Network-dependent, so it is never on the
    default demo path. Values arrive as monthly observations dated the first
    of the month; "." markers (missing) are dropped, small gaps interpolated.
    """
    import urllib.request

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"fred_{series_id}.csv"
    if not (cache and path.exists()):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "delphi-forecast/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
        if b"," not in payload.split(b"\n", 1)[0]:
            raise ValueError(f"unexpected FRED response for {series_id!r}")
        path.write_bytes(payload)

    df = pd.read_csv(path)
    date_col, val_col = df.columns[0], df.columns[1]
    s = (
        pd.Series(pd.to_numeric(df[val_col], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df[date_col]))
        .dropna()
        .sort_index()
    )
    if len(s) > 2 and s.index.to_series().diff().median() <= pd.Timedelta(days=4):
        # daily series (FX, yields, S&P 500) -> monthly averages, the standard
        # convention; drop the partial current month so the last point is real
        s = s.resample("MS").mean()
        if len(s) and s.index[-1].to_period("M") == pd.Timestamp.today().to_period("M"):
            s = s.iloc[:-1]
    else:
        s = s.asfreq("MS")
    if s.isna().mean() > 0.34:
        raise ValueError(
            f"{series_id} does not look monthly or daily; Delphi supports "
            "monthly FRED series (e.g. CPIAUCSL) and daily ones it can "
            "average to monthly (e.g. SP500, DEXUSEU)"
        )
    s = s.interpolate()
    name, units = FRED_CATALOG.get(series_id, (f"FRED {series_id}", ""))
    return Series(values=s, name=name, units=units, source=f"FRED ({series_id})")


def load_series(
    source: str = "synthetic",
    region: str = "Sample City",
    n_months: int = 180,
    csv_path: str | None = None,
    series_id: str | None = None,
) -> Series:
    """Dispatch to a data source. ``synthetic`` is the zero-config default.

    ``n_months`` is the modeling window for every source — long histories
    (FRED CPI goes back to 1947) are truncated to the most recent window so
    runtime stays predictable and the model fits the modern regime.
    """
    if source == "synthetic":
        s = generate_synthetic_housing(region=region, n_months=n_months)
    elif source == "zillow":
        s = fetch_zillow(region)
    elif source == "csv":
        if not csv_path:
            raise ValueError("--source csv requires --csv PATH")
        s = load_csv(csv_path)
    elif source == "fred":
        if not series_id:
            raise ValueError("--source fred requires --series ID (e.g. CPIAUCSL)")
        s = fetch_fred(series_id)
    else:
        raise ValueError(f"unknown source: {source!r}")

    if n_months and len(s.values) > n_months:
        s = Series(values=s.values.tail(n_months).copy(), name=s.name,
                   units=s.units, source=s.source, freq=s.freq)
    return s
