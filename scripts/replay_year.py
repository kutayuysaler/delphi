"""Replay one real year: what would Delphi have said, and what happened?

Cuts every city's history at ``--cut``, lets Delphi forecast the next 12
months from that point only, then compares its answer with the real prices.

    python scripts/replay_year.py                         # 20 big US cities
    python scripts/replay_year.py "New York, NY" --cut 2024-04-01

Zillow revises its history a little every month, so a fresh download can move
a result by a fraction of a percent.
"""
from __future__ import annotations

import argparse
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from delphi.data import fetch_zillow
from delphi.forecast import run_forecast

CITIES = [
    "New York, NY", "Los Angeles, CA", "Chicago, IL", "Dallas, TX", "Houston, TX",
    "Washington, DC", "Philadelphia, PA", "Miami, FL", "Atlanta, GA", "Boston, MA",
    "Phoenix, AZ", "San Francisco, CA", "Riverside, CA", "Detroit, MI", "Seattle, WA",
    "Minneapolis, MN", "San Diego, CA", "Tampa, FL", "Denver, CO", "Baltimore, MD",
]
HORIZON = 12


def replay(city: str, cut: str) -> dict:
    warnings.filterwarnings("ignore")
    prices = fetch_zillow(city).values
    end = pd.Timestamp(cut)
    target = end + pd.DateOffset(months=HORIZON)
    if target not in prices.index:
        raise SystemExit(f"{city}: no real price for {target:%B %Y} yet, choose an earlier --cut")

    with tempfile.TemporaryDirectory() as tmp:  # Delphi only ever sees this file
        path = Path(tmp) / "known.csv"
        prices[:end].rename_axis("date").rename("value").to_csv(path)
        fc = run_forecast(source="csv", csv_path=str(path), horizon=HORIZON)

    real, last = float(prices[target]), float(prices[end])
    guess, low, high = float(fc.point[-1]), float(fc.lower[-1]), float(fc.upper[-1])
    return dict(
        city=city, real=real, low=low, high=high, refused=fc.fallback_to_naive,
        inside=low <= real <= high,
        miss=abs(guess - real) / real * 100, naive=abs(last - real) / real * 100,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cities", nargs="*", default=CITIES)
    ap.add_argument("--cut", default="2025-04-01", help="last month Delphi may see (YYYY-MM-01)")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    fetch_zillow(args.cities[0])  # download once, before the workers start
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(partial(replay, cut=args.cut), args.cities))

    print(f"{'city':18}{'real price':>12}  {'Delphi range':>21}  {'Delphi off':>11}{'no change off':>15}")
    for r in rows:
        off = "no forecast" if r["refused"] else f"{r['miss']:.1f}%"
        span = f"{r['low']:,.0f} - {r['high']:,.0f}"
        print(f"{r['city']:18}{r['real']:>12,.0f}  {span:>21}{'' if r['inside'] else ' !':2}{off:>11}{r['naive']:>14.1f}%")

    spoke = [r for r in rows if not r["refused"]]
    closer = sum(r["miss"] < r["naive"] for r in spoke)
    print(f"\nreal price inside the 80% range : {sum(r['inside'] for r in rows)} of {len(rows)}")
    print(f"closer than 'nothing changes'   : {closer}")
    print(f"farther than 'nothing changes'  : {len(spoke) - closer}")
    print(f"refused to name a price         : {len(rows) - len(spoke)}")


if __name__ == "__main__":
    main()
