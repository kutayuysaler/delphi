"""Delphi CLI: turn a question into a backtested, grounded forecast.

    delphi forecast "where are Austin home prices headed over the next 12 months?"
    delphi forecast "where is US inflation headed over the next year?"   # FRED CPI
    delphi forecast --region "Denver" --horizon 24 --plot denver.png
    delphi forecast "..." --model gbm             # pin a model (default: auto bake-off)
    delphi forecast "..." --intervals empirical   # asymmetric signed-error band
    delphi forecast "..." --llm                   # add an LLM narrative
    delphi backtest "Austin housing"              # model leaderboard
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from .data import load_series
from .forecast import run_forecast
from .models import MODEL_REGISTRY
from .report import grounded_facts, render_text

_DEFAULT_REGION = "Sample City"

# Plain-English questions route to verified FRED series (network required).
_COUNTRY_INFLATION = {
    r"euro ?(?:area|zone)": "CP0000EZ19M086NEST",
    r"germany|german": "CP0000DEM086NEST",
    r"france|french": "CP0000FRM086NEST",
    r"italy|italian": "CP0000ITM086NEST",
    r"spain|spanish": "CP0000ESM086NEST",
    r"netherlands|dutch": "CP0000NLM086NEST",
    r"turkey|türkiye|turkish": "CP0000TRM086NEST",
}
_MACRO_ROUTES = [
    # country inflation must outrank the generic US inflation route
    *[
        (rf"(?:inflation|cpi|consumer price|prices).*?(?:{pat})"
         rf"|(?:{pat}).*?(?:inflation|cpi|consumer price|prices)", sid)
        for pat, sid in _COUNTRY_INFLATION.items()
    ],
    (r"\binflation\b|\bcpi\b|consumer price", "CPIAUCSL"),
    (r"\bunemployment\b|\bjobless\b", "UNRATE"),
    (r"fed(?:eral)? funds|policy rate", "FEDFUNDS"),
    # markets
    (r"s ?& ?p ?500|\bsp ?500\b|\bs ?& ?p\b|stock market", "SP500"),
    (r"10[- ]?year|treasury yield|bond yield", "GS10"),
    (r"euro(?:[ -]?dollar)?\b|eur ?/? ?usd", "EXUSEU"),
    (r"\byen\b|\bjpy\b", "EXJPUS"),
    (r"\bpound\b|sterling|\bgbp\b", "EXUSUK"),
    (r"interest rate", "FEDFUNDS"),
]


def _route_series(question: str | None) -> str | None:
    if not question:
        return None
    for pattern, series_id in _MACRO_ROUTES:
        if re.search(pattern, question, re.IGNORECASE):
            return series_id
    return None

_HOUSING_KW = r"(?:home|house|housing|real\s+estate|property|price)"
_PLACE = r"[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+)*"
_NOT_A_PLACE = {"Where", "What", "When", "Will", "How", "Is", "Are", "The", "Home", "House"}


def _parse_region(question: str | None, default: str) -> str:
    if not question:
        return default
    # "... home prices in Austin ...", "... in Salt Lake City over ..."
    m = re.search(rf"\bin ({_PLACE})", question)
    if m and m.group(1) not in _NOT_A_PLACE:
        return m.group(1).strip()
    # "Austin home prices", "Salt Lake City housing", "Denver real estate"
    m = re.search(rf"({_PLACE})\s+{_HOUSING_KW}", question)
    if m and m.group(1) not in _NOT_A_PLACE:
        return m.group(1).strip()
    return default


def _parse_horizon(question: str | None, default: int) -> int:
    if not question:
        return default
    m = re.search(r"(\d+)\s*(month|year)", question, re.IGNORECASE)
    if not m:
        return default
    n = int(m.group(1))
    return n * 12 if m.group(2).lower().startswith("year") else n


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("question", nargs="?", default=None,
                   help="plain-English question (region + horizon are parsed from it)")
    p.add_argument("--region", default=_DEFAULT_REGION)
    p.add_argument("--horizon", type=int, default=None, help="months ahead (default 12)")
    p.add_argument("--source", default="synthetic",
                   choices=["synthetic", "zillow", "csv", "fred"])
    p.add_argument("--csv", default=None, help="path for --source csv (date,value)")
    p.add_argument("--series", default=None,
                   help="FRED series id (e.g. CPIAUCSL, UNRATE); implies --source fred")
    p.add_argument("--level", type=float, default=0.80, help="interval coverage (0-1)")
    p.add_argument("--n-months", type=int, default=180,
                   help="modeling window in months, applied to every source (default 180)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="delphi", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    fp = sub.add_parser("forecast", help="forecast a monthly economic series")
    _add_common_flags(fp)
    fp.add_argument("--model", default="auto", choices=["auto", *MODEL_REGISTRY],
                    help="forecaster (default: auto — walk-forward winner takes the headline)")
    fp.add_argument("--intervals", default="conformal", choices=["conformal", "empirical"],
                    help="band construction from walk-forward log errors "
                         "(default: conformal — finite-sample corrected)")
    fp.add_argument("--plot", default=None, help="write a forecast chart to this PNG path")
    fp.add_argument("--llm", action="store_true",
                    help="add an LLM narrative (needs ANTHROPIC_API_KEY)")
    fp.add_argument("--json", action="store_true", help="print grounded facts as JSON")

    bp = sub.add_parser("backtest", help="rank all models in a walk-forward leaderboard")
    _add_common_flags(bp)

    sub.add_parser("sources", help="list every data source and verified series")

    return p


def _resolve(args) -> tuple[str, str, int, str | None]:
    """Resolve (source, region, horizon, series_id) from flags + question."""
    region = (args.region if args.region != _DEFAULT_REGION
              else _parse_region(args.question, args.region))
    horizon = args.horizon or _parse_horizon(args.question, 12)
    source, series_id = args.source, args.series
    if series_id and source == "synthetic":
        source = "fred"  # --series alone implies the FRED source
    if not series_id and source == "synthetic":
        routed = _route_series(args.question)
        if routed:
            source, series_id = "fred", routed
    return source, region, horizon, series_id


def _cmd_forecast(args) -> int:
    source, region, horizon, series_id = _resolve(args)
    if args.model == "auto":
        print("backtesting candidate models (walk-forward bake-off)...", file=sys.stderr)
    fc = run_forecast(source=source, region=region, horizon=horizon,
                      level=args.level, n_months=args.n_months, csv_path=args.csv,
                      intervals=args.intervals, model=args.model, series_id=series_id)
    facts = grounded_facts(fc, question=args.question)

    if args.json:
        print(json.dumps(facts, indent=2))
    else:
        use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        print(render_text(facts, color=bool(use_color)))

    if args.llm:
        from .agent.llm import narrate
        try:
            print("\n--- narrative ---\n" + narrate(facts))
        except Exception as exc:  # keep the deterministic report even if the LLM is unavailable
            print(f"\n[llm narrative unavailable: {exc}]", file=sys.stderr)

    if args.plot:
        from .viz import plot_forecast
        plot_forecast(fc, args.plot)
        print(f"\nchart saved -> {args.plot}")

    return 0


def _cmd_backtest(args) -> int:
    from .leaderboard import render_leaderboard, run_leaderboard

    source, region, horizon, series_id = _resolve(args)
    series = load_series(source, region, args.n_months, args.csv, series_id)
    rows = run_leaderboard(series, horizon=horizon, level=args.level)
    print(render_leaderboard(rows, series, horizon, args.level))
    return 0


def _cmd_sources() -> int:
    from .data import FRED_CATALOG

    print("DATA SOURCES (all keyless; FRED series verified live before shipping)\n")
    print("  --source zillow            ~900 US metros, monthly since 2000 (real)")
    print("                             e.g. --region 'Austin, TX' / 'New York' / 'Miami'")
    print("  --source fred --series ID  any monthly/daily FRED series; verified catalog:")
    for sid, (name, units) in FRED_CATALOG.items():
        print(f"      {sid:<20} {name}" + (f"  [{units}]" if units else ""))
    print("  --source csv --csv PATH    your own monthly date,value series (real, yours)")
    print("  --source synthetic         offline demo generator, seeded by --region\n")
    print("Plain-English questions route automatically, e.g.:")
    print('  delphi forecast "inflation in Germany over the next year"')
    print('  delphi forecast "where is the S&P 500 headed?"')
    print('  delphi forecast "where are Miami home prices headed?" --source zillow')
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "forecast":
        return _cmd_forecast(args)
    if args.cmd == "backtest":
        return _cmd_backtest(args)
    if args.cmd == "sources":
        return _cmd_sources()
    build_parser().print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
