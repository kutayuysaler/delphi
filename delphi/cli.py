"""Delphi CLI: turn a question into a backtested, grounded forecast.

    delphi forecast "where are Austin home prices headed over the next 12 months?"
    delphi forecast --region "Denver" --horizon 24 --plot denver.png
    delphi forecast "..." --intervals empirical   # asymmetric signed-error band
    delphi forecast "..." --llm                   # add an LLM narrative
    delphi backtest "Austin housing"              # model leaderboard
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from .data import load_series
from .forecast import run_forecast
from .report import grounded_facts, render_text

_DEFAULT_REGION = "Sample City"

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
    p.add_argument("--source", default="synthetic", choices=["synthetic", "zillow", "csv"])
    p.add_argument("--csv", default=None, help="path for --source csv (date,value)")
    p.add_argument("--level", type=float, default=0.80, help="interval coverage (0-1)")
    p.add_argument("--n-months", type=int, default=180, help="synthetic history length")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="delphi", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    fp = sub.add_parser("forecast", help="forecast a monthly economic series")
    _add_common_flags(fp)
    fp.add_argument("--intervals", default="conformal", choices=["conformal", "empirical"],
                    help="band construction from walk-forward log errors "
                         "(default: conformal — finite-sample corrected)")
    fp.add_argument("--plot", default=None, help="write a forecast chart to this PNG path")
    fp.add_argument("--llm", action="store_true",
                    help="add an LLM narrative (needs ANTHROPIC_API_KEY)")
    fp.add_argument("--json", action="store_true", help="print grounded facts as JSON")

    bp = sub.add_parser("backtest", help="rank all models in a walk-forward leaderboard")
    _add_common_flags(bp)

    return p


def _resolve(args) -> tuple[str, int]:
    region = (args.region if args.region != _DEFAULT_REGION
              else _parse_region(args.question, args.region))
    horizon = args.horizon or _parse_horizon(args.question, 12)
    return region, horizon


def _cmd_forecast(args) -> int:
    region, horizon = _resolve(args)
    fc = run_forecast(source=args.source, region=region, horizon=horizon,
                      level=args.level, n_months=args.n_months, csv_path=args.csv,
                      intervals=args.intervals)
    facts = grounded_facts(fc, question=args.question)

    if args.json:
        print(json.dumps(facts, indent=2))
    else:
        print(render_text(facts))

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

    region, horizon = _resolve(args)
    series = load_series(args.source, region, args.n_months, args.csv)
    rows = run_leaderboard(series, horizon=horizon, level=args.level)
    print(render_leaderboard(rows, series, horizon, args.level))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "forecast":
        return _cmd_forecast(args)
    if args.cmd == "backtest":
        return _cmd_backtest(args)
    build_parser().print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
