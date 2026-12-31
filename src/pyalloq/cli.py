"""Lightweight command-line interface for PyAlloq quickstarts and demos."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from pyalloq import __version__
from pyalloq.datasets import load_sample_etfs
from pyalloq.presets import list_strategies
from pyalloq.quick import backtest, compare, load_yahoo


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyalloq",
        description="PyAlloq CLI — explore strategies, run offline demos, and backtest tickers.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"pyalloq {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list",
        help="List built-in strategy presets with plain-English guidance.",
    )
    list_parser.add_argument(
        "--level",
        choices=("beginner", "intermediate", "advanced"),
        default=None,
        help="Filter strategies by complexity level.",
    )

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run an offline multi-strategy comparison on simulated sample ETFs and save an HTML report.",
    )
    demo_parser.add_argument(
        "--output",
        default="pyalloq_demo_report.html",
        help="Output path for the interactive HTML tear sheet (default: pyalloq_demo_report.html).",
    )
    demo_parser.add_argument(
        "--rebalance",
        default="ME",
        help="Rebalance frequency (default: ME).",
    )
    demo_parser.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML report in your default browser.",
    )

    bt_parser = subparsers.add_parser(
        "backtest",
        help="Run a walk-forward backtest on tickers (Yahoo Finance) or --sample ETFs.",
    )
    bt_parser.add_argument(
        "tickers",
        nargs="*",
        help="Ticker symbols to fetch from Yahoo Finance (e.g. SPY QQQ TLT GLD).",
    )
    bt_parser.add_argument(
        "--sample",
        action="store_true",
        help="Use the built-in offline simulated 6-ETF sample dataset instead of downloading.",
    )
    bt_parser.add_argument(
        "--strategy",
        default="risk_parity",
        help="Strategy preset name (see `pyalloq list`; default: risk_parity).",
    )
    bt_parser.add_argument(
        "--start",
        default="2020-01-01",
        help="Start date YYYY-MM-DD (default: 2020-01-01).",
    )
    bt_parser.add_argument(
        "--end",
        default=None,
        help="End date YYYY-MM-DD (default: today).",
    )
    bt_parser.add_argument(
        "--rebalance",
        default="ME",
        help="Rebalance frequency (default: ME).",
    )
    bt_parser.add_argument(
        "--cost-bps",
        type=float,
        default=10.0,
        help="One-way transaction cost in basis points (default: 10.0).",
    )
    bt_parser.add_argument(
        "--output",
        default=None,
        help="Optional output path to save an interactive HTML tear sheet.",
    )
    return parser


def _handle_list(level: str | None) -> int:
    df = list_strategies(level=level)  # type: ignore[arg-type]
    print(df.to_string(index=False))
    return 0


def _handle_demo(output: str, rebalance: str, open_browser: bool) -> int:
    data = load_sample_etfs()
    comparison = compare(
        data,
        strategies=["equal_weight", "risk_parity", "hrp", "min_vol", "random"],
        rebalance=rebalance,
    )
    print("PyAlloq Offline ETF Demo (simulated prices: SPY, QQQ, TLT, GLD, EFA, VNQ)")
    print("=" * 64)
    print(comparison.summary().round(4).to_string())

    print("\n1-Year Forward Monte Carlo Simulation:")
    print(comparison.simulation_summary().round(4).to_string())

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_html(
        path=out_path,
        title="PyAlloq Demo Report (Simulated Sample ETFs — Not Real Market Data)",
    )
    print(f"\nSaved interactive comparison report to: {out_path.resolve()}")
    if open_browser:
        webbrowser.open(out_path.resolve().as_uri())
    return 0


def _handle_backtest(args: argparse.Namespace) -> int:
    if args.sample:
        data = load_sample_etfs()
    elif args.tickers:
        end_val = (
            args.end
            if args.end is not None
            else dt.datetime.now(tz=dt.UTC).date().isoformat()
        )
        data = load_yahoo(args.tickers, start=args.start, end=end_val)
    else:
        print(
            "Error: provide one or more tickers (e.g. `pyalloq backtest SPY TLT GLD`) "
            "or pass `--sample` for the built-in offline dataset.",
            file=sys.stderr,
        )
        return 2

    res = backtest(
        data,
        strategy=args.strategy,
        rebalance=args.rebalance,
        cost_bps=args.cost_bps,
    )
    print(f"Strategy: {args.strategy} | Assets: {', '.join(data.assets)}")
    print("=" * 64)
    print(res.summary().round(4).to_string())

    if res.target_weights is not None and not res.target_weights.empty:
        valid_tw = res.target_weights.dropna(how="all")
        latest_w = (
            valid_tw.iloc[-1]
            if len(valid_tw) > 0
            else res.weights.dropna(how="all").iloc[-1]
        )
    else:
        latest_w = res.weights.dropna(how="all").iloc[-1]
    print("\nLatest Target Weights:")
    print((latest_w * 100.0).round(2).astype(str).add("%").to_string())

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res.to_html(path=out_path)
        print(f"\nSaved interactive tear sheet to: {out_path.resolve()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``pyalloq`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "list":
        return _handle_list(args.level)
    if args.command == "demo":
        return _handle_demo(args.output, args.rebalance, args.open)
    if args.command == "backtest":
        return _handle_backtest(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
