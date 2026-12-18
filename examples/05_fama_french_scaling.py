"""Example 5: Fama-French 10 -> 30 -> 49 Industry Portfolios scaling & factor attribution.

Demonstrates how estimation error grows as asset count N increases (DeMiguel et al., 2009)
and tests whether portfolio performance is true alpha or Fama-French 5-factor exposure.

Usage:
    uv run python examples/05_fama_french_scaling.py            # live fetch (cached locally)
    uv run python examples/05_fama_french_scaling.py --offline  # deterministic synthetic fallback
"""

from __future__ import annotations

import argparse
from typing import Literal

import numpy as np
import pandas as pd

import pyalloq as pq
from pyalloq import (
    JamesSteinReturnEstimator,
    LedoitWolfShrinkage,
    MarketData,
    MarkowitzAllocator,
    ObjectiveFunction,
    StrategyPipeline,
)


def _make_synthetic_industry_panel(
    n_industries: int,
    *,
    n_days: int = 756,
    seed: int = 42,
) -> MarketData:
    """Offline fallback generating a correlated factor + idiosyncratic industry panel."""
    rng = np.random.default_rng(seed + n_industries)
    dates = pd.bdate_range("2018-01-02", periods=n_days)

    ff5 = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.0006, 0.008, size=n_days),
            "SMB": rng.normal(0.0001, 0.004, size=n_days),
            "HML": rng.normal(0.0001, 0.004, size=n_days),
            "RMW": rng.normal(0.00015, 0.003, size=n_days),
            "CMA": rng.normal(0.0001, 0.003, size=n_days),
        },
        index=dates,
    )
    rf_annual = pd.Series(0.02, index=dates, dtype=float)

    betas = np.column_stack(
        [
            rng.uniform(0.75, 1.35, size=n_industries),
            rng.normal(0.0, 0.35, size=n_industries),
            rng.normal(0.0, 0.35, size=n_industries),
            rng.normal(0.0, 0.25, size=n_industries),
            rng.normal(0.0, 0.25, size=n_industries),
        ]
    )
    idio = rng.normal(0.0, 0.007, size=(n_days, n_industries))
    rets = ff5.to_numpy() @ betas.T + idio + (rf_annual.to_numpy()[:, None] / 252.0)
    rets[0, :] = 0.0
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=[f"Ind_{i + 1:02d}" for i in range(n_industries)],
    )
    return MarketData(
        prices=prices,
        features={"ff5_factors": ff5},
        risk_free_rate=rf_annual,
    )


def _load_panel(
    n_industries: Literal[10, 30, 49],
    *,
    offline: bool,
    start: str,
) -> MarketData:
    if offline:
        return _make_synthetic_industry_panel(n_industries)
    try:
        return pq.load_fama_french_industries(
            n_industries=n_industries,
            freq="daily",
            weighting="value",
            start=start,
            factors="ff5",
        )
    except RuntimeError as exc:
        print(f"[Offline fallback for {n_industries} industries: {exc}]")
        return _make_synthetic_industry_panel(n_industries)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark PyAlloq allocators across 10, 30, and 49 Industry Portfolios."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic synthetic data instead of fetching from Kenneth French.",
    )
    parser.add_argument(
        "--start",
        default="2010-01-01",
        help="Start date YYYY-MM-DD when fetching live Kenneth French data.",
    )
    args = parser.parse_args()

    mean_variance = StrategyPipeline(
        allocator=MarkowitzAllocator(objective=ObjectiveFunction.MAX_RETURN),
        returns_estimator=JamesSteinReturnEstimator(),
        cov_estimator=LedoitWolfShrinkage(),
    )
    strategies: dict[str, str | StrategyPipeline] = {
        "equal_weight": "equal_weight",
        "risk_parity": "risk_parity",
        "hrp": "hrp",
        "min_vol": "min_vol",
        "mean_variance": mean_variance,
    }
    cols = [
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "maximum_drawdown",
        "factor_alpha",
        "factor_r_squared",
    ]

    last_report = None
    for n_ind in (10, 30, 49):
        data = _load_panel(n_ind, offline=args.offline, start=args.start)
        report = pq.compare(
            data,
            strategies=strategies,
            rebalance="ME",
            cost_bps=10.0,
        )
        last_report = report
        print(f"\n=== {n_ind} Industry Portfolios ({len(data.assets)} assets) ===")
        print(report.summary()[cols].round(4).to_string())

    if last_report is not None:
        print("\n=== 49-Industry HRP Fama-French 5-Factor Exposures (HAC t-stats) ===")
        print(last_report.factor_exposures("hrp").round(4).to_string())


if __name__ == "__main__":
    main()
