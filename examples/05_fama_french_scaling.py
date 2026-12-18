"""Example 5: Fama-French 10 -> 30 -> 49 Industry Portfolios scaling & factor attribution.

Demonstrates how estimation error grows as asset count N increases (DeMiguel et al., 2009)
and tests whether portfolio performance is true alpha or Fama-French 5-factor exposure.

Usage:
    uv run python examples/05_fama_french_scaling.py                         # live daily fetch (cached)
    uv run python examples/05_fama_french_scaling.py --freq monthly          # canonical DeMiguel et al. monthly setup
    uv run python examples/05_fama_french_scaling.py --offline               # deterministic synthetic fallback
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
    freq: Literal["daily", "monthly"] = "daily",
    seed: int = 42,
) -> MarketData:
    """Offline fallback generating a correlated factor + idiosyncratic industry panel."""
    rng = np.random.default_rng(seed + n_industries)
    if freq == "monthly":
        n_periods = 240
        dates = pd.date_range("2004-01-31", periods=n_periods, freq="ME")
        ann = 12.0
        mkt_mean, mkt_sd = 0.008, 0.042
        fac_mean, fac_sd = 0.002, 0.022
        idio_sd = 0.032
    else:
        n_periods = 756
        dates = pd.bdate_range("2018-01-02", periods=n_periods)
        ann = 252.0
        mkt_mean, mkt_sd = 0.0006, 0.008
        fac_mean, fac_sd = 0.0001, 0.0035
        idio_sd = 0.007

    ff5 = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(mkt_mean, mkt_sd, size=n_periods),
            "SMB": rng.normal(fac_mean, fac_sd, size=n_periods),
            "HML": rng.normal(fac_mean, fac_sd, size=n_periods),
            "RMW": rng.normal(fac_mean, fac_sd * 0.85, size=n_periods),
            "CMA": rng.normal(fac_mean, fac_sd * 0.85, size=n_periods),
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
    idio = rng.normal(0.0, idio_sd, size=(n_periods, n_industries))
    rets = ff5.to_numpy() @ betas.T + idio + (rf_annual.to_numpy()[:, None] / ann)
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
    freq: Literal["daily", "monthly"],
    offline: bool,
    start: str,
) -> MarketData:
    if offline:
        return _make_synthetic_industry_panel(n_industries, freq=freq)
    try:
        return pq.load_fama_french_industries(
            n_industries=n_industries,
            freq=freq,
            weighting="value",
            start=start,
            factors="ff5",
        )
    except RuntimeError as exc:
        print(f"[Offline fallback for {n_industries} industries: {exc}]")
        return _make_synthetic_industry_panel(n_industries, freq=freq)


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
        "--freq",
        choices=("daily", "monthly"),
        default="daily",
        help="Return cadence to benchmark ('daily' or 'monthly').",
    )
    parser.add_argument(
        "--start",
        default="2010-01-01",
        help="Start date YYYY-MM-DD when fetching live Kenneth French data.",
    )
    args = parser.parse_args()
    freq: Literal["daily", "monthly"] = args.freq
    lookback = 120 if freq == "monthly" else 252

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
        data = _load_panel(n_ind, freq=freq, offline=args.offline, start=args.start)
        report = pq.compare(
            data,
            strategies=strategies,
            rebalance="ME",
            lookback=lookback,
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
