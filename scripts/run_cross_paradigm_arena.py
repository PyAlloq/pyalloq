"""Unified Cross-Paradigm BenchmarkArena: Classical vs Orthogonal Paradigms."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_backtest import (
    ArenaEntry,
    BenchmarkArena,
    FlatBpsCostModel,
    RollingWindowSplitter,
)
from pyalloq_core import MarketData, StrategyPipeline

from pyalloq import (
    DiversityWeightedAllocator,
    EqualWeightAllocator,
    FractionalKellyAllocator,
    GarleanuPedersenAllocator,
    IRMRegularizedAllocator,
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    OLPSAllocator,
    RiskParityAllocator,
    SignaturePortfolioAllocator,
    WassersteinDROAllocator,
)


def build_synthetic_multi_regime_market(n_days: int = 360) -> MarketData:
    """Create a deterministic 5-asset, 2-regime market with PiT market caps."""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    assets = ["TECH", "HEALTH", "ENERGY", "STAPLES", "GOLD"]

    half = n_days // 2
    # Regime 0: Growth/Tech bull; Regime 1: Inflation/Commodities rotation
    mu0 = np.array([0.0009, 0.0005, 0.0001, 0.0003, 0.0001])
    mu1 = np.array([-0.0003, 0.0003, 0.0010, 0.0004, 0.0008])
    vol0 = np.array([0.014, 0.010, 0.016, 0.008, 0.009])
    vol1 = np.array([0.022, 0.012, 0.017, 0.009, 0.010])

    rets0 = rng.normal(mu0, vol0, size=(half, len(assets)))
    rets1 = rng.normal(mu1, vol1, size=(n_days - half, len(assets)))
    rets = np.vstack([rets0, rets1])

    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets
    )
    shares = pd.DataFrame(
        {
            "TECH": np.full(n_days, 100.0),
            "HEALTH": np.full(n_days, 60.0),
            "ENERGY": np.full(n_days, 45.0),
            "STAPLES": np.full(n_days, 40.0),
            "GOLD": np.full(n_days, 30.0),
        },
        index=dates,
    )
    regime_flag = pd.DataFrame(
        {"macro_regime": np.concatenate([np.zeros(half), np.ones(n_days - half)])},
        index=dates,
    )
    return MarketData(
        prices=prices,
        features={
            "market_cap": prices * shares,
            "macro_regime": regime_flag,
        },
        risk_free_rate=0.04,
    )


def main() -> None:
    data = build_synthetic_multi_regime_market()
    cov = LedoitWolfShrinkage()

    entries = [
        ArenaEntry(
            "EqualWeight",
            "classical",
            StrategyPipeline(EqualWeightAllocator(data.assets)),
        ),
        ArenaEntry(
            "Markowitz",
            "classical",
            StrategyPipeline(MarkowitzAllocator(data.assets), cov_estimator=cov),
        ),
        ArenaEntry(
            "RiskParity",
            "classical",
            StrategyPipeline(RiskParityAllocator(data.assets), cov_estimator=cov),
        ),
        ArenaEntry(
            "WassersteinDRO",
            "classical",
            StrategyPipeline(WassersteinDROAllocator(data.assets)),
        ),
        ArenaEntry(
            "SPT_Diversity",
            "classical",
            StrategyPipeline(DiversityWeightedAllocator(data.assets, p=0.5)),
        ),
        ArenaEntry(
            "OLPS_ONS",
            "classical",
            StrategyPipeline(OLPSAllocator(data.assets, strategy="ons", lookback=90)),
        ),
        ArenaEntry(
            "FractionalKelly",
            "classical",
            StrategyPipeline(
                FractionalKellyAllocator(
                    data.assets, kelly_fraction=0.5, lookback=126, fully_invested=False
                )
            ),
        ),
        ArenaEntry(
            "SignatureTrading",
            "classical",
            StrategyPipeline(
                SignaturePortfolioAllocator(
                    data.assets, mode="per_asset", depth=2, window=15, lookback=90
                )
            ),
        ),
        ArenaEntry(
            "GarleanuPedersen",
            "classical",
            StrategyPipeline(
                GarleanuPedersenAllocator(
                    data.assets,
                    rebalance_dt_days=21.0,
                    impact_lambda=0.02,
                    lookback=126,
                ),
                cov_estimator=cov,
            ),
        ),
        ArenaEntry(
            "IRM_GroupDRO",
            "classical",
            StrategyPipeline(
                IRMRegularizedAllocator(
                    data.assets,
                    penalty="group_dro",
                    loss_type="mean_variance",
                    regime_feature_key="macro_regime",
                    lookback=126,
                )
            ),
        ),
    ]

    arena = BenchmarkArena(
        entries=entries,
        splitter=RollingWindowSplitter(lookback_window=126),
        cost_model=FlatBpsCostModel(bps=10.0),
        rebalance_freq="ME",
        run_cscv_pbo=True,
        cscv_n_partitions=6,
    )
    result = arena.run(data)
    cols = [
        c
        for c in (
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "maximum_drawdown",
            "deflated_sharpe_ratio",
        )
        if c in result.leaderboard.columns
    ]
    print("=== Cross-Paradigm BenchmarkArena Leaderboard ===")
    print(result.leaderboard[cols].round(4).to_string())
    if result.cscv_pbo is not None:
        print(
            f"\nCSCV Probability of Backtest Overfitting (PBO): {result.cscv_pbo.pbo:.2%}"
        )


if __name__ == "__main__":
    main()
