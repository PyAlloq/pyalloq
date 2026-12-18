"""Example 4: Write a custom 15-line BaseAllocator and benchmark it."""

from typing import Any

import numpy as np
import pandas as pd

import pyalloq as pq
from pyalloq import BaseAllocator, MarketData, OptimizationResult


class MomentumInvVolAllocator(BaseAllocator):
    """Score assets by 6-month return divided by volatility, keeping positive scorers."""

    requires_cov = True
    requires_returns = False

    def __init__(self, lookback_days: int = 126) -> None:
        super().__init__()
        self.lookback_days = lookback_days

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        window = data.prices.iloc[-self.lookback_days :]
        cum_ret = window.iloc[-1] / window.iloc[0] - 1.0
        vol = window.pct_change().dropna().std() * np.sqrt(252.0)

        score = (cum_ret / vol.replace(0.0, np.nan)).clip(lower=0.0).fillna(0.0)
        weights = (
            score / score.sum()
            if score.sum() > 0
            else pd.Series(1.0 / len(score), index=score.index)
        )
        return OptimizationResult(
            weights=weights, status="OPTIMAL", name="MomentumInvVol"
        )


def main() -> None:
    data = pq.load_sample_etfs()

    report = pq.compare(
        data,
        strategies={
            "Equal Weight": "equal_weight",
            "HRP": "hrp",
            "Custom Momentum/Vol": MomentumInvVolAllocator(lookback_days=126),
        },
        rebalance="ME",
        cost_bps=10.0,
    )

    print("Benchmarking Custom Strategy vs. Built-in Presets:")
    print(report.summary().round(4).to_string())


if __name__ == "__main__":
    main()
