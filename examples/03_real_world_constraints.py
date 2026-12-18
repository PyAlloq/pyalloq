"""Example 3: Graduate to the modular API with position limits and sector caps."""

import pyalloq as pq
from pyalloq import (
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    ObjectiveFunction,
    StrategyPipeline,
)


def main() -> None:
    # Sample ETFs include sector labels in data.cross_sectional["sector"]
    data = pq.load_sample_etfs()

    unconstrained = StrategyPipeline(
        allocator=MarkowitzAllocator(objective=ObjectiveFunction.MIN_VOLATILITY),
        cov_estimator=LedoitWolfShrinkage(),
    )

    # Cap every single ETF between 5% and 30%, and limit equity/tech exposure
    constrained = StrategyPipeline(
        allocator=MarkowitzAllocator(
            objective=ObjectiveFunction.MIN_VOLATILITY,
            weight_bounds=(0.05, 0.30),
            sector_upper={"US Equities": 0.25, "US Tech": 0.20},
        ),
        cov_estimator=LedoitWolfShrinkage(),
    )

    report = pq.compare(
        data,
        strategies={
            "Min Vol (Unconstrained)": unconstrained,
            "Min Vol (Bounded + Sector Caps)": constrained,
        },
        rebalance="ME",
        cost_bps=15.0,
    )

    print("Constrained vs. Unconstrained Min-Volatility:")
    print(report.summary().round(4).to_string())


if __name__ == "__main__":
    main()
