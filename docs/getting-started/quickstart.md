# Quickstart

This guide walks you through PyAlloq in two stages:

1. **Part 1 — Express API (60 seconds):** One-line functions (`allocate`, `backtest`, `compare`) with zero boilerplate.
2. **Part 2 — Modular API:** Wiring your own `StrategyPipeline` and `WalkForwardEngine` when you need custom estimators or constraints.

---

## Part 1 — Express API (60 Seconds)

### Step 1 — Load Market Data

You can start offline with the built-in **simulated** 6-ETF sample dataset (synthetic prices labeled with real ETF tickers for offline demos only — not historical market prices), wrap any `pandas.DataFrame` of prices, load a CSV, or download from Yahoo Finance:

```python
import pyalloq as pq

# Option A: Built-in offline simulated 6-ETF sample (synthetic prices labeled SPY, QQQ, TLT, GLD, EFA, VNQ)
data = pq.load_sample_etfs()

# Option B: On-demand Fama-French Industry Portfolios (10, 30, or 49) + FF5 factors & RF
# (cached locally in ~/.cache/pyalloq/ken_french; nothing bundled in the wheel)
# data = pq.load_fama_french_industries(10, start="2010-01-01")

# Option C: Download from Yahoo Finance
# data = pq.load_yahoo(["SPY", "QQQ", "TLT", "GLD"], start="2020-01-01")

# Option D: Wrap your own pandas DataFrame or CSV
# data = pq.from_prices(prices_df)
# data = pq.from_csv("prices.csv")

print(data.assets)        # ['SPY', 'QQQ', 'TLT', 'GLD', 'EFA', 'VNQ']
print(data.prices.shape)  # (756, 6)
```

### Step 2 — Compute Portfolio Weights & Integer Share Orders

Pick any built-in strategy preset (call `pq.list_strategies()` to see all options):

```python
weights = pq.allocate(data, strategy="risk_parity")
print(weights.round(4))

# Convert continuous weights into integer share counts for a $100,000 account
orders = pq.to_shares(weights, data, capital=100_000)
print(orders.shares)
print(f"Leftover cash: ${orders.leftover_cash:.2f}")
```

### Step 3 — Run a Walk-Forward Backtest

`pq.backtest()` runs a rolling walk-forward simulation with transaction costs. Weights use only past data. Trades are assumed to fill at that day's close:

```python
result = pq.backtest(data, strategy="hrp", rebalance="ME", cost_bps=10.0)
print(result.summary())
```

Export an interactive HTML tear sheet or display it in a notebook:

```python
result.to_html("hrp_tearsheet.html")
# result.plot().show()  # opens interactive Plotly figure
```

### Step 4 — Compare Multiple Strategies Side by Side

Always benchmark your strategy against simple baselines like `equal_weight` and `risk_parity`:

```python
report = pq.compare(
    data,
    strategies=["equal_weight", "risk_parity", "hrp", "min_vol"],
    rebalance="ME",
    cost_bps=10.0,
)
print(report.summary())
report.to_html("strategy_comparison.html")
```

---

## Part 2 — Graduating to the Modular API

When you want custom return/covariance estimators, weight bounds, sector caps, or specialized backtest splitters, wire `StrategyPipeline` and `WalkForwardEngine` directly. Every core class can be imported straight from `pyalloq`:

```python
from pyalloq import (
    FlatBpsCostModel,
    JamesSteinReturnEstimator,
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    ObjectiveFunction,
    RollingWindowSplitter,
    StrategyPipeline,
    WalkForwardEngine,
    load_sample_etfs,
)

data = load_sample_etfs()

# Customize estimator + allocator + constraints
pipeline = StrategyPipeline(
    allocator=MarkowitzAllocator(
        objective=ObjectiveFunction.MAX_SHARPE,
        weight_bounds=(0.05, 0.35),
    ),
    returns_estimator=JamesSteinReturnEstimator(),
    cov_estimator=LedoitWolfShrinkage(),
)

# Customize rolling window and transaction cost model
engine = WalkForwardEngine(
    pipeline=pipeline,
    splitter=RollingWindowSplitter(lookback_window=252),
    cost_model=FlatBpsCostModel(bps=10.0),
    rebalance_freq="ME",
)

results = engine.run(data)
print(results["tear_sheet"])
```

---

## Next Steps

- [Choosing a Strategy](choosing-a-strategy.md) — Plain-English decision tree for picking an allocator
- [Concepts: Building Blocks](../concepts/building-blocks.md) — How `MarketData`, estimators, and allocators fit together
- [Swapping Components](../concepts/swapping-components.md) — Experiment with different estimators and constraints
- [All Allocators](../user-guide/allocators.md) — Detailed reference for every allocator
