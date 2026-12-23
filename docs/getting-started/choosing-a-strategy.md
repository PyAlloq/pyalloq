# Choosing a Strategy

PyAlloq includes 50+ portfolio models ranging from 1/N baselines to Deep Learning and Wasserstein DRO. You do **not** need to know them all to get good results. Start with the simplest method that matches your problem, and only add complexity when a benchmark proves it helps.

---

## Quick Decision Flow

```mermaid
flowchart TD
    Q1{"Do you have reliable<br/>expected return forecasts?"}
    Q1 -->|No — start here| Q2{"Are your assets grouped<br/>into correlated clusters?"}
    Q2 -->|Yes / Many assets| HRP["Use <b>hrp</b><br/>(HRPAllocator)"]
    Q2 -->|No / Small ETF mix| RP["Use <b>risk_parity</b><br/>(RiskParityAllocator)"]
    Q1 -->|Only care about downside| Q3{"Tail losses or<br/>peak-to-trough drawdowns?"}
    Q3 -->|Daily left-tail crashes| CVAR["Use <b>min_cvar</b><br/>(MeanCVaRAllocator)"]
    Q3 -->|Long drawdowns| CDAR["Use <b>min_cdar</b><br/>(CDaRAllocator)"]
    Q1 -->|Yes — I have alpha signals| Q4{"Do you need sector caps,<br/>turnover limits, or MPC?"}
    Q4 -->|Standard single-period| MVO["Use <b>max_sharpe</b><br/>(MarkowitzAllocator + Shrinkage)"]
    Q4 -->|Multi-period / high trading cost| MPC["Use <b>multi_period</b><br/>(MultiPeriodMPCAllocator)"]
```

---

## Strategy Tiers

You can inspect all built-in presets right from Python or the CLI:

```python
import pyalloq as pq

print(pq.list_strategies())                 # all presets
print(pq.list_strategies(level="beginner")) # just the essentials
```

### Level 1 — Essentials (Start Here)

These strategies require **no return forecasts** (the hardest and noisiest part of quant finance) and work reliably out of the box.

| Preset | Underlying Class | Best For | Try It |
|---|---|---|---|
| `equal_weight` | `EqualWeightAllocator` | Sanity-check baseline (1/N) | `pq.allocate(data, "equal_weight")` |
| `inverse_vol` | `InverseVolatilityAllocator` | Fast risk balancing ignoring correlations | `pq.allocate(data, "inverse_vol")` |
| `risk_parity` | `RiskParityAllocator` | Equalizing risk across stocks, bonds, commodities | `pq.allocate(data, "risk_parity")` |
| `hrp` | `HRPAllocator` | Correlated asset universes without matrix inversion | `pq.allocate(data, "hrp")` |
| `min_vol` | `MarkowitzAllocator` (`MIN_VOLATILITY`) | Minimizing portfolio volatility | `pq.allocate(data, "min_vol")` |

---

### Level 2 — Intermediate (Tail Risk, Constraints & Alpha Signals)

Move here once you have a baseline backtest and want to control tail losses, impose sector/position caps, or incorporate return forecasts.

| Preset | Underlying Class | Best For |
|---|---|---|
| `max_sharpe` | `MarkowitzAllocator` + `JamesSteinReturnEstimator` | Maximizing risk-adjusted return with shrunk inputs |
| `max_diversification` | `MaxDiversificationAllocator` | Maximizing the diversification ratio |
| `herc` | `HERCAllocator` | Hierarchical clustering with equal risk contribution |
| `nco` | `NCOAllocator` | Reducing Markowitz instability inside correlated clusters |
| `min_cvar` | `MeanCVaRAllocator` | Directly minimizing worst 5% daily losses (CVaR) |
| `min_cdar` | `CDaRAllocator` | Directly minimizing worst drawdown episodes (CDaR) |

!!! note "`max_sharpe` All-Cash Fallback"
    When every asset's estimated expected return is at or below the risk-free rate, `max_sharpe` returns all-zero asset weights (100% cash, `status="ALL_CASH_FALLBACK"`) and earns the risk-free rate in backtests rather than failing.

To add real-world bounds or sector limits, instantiate `MarkowitzAllocator` directly:

```python
from pyalloq import LedoitWolfShrinkage, MarkowitzAllocator, ObjectiveFunction, StrategyPipeline

pipeline = StrategyPipeline(
    allocator=MarkowitzAllocator(
        objective=ObjectiveFunction.MIN_VOLATILITY,
        weight_bounds=(0.05, 0.30),
    ),
    cov_estimator=LedoitWolfShrinkage(),
)
```

---

### Level 3 — Institutional & Multi-Period

Use the modular API when modeling real-world desk constraints:

- **High trading costs / multi-horizon alpha**: `multi_period` (`MultiPeriodMPCAllocator`) or `GarleanuPedersenAllocator`.
- **Distribution shifts & noisy forecasts**: `wasserstein_dro` (`WassersteinDROAllocator`).
- **Cardinality / buy-in thresholds**: `CombinatorialConstraintSpec` on `MarkowitzAllocator` or `MeanCVaRAllocator`.
- **Tax-aware direct indexing & multi-account location**: `TaxAwareDirectIndexingAllocator`, `MultiAccountAssetLocationAllocator`.
- **Multi-currency portfolios & prime-broker financing**: `CurrencyHedgedAllocator`, `ScheduleFinancingModel`, `CentralBookOptimizer`.

See [Institutional & Orthogonal Mandates](../user-guide/institutional-and-orthogonal.md) and [Multi-Period Optimization](../user-guide/multi-period-optimization.md).

---

### Level 4 — Frontier Research (DL, RL & Agents)

When you have custom features, regime signals, or want end-to-end differentiable policies:

- **Deep Learning & Foundation Models**: `SetTransformerCovarianceNet`, `SetTransformerPolicyNet`, `ApolloPFNReturnEstimator`, `TimesFM3*`, `MarketJEPA` → [Deep Learning Guide](../user-guide/deep-learning.md)
- **Reinforcement Learning**: `POMDPPortfolioEnv`, `SB3PortfolioAgent`, `HierarchicalMetaRLAllocator` → [Reinforcement Learning Guide](../user-guide/reinforcement-learning.md)
- **Agentic Workflows**: LLM-assisted view generation, debate, and code evolution → [Agents Guide](../user-guide/agents.md)

---

## Golden Rule

Always compare any new strategy against `equal_weight` and `risk_parity` using `pq.compare(...)` under realistic transaction costs (`cost_bps=10.0` or higher) before trusting backtest performance.
