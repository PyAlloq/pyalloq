# PyAlloq

> **Build, backtest, and compare quantitative portfolio strategies in 5 lines of Python — with institutional and frontier-research models ready when you need them.**

---

## Start in 60 Seconds

New to PyAlloq? Use the Express API (`allocate`, `backtest`, `compare`) with the built-in **simulated** 6-ETF sample dataset (synthetic prices using real ETF ticker labels for offline demos only — not historical market prices). Weights use only past data. Trades are assumed to fill at that day's close:

```python
import pyalloq as pq

data = pq.load_sample_etfs()  # simulated prices (real tickers as labels); or pq.load_yahoo(["SPY", "TLT", "GLD"], start="2020-01-01")

# 1. Compute optimal weights & share orders
weights = pq.allocate(data, strategy="risk_parity")
orders = pq.to_shares(weights, data, capital=100_000)

# 2. Backtest & compare strategies
report = pq.compare(data, strategies=["equal_weight", "risk_parity", "hrp", "min_vol"])
print(report.summary())
report.to_html("comparison_report.html")
```

Or run the interactive demo straight from your terminal:

```bash
pyalloq list   # browse built-in strategies by skill level
pyalloq demo   # run offline comparison + save HTML report
```

---

## Choose Your Path

<div class="grid cards" markdown>

- :material-rocket-launch: **[Quickstart](getting-started/quickstart.md)** — Go from raw prices to a backtest & HTML tear sheet in 60 seconds
- :material-compass: **[Choosing a Strategy](getting-started/choosing-a-strategy.md)** — Plain-English decision tree to pick the right allocator
- :material-puzzle: **[Building Blocks](concepts/building-blocks.md)** — Understand how `MarketData`, estimators, and allocators compose
- :material-connection: **[Composition Recipes](architecture/component-composition.md)** — Multi-paradigm wiring patterns for advanced workflows
- :material-brain: **[Deep Learning & RL](user-guide/deep-learning.md)** — SetTransformers, foundation models, and multiverse RL
- :material-sigma: **[Mathematics & Glossary](mathematics/notation-glossary.md)** — Verified formulas and unified symbol reference

</div>

---

## How PyAlloq Scales with You

PyAlloq separates simple everyday tasks from research-grade machinery using one composable pipeline:

```mermaid
flowchart LR
    DC["Data Input<br/>Yahoo · CSV · DataFrame · Connectors"] --> MD["MarketData<br/>Single source of truth"]
    MD --> RE["Return Estimator<br/>(optional)"]
    MD --> CE["Covariance Estimator<br/>(optional)"]
    RE --> SP["StrategyPipeline"]
    CE --> SP
    AL["Allocator"] --> SP
    SP --> BE["WalkForwardEngine<br/>Walk-forward backtest + costs"]
    BE --> TS["Tear Sheets & Share Orders"]
```

### Level 1 — Everyday Portfolio Construction
- **Easy Data Loading**: `load_sample_etfs()`, `load_yahoo()`, `MarketData.from_prices(df)`, `MarketData.from_csv(...)`
- **Core Allocators**: `equal_weight`, `inverse_vol`, `risk_parity`, `hrp`, `min_vol`, `max_sharpe`
- **Walk-Forward Backtesting**: `WalkForwardEngine` with rolling/expanding windows and transaction costs. Weights use only past data. Trades are assumed to fill at that day's close.
- **Ready-Made Outputs**: `DiscreteShareAllocator` (integer shares + leftover cash) and interactive Plotly HTML tear sheets

### Level 2 — Risk, Constraints & Statistical Rigor
- **Tail Risk & Clustering**: `MeanCVaRAllocator`, `CDaRAllocator`, `HERCAllocator`, `NCOAllocator`, `MaxDiversificationAllocator`
- **Shrinkage & Views**: `LedoitWolfShrinkage`, `JamesSteinReturnEstimator`, `RandomMatrixTheoryEstimator`, Black-Litterman, and Meucci `EntropyPooler`
- **Overfitting Protection**: `CPCVSplitter`, `PBOEvaluator`, Deflated Sharpe Ratio (DSR), `MultiStrategyComparator`, and `PerformanceAttributor`

### Level 3 — Institutional & Frontier Research
- **Institutional Mandates**: `CombinatorialConstraintSpec` (MIQP/MISOCP), `CentralBookOptimizer`, `TaxAwareDirectIndexingAllocator`, `MultiAccountAssetLocationAllocator`, `CurrencyHedgedAllocator`, `ScheduleFinancingModel`
- **Multi-Period & Robust**: `MultiPeriodMPCAllocator`, `WassersteinDROAllocator`, `ConformalRiskController`, Fernholz SPT, `OLPSAllocator`, `SignaturePortfolioAllocator`
- **Deep Learning, RL & Agents**: `SetTransformerCovarianceNet`, `SetTransformerPolicyNet`, `ApolloPFNReturnEstimator`, `TimesFM3*`, `POMDPPortfolioEnv`, Masked-Dirichlet PPO, and `pyalloq-agents`
- **Bitemporal Exogenous & Simulation**: 8 generative scenario engines (`GARCHEVTCopulaGenerator`, `ConditionalDiffusionGenerator`, `NeuralSDEGenerator`, ...) and point-in-time exogenous data connectors (`NYFedPlumbingClient`, `ALFREDCreditClient`, `DatabentoMicrostructureClient`, `EDGARSharesOutstandingClient`, `CFTCCOTClient`)

---

## Workspace Packages

`pip install pyalloq` installs all core packages together. For modular installs or contributors, the workspace is split into:

| Package | Description |
|---|---|
| `pyalloq` | High-level Express API, CLI, and `classical` · `ml` · `dl` · `rl` models |
| `pyalloq-core` | Interfaces, `MarketData`, `ScenarioMarketData`, `StrategyPipeline`, `DiscreteShareAllocator`, `PortfolioState` |
| `pyalloq-data-connector` | OHLCV feeds, PiT documents, bitemporal exogenous & microstructure connectors |
| `pyalloq-features` | Technical, cross-sectional, options MFIV, rough signatures, jump models, rolling scalers |
| `pyalloq-simulation` | 8 scenario generators, `EntropyPooler`, `ScenarioEvaluator` |
| `pyalloq-backtest` | `WalkForwardEngine`, `CPCVSplitter`, `PBOEvaluator`, cost models, DSR & `BenchmarkArena` |
| `pyalloq-viz` | Interactive Plotly charts & HTML tear sheets |
| `pyalloq-agents` | Agentic portfolio workflows on top of the SDK |
