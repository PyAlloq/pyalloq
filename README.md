<div align="center">

# PyAlloq

**Build, backtest, and compare portfolio strategies in 5 lines of Python — with institutional-grade quant models when you need them.**

[![PyPI](https://img.shields.io/pypi/v/pyalloq?color=blue)](https://pypi.org/project/pyalloq/)
[![Python](https://img.shields.io/pypi/pyversions/pyalloq)](https://pypi.org/project/pyalloq/)
[![Tests](https://github.com/PyAlloq/pyalloq/actions/workflows/test.yml/badge.svg)](https://github.com/PyAlloq/pyalloq/actions/workflows/test.yml)
[![Docs](https://github.com/PyAlloq/pyalloq/actions/workflows/docs.yml/badge.svg)](https://pyalloq.alloq-alpha.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/PyAlloq/pyalloq/blob/main/LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/PyAlloq/pyalloq)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue)](https://mypy-lang.org/)

[**Documentation**](https://pyalloq.alloq-alpha.com) ·
[**60-Second Quickstart**](#60-second-quickstart) ·
[**Choosing a Strategy**](#which-strategy-should-i-start-with) ·
[**Examples**](#examples--tutorials) ·
[**Model Catalog**](#model-catalog)

</div>

---

## What Can You Do with PyAlloq?

1. **Compute optimal portfolio weights** from any `pandas.DataFrame`, CSV, or Yahoo Finance ticker list.
2. **Backtest & compare strategies** with rolling walk-forward validation and transaction costs. Weights use only past data. Trades are assumed to fill at that day's close.
3. **Export interactive HTML tear sheets & integer share orders** ready for analysis or execution.

Start with one-line presets (`pq.allocate`, `pq.backtest`, `pq.compare`, `pq.simulate`), and drop down into PyAlloq's modular estimators, constraints, deep learning, RL, or agentic components only when you want full control.

## Installation

```bash
pip install pyalloq
```

> Requires Python ≥ 3.11. `pip install pyalloq` includes all core packages, data connectors, backtesting, and HTML tear sheets. Optional extras (`[dl]`, `[rl]`, `[mip]`, `[all-ml]`) add PyTorch/foundation models, RL, and native SCIP solvers.

## 60-Second Quickstart

Everything below runs **offline** in seconds using the built-in **simulated** 6-ETF sample dataset — synthetic correlated price paths labeled with real ETF tickers (`SPY`, `QQQ`, `TLT`, `GLD`, `EFA`, `VNQ`) for offline demos only, **not** historical market prices (swap in `pq.load_yahoo(...)`, `pq.load_fama_french_industries(...)`, or `pq.from_prices(df)` for real market data):

```python
import pyalloq as pq

# 1. Load data (simulated offline ETF sample, Fama-French 10/30/49 Industries, or Yahoo Finance)
data = pq.load_sample_etfs()  # simulated prices (real ETF tickers used as labels only)
# data = pq.load_fama_french_industries(10, start="2010-01-01")  # survivorship-bias-free + FF5 & RF
# data = pq.load_yahoo(["SPY", "TLT", "GLD"], start="2020-01-01")  # real historical market data

# 2. Get optimal portfolio weights & integer share orders
weights = pq.allocate(data, strategy="risk_parity")
orders = pq.to_shares(weights, data, capital=100_000)
print(orders.shares)

# 3. Run a walk-forward backtest (weights use only past data; trades fill at that day's close)
result = pq.backtest(data, strategy="hrp", rebalance="ME", cost_bps=10.0)
print(result.summary())

# 4. Compare your own weights against built-in strategies & export an interactive HTML report
report = pq.compare(
    data,
    strategies={
        "My 60/40": {"SPY": 0.6, "TLT": 0.4},
        "Equal Weight": "equal_weight",
        "Risk Parity": "risk_parity",
        "HRP": "hrp",
        "Min Vol": "min_vol",
    },
)
print(report.summary())
report.to_html("comparison_report.html")
```

### Try the CLI in 10 Seconds

```bash
pyalloq list                                      # browse built-in presets by skill level
pyalloq demo                                      # run the offline simulated ETF comparison + HTML report
pyalloq backtest SPY QQQ TLT GLD --strategy hrp   # backtest live Yahoo Finance tickers
```

## Which Strategy Should I Start With?

Not sure which of PyAlloq's models to pick? Call `pq.list_strategies()` or start with this rule of thumb:

| Your goal | Start with | Why |
|---|---|---|
| Simple benchmark | `equal_weight` (`EqualWeightAllocator`) | 1/N baseline; zero estimation error |
| Balance risk without forecasting returns | `risk_parity` (`RiskParityAllocator`) | Only uses covariance; avoids noisy return predictions |
| Many correlated assets or sectors | `hrp` (`HRPAllocator`) | Clusters correlated assets; no matrix inversion needed |
| Lower portfolio volatility | `min_vol` (`MarkowitzAllocator`) | Minimizes variance with Ledoit-Wolf shrinkage |
| Limit crash / drawdown risk | `min_cvar` (`MeanCVaRAllocator`) | Directly targets worst-case tail losses |
| Test your own weights | `{"SPY": 0.6, "TLT": 0.4}` / `CustomWeightAllocator` | Pass static weights (`dict`, `Series`) or a point-in-time `DataFrame` schedule |

For a full decision tree across intermediate, institutional, and frontier-research methods, see [**Choosing a Strategy**](https://pyalloq.alloq-alpha.com/getting-started/choosing-a-strategy/).

## Graduating to the Modular API

Every component in PyAlloq shares a clean interface (`BaseReturnEstimator`, `BaseCovarianceEstimator`, `BaseAllocator`) and can be imported directly from `pyalloq` without memorizing sub-package paths:

```python
from pyalloq import (
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    ObjectiveFunction,
    StrategyPipeline,
    WalkForwardEngine,
    load_yahoo,
)

data = load_yahoo(["AAPL", "MSFT", "GOOGL", "AMZN"], start="2021-01-01")

pipeline = StrategyPipeline(
    allocator=MarkowitzAllocator(
        objective=ObjectiveFunction.MIN_VOLATILITY,
        weight_bounds=(0.05, 0.40),
    ),
    cov_estimator=LedoitWolfShrinkage(),
)

results = WalkForwardEngine(pipeline=pipeline, rebalance_freq="ME").run(data)
print(results["tear_sheet"])
```

## Examples & Tutorials

- **Beginner-friendly scripts & notebook**: Start in [`examples/`](https://github.com/PyAlloq/pyalloq/tree/main/examples) (`00_quickstart.ipynb` and `01_first_portfolio.py` → `05_fama_french_scaling.py`). All run offline in a few seconds.
- **Advanced & frontier research benchmarks**: See [`scripts/`](https://github.com/PyAlloq/pyalloq/tree/main/scripts) for Set Transformers, foundation ensembles, Wasserstein DRO, Multi-Period MPC, RL, and agentic workflows.

## Architecture

```mermaid
flowchart LR
    DC["Data Input<br/>Yahoo · CSV · DataFrame · Simulated Sample ETFs"] --> MD[("MarketData")]
    MD --> FE["Features & Regimes<br/>(optional)"]
    MD --> PIPE["StrategyPipeline<br/>Estimators + Allocator"]
    FE --> PIPE
    PIPE --> BT["WalkForwardEngine<br/>Walk-Forward Backtest + Costs"]
    BT --> VIZ["Tear Sheets & Share Orders"]
```

<a id="model-catalog"></a>
<details>
<summary><b>Model catalog</b> — 50+ classical, hierarchical ML, deep learning, RL, and simulation components</summary>

#### Classical, Robust, Conformal & Multi-Period (`pyalloq.classical`)

| Category | Components |
|---|---|
| Baselines | `EqualWeightAllocator`, `InverseVolatilityAllocator`, `MarketCapWeightAllocator`, `RandomAllocator`, `CustomWeightAllocator` |
| Mean-variance | `MarkowitzAllocator` (Min Vol, Max Sharpe, Max Return, Efficient Return/Risk, Efficient Frontier, box/sector/turnover/leverage constraints) |
| Risk-based | `RiskParityAllocator`, `RiskBudgetingAllocator`, `MaxDiversificationAllocator` |
| Tail risk | `MeanCVaRAllocator`, `CDaRAllocator` |
| Robust / conformal | `WassersteinDROAllocator`, `CPPSAllocator`, `ConformalKellyOverlay`, `ConformalSafetyGateAllocator` |
| Meta / regime | `EnsembleAllocator`, `RegimeSwitchingAllocator` |
| Black-Litterman | `BlackLittermanReturnEstimator`, `BlackLittermanCovarianceEstimator`, `AssetSpecificJumpViewGenerator` |
| Estimators | `LedoitWolfShrinkage`, `JamesSteinReturnEstimator`, `RandomMatrixTheoryEstimator`, `RelevanceConditioned*Estimator`, `ImpliedCovarianceEstimator`, `ReactionDiffusionCovarianceEstimator`, `AlphaDecayReturnEstimator` |
| Multi-period & Orthogonal | `MultiPeriodMPCAllocator`, `StochasticScenarioMPCAllocator`, SPT (`DiversityWeightedAllocator`, `EntropyWeightedAllocator`, `RankBasedFGPAllocator`), `OLPSAllocator`, `FractionalKellyAllocator`, `SignaturePortfolioAllocator`, `GarleanuPedersenAllocator`, `IRMRegularizedAllocator` |
| Institutional Mandates | `CombinatorialConstraintSpec` (MIQP OA / Dinkelbach on Markowitz, CVaR, CDaR), `CentralBookOptimizer`, `TaxAwareDirectIndexingAllocator`, `MultiAccountAssetLocationAllocator`, `CurrencyHedgedAllocator` |

#### Hierarchical & Graph ML (`pyalloq.ml`)

`HRPAllocator` · `SpectralLaplacianHRPAllocator` · `HERCAllocator` · `NCOAllocator` · `BayesianHRPAllocator`

#### Deep Learning & Zero-Shot Foundation Models (`pyalloq.dl`, requires `[dl]`)

| Category | Components |
|---|---|
| Set Transformers | `SetTransformerBackbone`, `SetTransformerCovarianceNet`, `SetTransformerPolicyNet` |
| World models | `MarketJEPA` (self-supervised) |
| Foundation forecasters | `ApolloPFNReturnEstimator`, `TimesFM3*`, `Timestral*`, `EnsembleReturnEstimator`, `EnsembleViewGenerator` |
| Continuous-time / signatures | `NeuralSDEEstimator`, `NeuralJumpRDE`, `LogSigSSMBlock`, `CRISPSparseSTGAT` |
| Differentiable optimization | `DifferentiableRiskParityLayer`, `DifferentiableCVaRLayer`, `MDFPOptimizationLayer` |
| Decision-focused learning | `SPOPlusLoss`, `HybridDFLLoss`, `IPMOAllocator`, `UnifiedE2EPolicyNetwork` |

#### Reinforcement Learning & Stochastic Control (`pyalloq.rl`, requires `[rl]`)

| Category | Components |
|---|---|
| Environments | `POMDPPortfolioEnv`, `MetaPortfolioEnv`, `PortfolioGymEnv`, `ScenarioPortfolioEnv`, `EndogenousLiquidityImpactWrapper` |
| Rewards | `DifferentialSharpeReward`, `StepwiseSortinoReward`, `CARAUtilReward` |
| Agents | `SB3PortfolioAgent` (MLP & Masked-Dirichlet SetTransformer PPO), `HierarchicalMetaRLAllocator`, `RLAllocator` |
| Regime control | `WonhamRegimeFilter`, `ExploratoryRegimeMVAllocator`, `WassersteinRegimeGate`, `SignatureMMDRegimeGate` |
| Hedging | `DeepHedgingTrajectoryTrainer` |

#### Simulation, Features & Visualization

- **Scenario generators:** `GaussianGenerator`, `PCAFactorGenerator`, `FHSGenerator`, `GARCHEVTCopulaGenerator`, `GMMRegimeGenerator`, `ReactionDiffusionGenerator`, `ConditionalDiffusionGenerator`, `NeuralSDEGenerator`, `EntropyPooler`
- **Features:** technical and cross-sectional transformers, `RollingZScoreScaler`, `PITOptionsMFIVTransformer`, `LiftedHestonRoughVolTransformer`, `LogSignatureTransformer`, `SparseJumpModelDetector`, `ContinuousJumpModelDetector`
- **Tear sheets:** `AllocationTearSheet`, `ComparisonTearSheet`, `SimulationTearSheet`, `RobustnessTearSheet`, `MacroRegimeTearSheet`, `MultiPeriodTearSheet`

</details>

<details>
<summary><b>Workspace packages</b> — monorepo layout for modular installs and contributors</summary>

`pip install pyalloq` installs all core workspace packages automatically. If you only want a lightweight piece or are contributing to a specific layer, the repo is organized as a [`uv`](https://github.com/astral-sh/uv) workspace:

| Package | What it does |
|---|---|
| [`pyalloq-core`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq-core) | `MarketData`, `StrategyPipeline`, `BaseAllocator`, `PortfolioState` / `TaxLotLedger`, `DiscreteShareAllocator` |
| [`pyalloq-data-connector`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq-data-connector) | Yahoo Finance, Alpha Vantage, Finnhub, EOD, NY Fed/OFR repo, ALFRED credit, FINRA/Databento microstructure, COT, EDGAR, CCXT/DeFiLlama |
| [`pyalloq-features`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq-features) | `TemporalFeaturePipeline`, `PointInTimeAligner`, `ExogenousFeatureBridge`, PIT options MFIV, rough vol, log-signatures, jump models |
| [`pyalloq-simulation`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq-simulation) | 8 generative scenario engines, `EntropyPooler`, `ScenarioEvaluator` |
| [`pyalloq-backtest`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq-backtest) | `WalkForwardEngine`, `CPCVSplitter`, `PBOEvaluator`, `PerformanceAttributor`, DSR & `BenchmarkArena` |
| [`pyalloq-viz`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq-viz) | Interactive Plotly charts and HTML tear sheets |
| [`pyalloq-agents`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq-agents) | Agentic portfolio workflows on top of the SDK |
| [`pyalloq`](https://github.com/PyAlloq/pyalloq/tree/main/src/pyalloq) | High-level Express API, CLI, and `classical` · `ml` · `dl` · `rl` models |

</details>

## Documentation

The full docs live at **[pyalloq.alloq-alpha.com](https://pyalloq.alloq-alpha.com)** (or run `uv run mkdocs serve` locally).

## Development

```bash
git clone https://github.com/PyAlloq/pyalloq.git
cd pyalloq
uv sync --all-extras                 # install all workspace packages

uv run pytest                        # tests
uv run mypy src                      # type checking
uv run pre-commit run --all-files    # lint & format
```

## License

PyAlloq is released under the [MIT License](https://github.com/PyAlloq/pyalloq/blob/main/LICENSE).
