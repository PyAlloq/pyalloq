<div align="center">

# PyAlloq

**Quantitative portfolio optimization, feature engineering, and zero-lookahead backtesting, in one modern Python SDK.**

[![PyPI](https://img.shields.io/pypi/v/pyalloq?color=blue)](https://pypi.org/project/pyalloq/)
[![Python](https://img.shields.io/pypi/pyversions/pyalloq)](https://pypi.org/project/pyalloq/)
[![Tests](https://github.com/AlloqAlpha/pyalloq/actions/workflows/test.yml/badge.svg)](https://github.com/AlloqAlpha/pyalloq/actions/workflows/test.yml)
[![Docs](https://github.com/AlloqAlpha/pyalloq/actions/workflows/docs.yml/badge.svg)](https://pyalloq.alloq-alpha.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/AlloqAlpha/pyalloq/blob/main/LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue)](https://mypy-lang.org/)

[**Documentation**](https://pyalloq.alloq-alpha.com) ·
[**Quickstart**](#quickstart) ·
[**Packages**](#workspace-packages) ·
[**Model catalog**](#model-catalog) ·
[**Contributing**](#development)

</div>

---

## Why PyAlloq?

- 🧱 **Pluggable by design.** Every component implements a small interface: `BaseAllocator`, `BaseReturnEstimator`, `BaseCovarianceEstimator`, `BaseViewGenerator`, `BaseScenarioGenerator`, or `BaseRegimeDetector`. You can swap any piece without touching the rest of your strategy.
- ⏱️ **Zero-lookahead backtesting.** The walk-forward engine, purged/CPCV splitters, PBO, Deflated Sharpe, MinTRL, and FDR control are there to guard against overfitting.
- 📐 **From classical to institutional & orthogonal.** Markowitz and Risk Parity sit next to combinatorial MIQP/MISOCP (`CombinatorialConstraintSpec` + Duran–Grossmann OA / Dinkelbach), prime-broker financing & `CentralBookOptimizer`, tax-lot direct indexing & multi-account asset location, multi-currency FX hedging, Wasserstein DRO, Fernholz SPT, OLPS, Signatures, Gârleanu–Pedersen Aim, IRM, Set Transformers, foundation models, and RL agents.
- 🎲 **Scenario-first & bitemporal exogenous.** Use 8 generative scenario engines, Meucci entropy pooling, and strict `release_timestamp <= decision_timestamp` connectors for NY Fed/OFR repo plumbing, vintage ALFRED credit, FINRA/Databento microstructure (OFI/VPIN), COT, EDGAR shares, and crypto derivatives.
- 📊 **Ready-made reporting.** Get interactive Plotly charts and 6 standalone HTML tear sheets.

## Installation

```bash
pip install pyalloq            # core SDK (+ built-in HIGHS/CLARABEL MIQP Outer Approx)
pip install "pyalloq[mip]"     # + optional native SCIP MIQP/MISOCP backend
pip install "pyalloq[dl]"      # + deep learning (PyTorch, TimesFM)
pip install "pyalloq[rl]"      # + reinforcement learning (SB3, Gymnasium)
pip install "pyalloq[all-ml]"  # + all DL/RL extras
pip install "pyalloq-data-connector[all-exogenous]"  # + Databento & CCXT adapters
```

> Requires Python ≥ 3.11.

## Quickstart

```python
import datetime as dt

from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_data_connector.yahoo_finance import YahooFinanceClient
from pyalloq.classical.optimizers.risk_parity import RiskParityAllocator

# 1. Fetch market data
data = YahooFinanceClient().get_market_data(
    tickers=["AAPL", "MSFT", "GOOGL", "AMZN"],
    start=dt.datetime(2023, 1, 1),
    end=dt.datetime(2024, 1, 1),
)

# 2. Build a strategy
pipeline = StrategyPipeline(allocator=RiskParityAllocator(tickers=data.assets))

# 3. Walk-forward backtest (monthly rebalancing)
results = WalkForwardEngine(pipeline=pipeline, rebalance_freq="ME").run(data)

# 4. Inspect performance
print(results["tear_sheet"])
```

➡️ For more, see the [Component Composition Recipes](https://pyalloq.alloq-alpha.com) and [User Guides](https://pyalloq.alloq-alpha.com).

## Architecture

```mermaid
flowchart LR
    DC["pyalloq-data-connector<br/>Yahoo · Alpha Vantage · Finnhub · EOD"] --> MD[("MarketData")]
    MD --> FE["pyalloq-features<br/>transformers · regimes"]
    MD --> SIM["pyalloq-simulation<br/>scenarios · entropy pooling"]
    FE --> SDK["pyalloq<br/>classical · ml · dl · rl"]
    SIM --> SDK
    SDK --> PIPE["StrategyPipeline<br/>(pyalloq-core)"]
    PIPE --> BT["pyalloq-backtest<br/>walk-forward · CPCV · costs"]
    BT --> VIZ["pyalloq-viz<br/>tear sheets"]
```

## Workspace packages

PyAlloq is a multi-package [`uv`](https://github.com/astral-sh/uv) workspace. Install only what you need.

| Package | What it does | Highlights |
|---|---|---|
| [`pyalloq-core`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq-core) | Data abstractions and interfaces | `MarketData` (multi-currency FX), `StrategyPipeline`, `CombinatorialConstraintSpec`, `PortfolioState` / `TaxLotLedger`, `ScheduleFinancingModel`, conformal risk, online meta-weighting |
| [`pyalloq-data-connector`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq-data-connector) | Vendor-agnostic data adapters | Yahoo Finance, Alpha Vantage, Finnhub, EOD, NY Fed/OFR repo, ALFRED vintage credit, FINRA/Databento microstructure, COT, EDGAR shares, DeFiLlama/CCXT + `BaseEntityMapper` |
| [`pyalloq-features`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq-features) | Feature engineering | `TemporalFeaturePipeline`, `PointInTimeAligner`, `ExogenousFeatureBridge`, PIT options MFIV, rough vol, log-signatures, jump models, `RegimeInvariantFeatureSelector` |
| [`pyalloq-simulation`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq-simulation) | Scenario generation | 8 generators (GARCH-EVT copula, diffusion, Neural SDE, …), `EntropyPooler`, `ScenarioEvaluator` |
| [`pyalloq-backtest`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq-backtest) | Robust evaluation | `WalkForwardEngine` (financing, `MarginDeleveragingHook`, `TaxLotLedger`), `CPCVSplitter`, `PBOEvaluator`, `PerformanceAttributor` (incl. `tax_drag`), DSR/BenchmarkArena |
| [`pyalloq-viz`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq-viz) | Visualization | 6 HTML tear sheets, spectral contagion networks, SetTransformer diagnostics |
| [`pyalloq-agents`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq-agents) | Agentic workflows | Agent tools on top of the PyAlloq SDK |
| [`pyalloq`](https://github.com/AlloqAlpha/pyalloq/tree/main/src/pyalloq) | Main SDK | `classical` · `ml` · `dl` · `rl` (see below) |

## Model catalog

<details>
<summary><b>📈 Classical, Robust, Conformal & Multi-Period</b> — <code>pyalloq.classical</code></summary>

| Category | Components |
|---|---|
| Mean-variance | Markowitz (box bounds, market-neutral, leverage, turnover, sector constraints, efficient frontier) |
| Risk-based | Risk Parity, Risk Budgeting, Max Diversification |
| Tail risk | `MeanCVaRAllocator`, `CDaRAllocator` |
| Robust / conformal | `WassersteinDROAllocator`, `CPPSAllocator`, `ConformalKellyOverlay`, `ConformalSafetyGateAllocator` |
| Meta / regime | `EnsembleAllocator`, `RegimeSwitchingAllocator` |
| Black-Litterman | `BlackLittermanReturnEstimator`, `BlackLittermanCovarianceEstimator`, `AssetSpecificJumpViewGenerator` |
| Estimators | `RelevanceConditioned*Estimator`, PIT Buss-Vilkov & Cornish-Fisher `ImpliedCovarianceEstimator`, Graph-Laplacian / Wiener-Hopf Hawkes `ReactionDiffusionCovarianceEstimator`, `AlphaDecayReturnEstimator` |
| Multi-period & Orthogonal | `MultiPeriodMPCAllocator`, `StochasticScenarioMPCAllocator`, SPT (`DiversityWeightedAllocator`, `EntropyWeightedAllocator`, `RankBasedFGPAllocator`), `OLPSAllocator`, `FractionalKellyAllocator`, `SignaturePortfolioAllocator`, `GarleanuPedersenAllocator`, `IRMRegularizedAllocator` |
| Institutional Mandates | `CombinatorialConstraintSpec` (MIQP OA / Dinkelbach on Markowitz, CVaR, CDaR), `CentralBookOptimizer`, `TaxAwareDirectIndexingAllocator`, `MultiAccountAssetLocationAllocator`, `CurrencyHedgedAllocator` |

</details>

<details>
<summary><b>🌳 Hierarchical & Graph ML</b> — <code>pyalloq.ml</code></summary>

`HRPAllocator` · `SpectralLaplacianHRPAllocator` · `HERCAllocator` · `NCOAllocator` · `BayesianHRPAllocator` (two-level RL-BHRP)

</details>

<details>
<summary><b>🧠 Deep Learning & Zero-Shot Foundation Models</b> — <code>pyalloq.dl</code> <i>(requires <code>[dl]</code>)</i></summary>

| Category | Components |
|---|---|
| Set Transformers | `SetTransformerBackbone`, `SetTransformerCovarianceNet` (Woodbury losses, `O(N m² + m³)`), `SetTransformerPolicyNet` (5 institutional mandates) |
| World models | `MarketJEPA` (self-supervised) |
| Foundation forecasters | `ApolloPFNReturnEstimator`, `TimesFM3*`, `Timestral*`, `EnsembleReturnEstimator`, `EnsembleViewGenerator` |
| Continuous-time / signatures | `NeuralSDEEstimator`, `NeuralJumpRDE`, `LogSigSSMBlock`, `CRISPSparseSTGAT` |
| Differentiable optimization | `DifferentiableRiskParityLayer`, `DifferentiableCVaRLayer`, `MDFPOptimizationLayer` (`O(1)`-memory implicit diff) |
| Decision-focused learning | `SPOPlusLoss`, `HybridDFLLoss`, `IPMOAllocator`, `UnifiedE2EPolicyNetwork` |

</details>

<details>
<summary><b>🤖 Reinforcement Learning & Stochastic Control</b> — <code>pyalloq.rl</code> <i>(requires <code>[rl]</code>)</i></summary>

| Category | Components |
|---|---|
| Environments | `POMDPPortfolioEnv`, `MetaPortfolioEnv`, `PortfolioGymEnv`, `ScenarioPortfolioEnv`, `EndogenousLiquidityImpactWrapper` |
| Rewards | `DifferentialSharpeReward`, `StepwiseSortinoReward`, `CARAUtilReward` |
| Agents | `SB3PortfolioAgent` (MLP & Masked-Dirichlet SetTransformer PPO), `HierarchicalMetaRLAllocator`, `RLAllocator` |
| Regime control | `WonhamRegimeFilter`, `ExploratoryRegimeMVAllocator`, `WassersteinRegimeGate`, `SignatureMMDRegimeGate` |
| Hedging | `DeepHedgingTrajectoryTrainer` |

</details>

<details>
<summary><b>🎲 Simulation, Features & Visualization</b></summary>

- **Scenario generators:** `GaussianGenerator`, `PCAFactorGenerator`, `FHSGenerator`, `GARCHEVTCopulaGenerator`, `GMMRegimeGenerator`, `ReactionDiffusionGenerator`, `ConditionalDiffusionGenerator`, `NeuralSDEGenerator`, plus `FactorBackcastImputer` and Meucci `EntropyPooler` (first- and second-moment views)
- **Features:** technical and cross-sectional transformers, `RollingZScoreScaler`, `PITOptionsMFIVTransformer`, `LiftedHestonRoughVolTransformer`, `LogSignatureTransformer`, `SparseJumpModelDetector`, `ContinuousJumpModelDetector`
- **Tear sheets:** `SimulationTearSheet`, `RobustnessTearSheet`, `MacroRegimeTearSheet`, `AllocationTearSheet`, `MultiPeriodTearSheet`, `ComparisonTearSheet`, `MultiStrategyComparator`, `PerformanceAttributor`

</details>

## Documentation

The full docs live at **[pyalloq.alloq-alpha.com](https://pyalloq.alloq-alpha.com)**:

| | |
|---|---|
| 🏗️ System Architecture | 🧩 Component Composition Recipes |
| 📘 User Guides | ∑ Verified Mathematics & Notation Glossary |
| 📚 API Reference | |

To build the docs locally, run `uv run mkdocs serve`.

## Development

```bash
git clone https://github.com/AlloqAlpha/pyalloq.git
cd pyalloq
uv sync --all-extras                 # install all workspace packages

uv run pytest                        # tests
uv run mypy src                      # type checking
uv run pre-commit run --all-files    # lint & format
```

## License

PyAlloq is released under the [MIT License](https://github.com/AlloqAlpha/pyalloq/blob/main/LICENSE).
