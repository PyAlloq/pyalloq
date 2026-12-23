# System Overview & Package Architecture

PyAlloq is structured as a **7-package `uv` workspace** built around strict separation of concerns, point-in-time (PIT) data immutability, and interface-driven composition. Every quantitative workflow — from classical Markowitz optimization to zero-shot foundation models, Differentiable KKT / Deep Learning policies, and Multiverse Reinforcement Learning — plugs into the same core contracts.

---

## Monorepo Package Dependency Graph

The workspace forms a clean Directed Acyclic Graph (DAG) rooted at `pyalloq-core`. No leaf package imports from sibling leaf packages (except `pyalloq-agents`, which bridges `core`, `simulation`, and `backtest` without reverse dependencies); `pyalloq-viz` aggregates results from `core`, `backtest`, and `simulation`; and the top-level `pyalloq` umbrella package wires the workspace packages together with the classical, ML, DL, and RL model libraries.

```mermaid
flowchart TB
    CORE["pyalloq-core\nData containers, ABC interfaces,\nStrategyPipeline, MonteCarloEngine,\nConformal & Meta-Weighting, Discrete"]

    DC["pyalloq-data-connector\nBaseDataClient, YahooFinance,\nAlphaVantage, Finnhub, EOD"]
    FEAT["pyalloq-features\nFeaturePipeline, Technical, Cross-Sectional,\nJump Models, Rough Signatures, PIT Options MFIV"]
    BT["pyalloq-backtest\nWalkForwardEngine, Splitters, CPCV/PBO,\nCost Models, Attribution, DSR"]
    SIM["pyalloq-simulation\n8 Scenario Generators, FactorBackcastImputer,\nEntropyPooler, ScenarioEvaluator"]

    VIZ["pyalloq-viz\nInteractive Plotly Charts &\n6 HTML Tear Sheets"]
    AGENTS["pyalloq-agents\nBYOM LLM Views, Committees,\nRouters, PiT & Evaluation"]
    SDK["pyalloq\nClassical & ML Optimizers/Estimators,\nDeep Learning (pyalloq.dl), RL (pyalloq.rl)"]

    CORE --> DC
    CORE --> FEAT
    CORE --> BT
    CORE --> SIM

    CORE --> VIZ
    BT --> VIZ
    SIM --> VIZ

    CORE --> AGENTS
    SIM --> AGENTS
    BT --> AGENTS

    CORE --> SDK
    DC --> SDK
    FEAT --> SDK
    BT --> SDK
    SIM --> SDK
    VIZ --> SDK
    AGENTS --> SDK
```

### Workspace Package Responsibilities

| Package | PyPI / Workspace Name | Internal Dependencies | Core Responsibility |
|---------|-----------------------|-----------------------|---------------------|
| **Core** | `pyalloq-core` | *None* | `MarketData` (with currency/FX conversion), `ScenarioMarketData`, `FeatureScope`/`Role`/`Meta`, `DecisionClock`, `ExogenousDataset`, `PortfolioState`, `TaxLotLedger`, `ScheduleFinancingModel`, `CombinatorialConstraintSpec`, `Base*` ABCs, `StrategyPipeline`, `MonteCarloEngine`, `DiscreteShareAllocator`, `Conformal*`, `pyalloq_core.meta`. |
| **Data Connector** | `pyalloq-data-connector` | `pyalloq-core` | Vendor-agnostic `BaseDataClient` OHLCV feeds, PiT `BaseDocumentClient` adapters, and bitemporal `BaseExogenousClient` connectors (NY Fed/OFR repo, ALFRED vintage credit, FINRA/Databento microstructure, COT, EDGAR shares, DeFiLlama/CCXT) paired with `BaseEntityMapper` (`TabularSecurityMasterMapper`, `OpenFIGIMapper`, `EDGARCIKMapper`, `SectorETFProxyMapper`). |
| **Features** | `pyalloq-features` | `pyalloq-core` | DAG `TemporalFeaturePipeline` + `ComputeContext`, `PointInTimeAligner`, `ExogenousFeatureBridge`, `EventScheduleAligner`, OHLCV-native math (`FractionalDiffTransformer`, microstructure, `CausalMiniRocketTransformer`, entropy, MODWT denoising, IBS/TSMOM), spectral/network/cointegration/interaction transforms, modality adapters, cross-sectional scalers, governance pruning (`RollingRankICSelector`, `RegimeInvariantFeatureSelector`, `ClusteredMDASelector`, `CausalOrthogonalizer`), `CausalLeakageAuditor`, and presets. |
| **Backtest** | `pyalloq-backtest` | `pyalloq-core` | `WalkForwardEngine` (with `financing_model`, `BaseRiskHook`/`MarginDeleveragingHook`, `tax_ledger`), rolling/expanding/purged splitters, `CPCVSplitter` & `PBOEvaluator`, 4 transaction cost models, `PerformanceAttributor` (incl. `tax_drag`/`short_borrow_drag`), `MetricsTearSheet`, `MultiStrategyComparator`, and `BenchmarkArena`. |
| **Simulation** | `pyalloq-simulation` | `pyalloq-core` | 8 stochastic & generative scenario engines producing 3D `(M, T, N)` `ScenarioMarketData`, `FactorBackcastImputer`, Meucci `EntropyPooler` + `ViewBuilder`, and `ScenarioEvaluator`. |
| **Visualization** | `pyalloq-viz` | `pyalloq-core`, `pyalloq-backtest`, `pyalloq-simulation` | Dark/light Plotly themes, specialized plotters (allocation, comparison, contagion, multi-period, regime, robustness, simulation, agentic), and 7 `BaseTearSheet` HTML dashboards including `AgentTearSheet`. |
| **Agentic Orchestration** | `pyalloq-agents` | `pyalloq-core`, `pyalloq-simulation`, `pyalloq-backtest` | BYOM LLM adapters (`OpenAICompatibleAdapter`, native vendor SDKs), PiT causal gate & SQLite WAL `ReplayCache`, BL/Entropy/NewsGraph translators, Sensible Screener & Bounded Debate, Contest/Retrieval/Regime routers, TradeLens/CBS/Ledoit-Wolf evaluation, and Phase 4 sandboxed code evolution (`EvolutionEngine`). |
| **SDK Umbrella** | `pyalloq` | All workspace packages | `pyalloq.classical` (optimizers, return/cov/BL/relevance/Hawkes estimators), `pyalloq.ml` (HRP, Spectral HRP, HERC, NCO, B-HRP), `pyalloq.dl` (SetTransformer, STGAT, IPMO/DFL, JEPA, ApolloPFN/TimesFM/Timestral, Neural SDE), `pyalloq.rl` (POMDP/Meta envs, SB3 & SetTransformer PPO, Exploratory MV, Deep Hedging, Regime Gates), and `pyalloq.arena` (`build_unified_arena`). |

!!! tip "Optional Extras for Deep Learning & RL"
    Core classical, ML, backtest, simulation, and visualization components require only standard scientific Python (`numpy`, `pandas`, `scipy`, `cvxpy`, `scikit-learn`, `plotly`). Heavy deep learning and RL frameworks are isolated behind optional extras: `pyalloq[dl]` (`torch`, `timesfm`), `pyalloq[rl]` (`gymnasium`, `stable-baselines3`), or `pyalloq[all-ml]`. Even without `gymnasium` or `stable-baselines3`, `pyalloq.rl` provides pure-NumPy/PyTorch fallbacks.

---

## Layered Architecture

Every strategy in PyAlloq moves through **six horizontal layers**. Because each layer communicates exclusively through `MarketData`, `ScenarioMarketData`, and typed result objects, you can mix paradigms freely (e.g., feeding `pyalloq-features` rough signatures into a `pyalloq.dl` foundation model view generator, solving with a `pyalloq.classical` Wasserstein DRO allocator, wrapping it in a `ConformalSafetyGateAllocator`, and evaluating it in `WalkForwardEngine` and `ParallelMonteCarloEngine`).

```mermaid
flowchart TB
    L1["Layer 1: Data Ingestion (pyalloq-data-connector)\nBaseDataClient -> MarketData(prices, features, future_features, cross_sectional)"]
    L2["Layer 2: Feature & Regime Engineering (pyalloq-features)\nPointInTimeAligner -> TemporalFeaturePipeline (DAG, ASSET/MACRO/RELATIONAL) -> Governance & CausalLeakageAuditor"]
    L3["Layer 3: Estimation, Views & Scenarios (pyalloq.classical / dl / simulation)\nBaseReturnEstimator | BaseCovarianceEstimator | BaseViewGenerator | BaseScenarioGenerator"]
    L4["Layer 4: Allocation, Meta-Ensembling & Safety Gates (pyalloq.classical / ml / dl / rl)\nBaseAllocator -> StrategyPipeline -> EnsembleAllocator / RegimeSwitchingAllocator -> ConformalSafetyGate / DiscreteShareAllocator"]
    L5["Layer 5: Backtesting, Multiverse Simulation & Validation (pyalloq-backtest / core / simulation)\nWalkForwardEngine | ParallelMonteCarloEngine | EntropyPooler | CPCVSplitter & PBOEvaluator | PerformanceAttributor"]
    L6["Layer 6: Interactive Reporting (pyalloq-viz)\nAllocationTearSheet | ComparisonTearSheet | SimulationTearSheet | RobustnessTearSheet | MacroRegimeTearSheet | MultiPeriodTearSheet"]

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

---

## Core Contracts & Base Interfaces

All swappable components inherit from an abstract base class with a single, narrow responsibility:

| Interface | Package | Primary Method Signature | Output Contract |
|-----------|---------|--------------------------|-----------------|
| `BaseDataClient` | `pyalloq_data_connector.base` | `fetch_raw_data(tickers, start_date, end_date)` / `get_market_data(...)` | `MarketData` |
| `BaseExogenousClient` | `pyalloq_data_connector.exogenous_base` | `fetch(start, end, tickers=...)` | `ExogenousDataset` (bitemporal `observation_date`, `release_timestamp`) |
| `BaseEntityMapper` | `pyalloq_data_connector.mappers` | `resolve(raw_df, id_col=..., as_of_col=...)` | Entity-resolved DataFrame |
| `BaseFinancingModel` | `pyalloq_core.financing` | `calculate_daily_financing(weights, risk_free_rate=..., ...)` | `FinancingBreakdown` (`borrow_cost`, `short_rebate`, `margin_interest`) |
| `BaseRiskHook` | `pyalloq_backtest.risk` | `evaluate(weights, portfolio_state=..., peak_nav=...)` | `RiskHookAction` (optional deleveraging + liquidation cost multiplier) |
| `BaseFeatureTransformer` | `pyalloq_features.core.base` | `fit(data)` / `transform(data)` | `MarketData` (enriched `features`) |
| `BaseReturnEstimator` | `pyalloq_core.interfaces` | `estimate(data, **kwargs)` | `pd.Series` (annualized expected returns, indexed by asset) |
| `BaseCovarianceEstimator` | `pyalloq_core.interfaces` | `estimate(data, **kwargs)` | `pd.DataFrame` (annualized \(N \times N\) PSD covariance) |
| `BaseViewGenerator` | `pyalloq_core.interfaces` | `generate(data, **kwargs)` | `tuple[pd.DataFrame, pd.Series, pd.DataFrame]` — `(P, Q, Omega)` |
| `BaseRegimeDetector` | `pyalloq_core.interfaces` | `fit(data)` / `detect(data, refit=True)` | `RegimeState` (`probs`, `hard_state`, `confidence`) |
| `BaseAllocator` | `pyalloq_core.interfaces` | `allocate(data, cov_matrix, expected_returns=None, **kwargs)` | `OptimizationResult` (or `MultiPeriodOptimizationResult`) |
| `BaseMetaWeightingStrategy` | `pyalloq_core.meta` | `compute_meta_weights(expert_returns, current_meta_weights=None, **kwargs)` | `np.ndarray` (\(\alpha_t \in \Delta^K\)) |
| `BaseScenarioGenerator` | `pyalloq_core.interfaces` | `fit(data)` / `generate(n_paths, horizon)` | `ScenarioMarketData` (`(M, T, N)` tensors) |
| `BaseScenarioEstimator` | `pyalloq_core.interfaces` | `estimate_scenarios(data, n_paths=250, horizon=20, refit=True)` | `ScenarioMarketData` |
| `BaseWindowSplitter` | `pyalloq_backtest.splitters` | `split(data, rebalance_dates)` | `Generator[tuple[pd.Timestamp, MarketData]]` |
| `BaseCostModel` | `pyalloq_backtest.costs` | `calculate_costs(weights_delta, features_slice=None)` | `float \| pd.Series \| torch.Tensor` |
| `BasePolicyNetwork` | `pyalloq.dl.layers.fragility_kkt` | `forward(x, w_current=None)` / `predict_from_obs(obs)` | `torch.Tensor` (target weights) |
| `BaseRLAgent` | `pyalloq.rl.agents.base` | `fit(total_timesteps)` / `predict(obs, deterministic=True)` | `tuple[np.ndarray, Any]` |
| `BaseRewardFunction` | `pyalloq.rl.rewards.functions` | `compute(net_return, gross_return, turnover, transaction_cost, ...)` | `float` |
| `BaseTearSheet` | `pyalloq_viz.tearsheets.base` | `get_kpis()` / `get_component_figures(theme)` / `to_figure(theme)` | `dict[str, str]`, `list[go.Figure]`, HTML |

---

## Architectural Invariants

Four design invariants hold across the entire SDK:

### 1. Point-in-Time (PIT) Slicing & Execution Timing
- `MarketData.validate_alignment()` enforces that every DataFrame in `features` shares the exact `DatetimeIndex` of `prices`, while separating `ASSET` (\(T \times N\)), `MACRO` (\(T \times K\)), and sparse `RelationalTensor` (`RELATIONAL`, \(T \times N \times N\)) contracts via `FeatureMeta`.
- `DecisionClock` and `PointInTimeAligner` enforce bitemporal release cutoffs (`release_timestamp <= decision_timestamp`) and emit paired `*_age_days` staleness channels, while `TemporalFeaturePipeline.run()` and `CausalLeakageAuditor` guard against in-sample fit and prefix-truncation leakage.
- `MarketData.slice_time(end_date, lookback=None, horizon_steps=0)` strictly truncates `prices`, `features`, and `relational_features` at `end_date`. Only explicitly declared **known-future covariates** in `MarketData.future_features` (such as calendar events or scheduled earnings dates) may extend up to `horizon_steps` past `end_date`.
- `MarketDataset(allow_ragged=True)` computes Point-in-Time tradability masks \(M_t \in \{0, 1\}^N\) strictly inside `[idx, idx + lookback_window)` without inspecting the target window `y`, and avoids backward-filling pre-IPO prices.
- `PITOptionsMFIVTransformer` filters option chains strictly on `quote_timestamp <= decision_timestamp`.
- In `WalkForwardEngine`, weights use only past data. Trades are assumed to fill at that day's close.

### 2. Dual-Role Composability
Several components intentionally implement **two** interfaces so they can slot into multiple parts of a pipeline without adapter boilerplate:
- `ApolloPFNReturnEstimator`, `EnsembleReturnEstimator`, and `NeuralSDEEstimator` inherit from both `BaseReturnEstimator` and `BaseScenarioEstimator` — use them to supply expected returns to Markowitz/DRO, or to generate full 3D `(M, T, N)` scenarios for `StochasticScenarioMPCAllocator` or `ParallelMonteCarloEngine`.
- `ConformalPIDCalibrator` and `AssetSpecificJumpViewGenerator` inherit from both `BaseReturnEstimator` and `BaseViewGenerator` — use them directly as a return estimator or plug them into `BlackLittermanReturnEstimator(view_generator=...)`.
- `SparseJumpModelDetector` and `ContinuousJumpModelDetector` inherit from both `BaseRegimeDetector` and `BaseFeatureTransformer` — run them inside `FeaturePipeline` to attach `regime_probs` / `regime_state` features, or pass them directly into `RegimeSwitchingAllocator`.

### 3. Decorator / Wrapper Allocators
Higher-order allocators implement `BaseAllocator` while wrapping one or more child `BaseAllocator` instances:
- `EnsembleAllocator` blends \(K\) child allocators via online meta-weighting (`pyalloq_core.meta`) with pre-TCA internal trade crossing.
- `RegimeSwitchingAllocator` blends \(K\) regime-specific child allocators using soft regime probabilities from any `BaseRegimeDetector`.
- `ConformalKellyOverlay` and `ConformalSafetyGateAllocator` wrap any base allocator to enforce distribution-free finite-sample tail risk, volatility, turnover, and leverage certificates.
- `HierarchicalMetaRLAllocator` dynamically blends \(K\) child allocators using a trained Meta-RL policy (or switching-cost OLO fallback).

Because every wrapper still returns an `OptimizationResult` through `BaseAllocator.allocate()`, they can be nested arbitrarily (e.g., `ConformalSafetyGateAllocator(base_allocator=EnsembleAllocator([...]))`) and passed directly into `StrategyPipeline`.

### 4. Differentiable & Backtest Cost Parity
`TorchCostAdapter` wraps any `pyalloq_backtest.costs.BaseCostModel` (`FlatBpsCostModel`, `ProportionalSpreadCostModel`, `AlmgrenChrissCostModel`, `CompositeCostModel`) inside PyTorch losses (`SharpeLoss`, `DeepHedgingTrajectoryTrainer`), ensuring that neural policies optimize against the exact same friction model used during out-of-sample evaluation in `WalkForwardEngine`.
