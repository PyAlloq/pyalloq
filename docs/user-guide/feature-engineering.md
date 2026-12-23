# Feature Engineering

`pyalloq-features` transforms heterogeneous, multi-frequency market data—daily OHLCV bars, options surfaces, macro releases, CFTC positioning, SEC filings, and unstructured text—into strictly **Point-in-Time (PiT)**, stationary signals inside [`MarketData`](../api/core.md#pyalloq_core.data.MarketData).

Rather than maintaining a flat list of indicators, the package is organized by **data modality**, **mathematical role**, and **shape scope**, making the same pipeline reusable across classical convex allocators (`pyalloq.classical`), deep learning (`pyalloq.dl`), reinforcement learning (`pyalloq.rl`), and multi-agent screening (`pyalloq-agents`).

---

## Architecture Overview

```mermaid
flowchart LR
    RAW["Raw Sources (OHLCV, Options, Macro, COT, EDGAR, News)"] --> ALIGN["PointInTimeAligner & EventScheduleAligner"]
    ALIGN --> MERGE["MultiFrequencyFeatureMerger (*_age_days)"]
    MERGE --> DAG["TemporalFeaturePipeline (DAG & ComputeContext)"]
    DAG --> MATH["OHLCV & Modality Transformers"]
    MATH --> SCALE["Causal Scalers & Cross-Sectional Normalizers"]
    SCALE --> GOV["Governance (Rank-IC, Clustered MDA, Orthogonalize, Prune)"]
    GOV --> AUDIT["CausalLeakageAuditor & FeatureDiagnostics"]
    AUDIT --> VIEWS["Role & Scope Views (classical, dl, rl, agents)"]
```

---

## Seven-Category Feature Taxonomy

| Category | Core Transformers | Primary Roles | Typical Downstream Consumers |
| --- | --- | --- | --- |
| **Price, Volume & Microstructure** | `FractionalDiffTransformer`, `LiquidityMicrostructureTransformer`, `RealizedVolatilityAndSemivarianceTransformer`, `CausalMiniRocketTransformer`, `EntropyTransformer`, `CausalDenoisingTransformer`, `IBSAndTSMOMTransformer`, `LogSignatureTransformer`, `TechnicalIndicator` | `ALPHA`, `RISK`, `LIQUIDITY`, `COST` | `pyalloq.rl`, `BaseReturnEstimator`, Almgren-Chriss TCA |
| **Cross-Sectional & Network / Graph** | `CrossSectionalRank`, `RankGaussTransformer`, `SectorNeutralizer`, `AbsorptionRatioTransformer`, `MarchenkoPasturExcessTransformer`, `GraphCentralitySpilloverTransformer`, `CointegrationOUTransformer` | `ALPHA`, `RISK`, `REGIME`, `RELATIONAL` | GNNs / Set Transformers, HRP/HERC distance matrices, Regime gates |
| **Derivatives & Forward-Looking** | `PITOptionsMFIVTransformer`, `VarianceRiskPremiumTransformer`, `DealerGEXAndOITransformer` | `RISK`, `REGIME`, `ALPHA` | `ImpliedCovarianceEstimator`, Black-Litterman \(\Omega\), CVaR / DRO |
| **Macro, Rates & Cross-Asset** | `YieldCurveNelsonSiegelTransformer`, `CreditAndCrossAssetTransformer`, `MacroSurpriseTransformer`, `SparseJumpModelDetector`, `ContinuousJumpModelDetector` | `REGIME`, `CONTEXT`, `RISK` | `TimesFM` covariates, `EnsembleAllocator`, `POMDPPortfolioEnv` |
| **Positioning & Institutional Flow** | `COTPositioningTransformer`, `CrowdingAndFlowTransformer` | `REGIME`, `ALPHA`, `RISK` | `COTReversalEstimator`, crowding penalties, risk-budget scaling |
| **Fundamentals & Corporate Events** | `FundamentalQualityValueTransformer`, `EventDecayKernelTransformer` | `ALPHA`, `EVENT`, `STALENESS` | Factor estimators, `pyalloq-agents` screening |
| **Unstructured Text & Attention** | `FilingDriftTransformer`, `AttentionAndDisagreementTransformer`, `CompressedEmbeddingTransformer` | `CONTEXT`, `RISK`, `EVENT`, `ALPHA` | `pyalloq-agents`, `pyalloq.dl` (`TFT` / `TimesFM`), Black-Litterman \(\Omega\) |

---

## Three-Tier Feature Shape Contract & Metadata

Every feature emitted into [`MarketData`](../api/core.md#pyalloq_core.data.MarketData) carries a [`FeatureMeta`](../api/core.md#pyalloq_core.features.FeatureMeta) descriptor specifying its shape scope and semantic role:

1. **Three `FeatureScope` tiers** (`pyalloq_core.features.FeatureScope`):
   - `ASSET` (\(T \times N\)): stored in `data.features[key]` as a `pd.DataFrame` indexed by dates and aligned to `data.assets`.
   - `MACRO` (\(T \times K\)): broadcast/global state (e.g., yield-curve factors, VIX, Absorption Ratio, HY–IG OAS) stored in `data.features[key]` as a `pd.DataFrame` with 1 or \(K\) columns without premature \(T \times N\) duplication.
   - `RELATIONAL` (\(T \times N \times N\)): pairwise dynamic graphs (e.g., Diebold-Yilmaz spillover, supply-chain adjacency, rolling correlation Laplacians) stored in `data.relational_features[key]` as a sparse-first [`RelationalTensor`](../api/core.md#pyalloq_core.features.RelationalTensor).
2. **Semantic `FeatureRole` tags** (`pyalloq_core.features.FeatureRole`): `ALPHA`, `RISK`, `REGIME`, `LIQUIDITY`, `COST`, `STALENESS`, `EVENT`, `CONTEXT`, `RELATIONAL`.
3. **Metadata attributes**: `source`, `frequency`, `is_causal`, `requires_fit`, `staleness_key`, `dependencies`, and `tags`.

---

## Core Orchestration: `TemporalFeaturePipeline` & `ComputeContext`

[`TemporalFeaturePipeline`](../api/features.md#pyalloq_features.core.TemporalFeaturePipeline) replaces linear-only pipelines with a **dependency-resolved DAG**:

- Each transformer declares `requires: tuple[str, ...]`, `produces: tuple[str, ...]`, `scope: FeatureScope`, `role: FeatureRole`, and `requires_fit: bool`.
- `resolve_order()` topologically sorts registered steps (raising `MissingDependencyError` or `CyclicDependencyError` on invalid graphs).
- **`ComputeContext`** caches intermediate heavy computations (such as rolling log-returns, covariance matrices, or eigendecompositions) keyed by input signatures across a single pipeline pass so multiple downstream transformers do not recompute them.
- **Anti-leakage execution phases**:
  - `split_phases()` separates strictly online/stateless prefix steps (`requires_fit == False`) from stateful suffix steps (`requires_fit == True`).
  - `run(data, allow_in_sample_fit=False)` enforces causal discipline: stateful pipelines require `.fit(train_data)` on training folds before `.transform(eval_data)` (raising `InSampleFitError` or `UnfittedTransformerError` otherwise).
- **Consumer-targeted projection**:
  - `view_for(data, target)` projects `data.features` to subsets tailored for `"classical"`, `"dl"`, `"rl"`, or `"agents"`.
  - `project_view(data, roles=..., scopes=..., include_staleness=True)` performs fine-grained filtering by role and scope.

```python
from pyalloq_features import (
    TemporalFeaturePipeline,
    FractionalDiffTransformer,
    LiquidityMicrostructureTransformer,
    IBSAndTSMOMTransformer,
    RollingZScoreScaler,
)

pipe = TemporalFeaturePipeline([
    FractionalDiffTransformer(d=0.4, auto_calibrate=True),
    LiquidityMicrostructureTransformer(window=20),
    IBSAndTSMOMTransformer(horizons=(21, 63, 126)),
    RollingZScoreScaler("tsmom_21d", window=63),
])

# Strictly online prefix vs. stateful suffix
online_pipe, stateful_pipe = pipe.split_phases()

# Fit on training split only, then transform test split
pipe.fit(train_data)
test_features = pipe.transform(test_data)

# Project tailored views for downstream modules
rl_view = pipe.view_for(test_features, target="rl")
dl_view = pipe.view_for(test_features, target="dl")
```

!!! note
    The legacy alias `FeaturePipeline` remains exported as a direct alias of `TemporalFeaturePipeline` for backward compatibility.

---

## Strict Point-in-Time Alignment & Multi-Frequency Merging

Irregular or delayed releases (macro prints, Tuesday-snapshot / Friday-release CFTC COT reports, UTC `acceptanceDateTime`-anchored SEC EDGAR filings, scheduled earnings) cannot be naively forward-filled across observation dates.

- **[`DecisionClock`](../api/core.md#pyalloq_core.clock.DecisionClock)**: Normalizes timestamps and resolves exact exchange close cutoffs (e.g., `market_close="16:00"`, `tz="America/New_York"`, `availability_lag_minutes`) via `is_visible(published_at, decision_ts)`.
- **[`PointInTimeAligner`](../api/features.md#pyalloq_features.aligners.pit.PointInTimeAligner)**: Performs bitemporal backward as-of joins (`release_timestamp <= decision_timestamp`) with optional max-staleness cutoffs and paired `*_age_days` emission.
- **[`EventScheduleAligner`](../api/features.md#pyalloq_features.aligners.pit.EventScheduleAligner)**: Computes deterministic pre/post-event windows (days-to-next and days-since-last known events such as FOMC meetings or earnings releases).
- **[`MultiFrequencyFeatureMerger`](../api/features.md#pyalloq_features.transformers.mergers.MultiFrequencyFeatureMerger)**: Pipeline transformer that aligns heterogeneous external series (asset-level or broadcast macro) onto `data.prices.index` and automatically registers paired `STALENESS` (`*_age_days`) channels so `dl`/`rl` models know whether a fundamental or COT print is 1 day or 75 days old.

```python
from pyalloq_core import DecisionClock
from pyalloq_features import PointInTimeAligner, MultiFrequencyFeatureMerger

clock = DecisionClock(market_close="16:00", tz="America/New_York")
cpi_aligner = PointInTimeAligner(
    raw_df=cpi_releases_df,
    value_cols="cpi_yoy",
    release_col="release_timestamp",
    clock=clock,
    emit_age=True,
    max_staleness_days=90.0,
)
merger = MultiFrequencyFeatureMerger([cpi_aligner])
```

---

## OHLCV-Native Mathematical Transformers

### Stationarity with Memory (`stationarity.py`)

Standard log-returns (\(d = 1\)) remove unit roots at the cost of erasing long-term memory, while raw prices (\(d = 0\)) are non-stationary. **`FractionalDiffTransformer`** applies Fixed-Width Window Fractional Differentiation (FFD):

$$w_k = -w_{k-1} \frac{d - k + 1}{k}, \qquad \tilde{x}_t = \sum_{k=0}^{L} w_k x_{t-k}$$

Set `auto_calibrate=True` to search `d_grid` for the minimum differentiation order \(d^*\) passing `adf_test_stat(series, max_lags=...)` without look-ahead.

### Microstructure, Liquidity & Semivariance (`microstructure.py`)

Because `pyalloq` models execution cost via Almgren-Chriss impact, feeding execution-aware state signals lets allocators reduce risk ahead of liquidity droughts:

- **`LiquidityMicrostructureTransformer`**:
  - **Amihud Illiquidity**: \(\vert r_t \vert / \text{DollarVolume}_t\) averaged over a rolling `window`.
  - **Roll Effective Spread Proxy**: \(2 \sqrt{\max(0, -\operatorname{Cov}(\Delta p_t, \Delta p_{t-1}))}\).
  - **Corwin-Schultz High-Low Spread Estimator**: Closed-form bid-ask spread estimate from 1-day and 2-day High/Low ranges.
  - **VPIN Proxy**: Volume-Synchronized Probability of Informed Trading using signed/imbalanced buy vs. sell volume (or bulk-volume classification when directional columns are absent).
- **`RealizedVolatilityAndSemivarianceTransformer`**:
  - Upside and downside realized semivariance (\(RS^+ = \sum r_t^2 \mathbf{1}_{r_t > 0}\), \(RS^- = \sum r_t^2 \mathbf{1}_{r_t < 0}\)) plus Parkinson and Garman-Klass OHLC range volatility estimators.

### Causal Signal Processing (`signal_processing.py`)

- **`CausalMiniRocketTransformer`**: Multi-dilation causal 1D convolutions over returns or prices computing bounded Proportion of Positive Values (PPV) statistics over `ppv_window`, avoiding batch-level leakage via `bias_mode="rolling_median"` or training-fold `"fitted"` biases.
- **`EntropyTransformer`**: Rolling Approximate Entropy (`ApEn`), Sample Entropy (`SampEn`), and Permutation Entropy quantifying regime predictability vs. noise.
- **`CausalDenoisingTransformer`**: Causal Maximal Overlap Discrete Wavelet Transform (MODWT, `"haar"` or `"db4"`, zero right-edge boundary padding leakage) multi-resolution band energies and one-sided causal Hodrick-Prescott (`hp_lambda`, `hp_window`) trend/cycle decomposition.
- **`IBSAndTSMOMTransformer`**: Internal Bar Strength (\(\text{IBS} = (C - L) / (H - L)\)) mean-reversion signal paired with volatility-scaled multi-horizon Time-Series Momentum (TSMOM) across configurable lookbacks `horizons=(21, 63, 126, 252)`.

### Technical Indicators (`technical.py`)

**`TechnicalIndicator`** wraps TA-Lib indicators causally (using only past observations). `TA-Lib` is an **optional extra** (`pip install pyalloq-features[talib]`) imported lazily when `TechnicalIndicator` runs, so core OHLCV workflows run with pure NumPy/SciPy when C extensions are unavailable:

```python
from pyalloq_features import TechnicalIndicator

rsi = TechnicalIndicator(indicator="RSI", timeperiod=14)
result = rsi.fit_transform(market_data)
```

### Rough Path Signatures & Regime Jump Models (`rough_signatures.py`, `regimes/jump_models.py`)

- **`LogSignatureTransformer`** & **`LiftedHestonRoughVolTransformer`**: Multi-level path signatures capturing lead-lag and non-linear path geometry, plus rough-volatility proxies (\(H \approx 0.1\)).
- **`SparseJumpModelDetector`**, **`ContinuousJumpModelDetector`**, and **`extract_jump_regime_features`**: Statistical jump models separating persistent market regimes (calm, stressed, crash) without look-ahead when fit on training windows.

---

## Spectral, Network, Cointegration & Interaction Transformers

- **Systemic Fragility (`spectral.py`)**:
  - **`AbsorptionRatioTransformer`** (`FeatureScope.MACRO`): Rolling fraction of total universe variance absorbed by the top-\(k\) PCA eigenvectors:

    $$\text{AR}_t = \frac{\sum_{i=1}^{k} \lambda_i}{\sum_{j=1}^{N} \lambda_j}$$

  - **`MarchenkoPasturExcessTransformer`** (`FeatureScope.MACRO`): Ratio of the largest empirical eigenvalue \(\lambda_{\max}\) to the random-matrix Marchenko-Pastur upper bound \(\lambda_+ = \sigma^2 (1 + \sqrt{N/T})^2\), signaling correlation breakdowns and systemic fragility.
- **Pairwise Network & Spillover (`network.py`)**:
  - **`GraphCentralitySpilloverTransformer`**: Computes rolling Diebold-Yilmaz generalized variance-decomposition spillover matrices stored as a [`RelationalTensor`](../api/core.md#pyalloq_core.features.RelationalTensor) in `data.relational_features`, along with node-level asset centrality vectors (`ASSET` scope).
- **Mean Reversion (`cointegration.py`)**:
  - **`CointegrationOUTransformer`**: Rolling cross-asset spread cointegration residuals and Ornstein-Uhlenbeck \(Z\)-scores and half-lives for relative-value strategies.
- **Regime-Conditioned Interactions (`interactions.py`)**:
  - **`InteractionTransformer`** + **`InteractionSpec`**: Applies algebraic interactions (`"mul"`, `"div"`, `"inv_mul"`, `"diff"`, `"regime_gate"`) across existing `ASSET` and `MACRO` channels—such as `Momentum × (1 / ApEn)` or `Value × CreditSpreadZScore`—giving linear and convex estimators non-linear expressiveness without neural networks.

---

## Modality Adapters

When optional external feeds are attached in `data.features` or `DocumentCorpus`, specialized transformers compute standardized features and propagate `STALENESS` metadata:

| Module | Transformers | Output Signals |
| --- | --- | --- |
| `transformers/alternative.py` | `PITOptionsMFIVTransformer` | Point-in-time Model-Free Implied Volatility (MFIV) surface level, slope, and curvature |
| `transformers/derivatives.py` | `VarianceRiskPremiumTransformer`, `DealerGEXAndOITransformer` | Variance Risk Premium (\(\text{IV}^2 - \text{RV}^2\)), Dealer Gamma Exposure (`GEX`), Put/Call OI ratios |
| `transformers/macro.py` | `YieldCurveNelsonSiegelTransformer`, `CreditAndCrossAssetTransformer`, `MacroSurpriseTransformer` | Nelson-Siegel yield-curve Level/Slope/Curvature + 10Y–2Y spread; HY–IG credit OAS, DXY/Copper-Gold ratios; ALFRED/macro surprise & `*_age_days` |
| `transformers/positioning.py` | `COTPositioningTransformer`, `CrowdingAndFlowTransformer` | Weekly CFTC COT Net Spec %, 3Y COT Index (CTA vs. Commercials), short interest %, days-to-cover, 13F crowding, ETF creation/redemption flows |
| `transformers/fundamentals.py` | `FundamentalQualityValueTransformer`, `EventDecayKernelTransformer` | FCF yield, accruals, gross profitability, Altman Z, SUE, analyst revision breadth/dispersion, exponential event-decay kernels around earnings/FOMC/M&A |
| `transformers/text.py` | `TextEmbedder`, `FilingDriftTransformer`, `AttentionAndDisagreementTransformer`, `CompressedEmbeddingTransformer` | 10-K/10-Q Risk-Factor cosine/Jaccard drift ("Lazy Prices"), abnormal mention velocity, cross-source sentiment disagreement, causal PCA-compressed embeddings (`TextEmbedder` protocol for user-supplied dense embedders such as FinBERT or sentence-transformers) |

---

## Causal Scalers & Cross-Sectional Normalizers

- **Cross-Sectional (`transformers/cross_sectional.py`)**:
  - **`CrossSectionalRank`**: Maps cross-sectional values at each timestamp \(t\) into normalized percentiles.
  - **`RankGaussTransformer`**: Cross-sectional rank followed by inverse normal CDF (\(\Phi^{-1}\)) mapping, eliminating extreme outliers cleanly.
  - **`SectorNeutralizer`**: Subtracts sector/group means (or standardizes within sectors) using `data.cross_sectional`.
- **Temporal Scalers (`scalers/rolling.py`, `scalers/stationary.py`)**:
  - **`RollingZScoreScaler`** and **`RollingRobustScaler`** (median / IQR): Purely backward-looking window normalization (`requires_fit=False`).
  - **`ExpandingZScoreScaler`**: Expanding (or exponentially weighted) causal moments over history.
  - **`CausalWinsorizer`** (`requires_fit=False`): Strictly causal rolling quantile winsorizer that clips tail outliers using backward-looking quantile bounds.

---

## Governance, Pruning & Diagnostics

Once multi-horizon, MiniRocket, macro, derivatives, and text channels are combined, feature dimensionality can easily exceed thousands of signals. The `governance` and `diagnostics` layers prune redundancy and audit causality before features reach allocators or policies:

- **Causal Selection (`governance/selectors.py`)**:
  - **`RollingRankICSelector`** (`requires_fit=True`): Scores features by rolling Spearman Rank Information Coefficient against forward returns inside training data only and retains the top-\(k\) or statistically consistent channels.
  - **`ClusteredMDASelector`** (`requires_fit=True`): Hierarchically clusters correlated features (e.g., 21d/63d/126d momentum variants) before computing Mean Decrease Accuracy so collinear groups do not dilute importance.
- **Orthogonalization & Pruning (`governance/orthogonalize.py`, `governance/pruning.py`)**:
  - **`CausalOrthogonalizer`** (`requires_fit=True`): Learns Gram-Schmidt / PCA whitening projections strictly on training data to produce orthogonal factors.
  - **`RedundancyPruner`** (`requires_fit=True`): Drops near-duplicate channels exceeding a correlation threshold while respecting `FeatureRole` priorities.
- **Leakage & Quality Audits (`diagnostics/leakage.py`, `diagnostics/quality.py`)**:
  - **`CausalLeakageAuditor`**: Executes prefix-truncation invariance tests at fractional cutoffs (`cutoffs=(0.5, 0.75)`), future perturbation invariance checks (`check_perturbation=True`), and relational tensor causality checks (`check_relational=True`), verifying outputs match within tolerance (`rtol`, `atol`) (`LeakageAuditReport`, `LeakageViolation`).
  - **`FeatureDiagnostics`**: Evaluates `nan_fraction`, `coverage`, Spearman `mean_ic` / `ic_std` / `ic_ir`, `autocorr_lag1`, `turnover_proxy`, staleness (`median_age_days`, `p95_age_days`), `max_abs_corr`, and `vif` via `.evaluate(data, horizon=5)` (`FeatureDiagnosticsReport` with `.to_dataframe()` and `.flagged_features(...)`).

```python
from pyalloq_features import CausalLeakageAuditor, FeatureDiagnostics

audit = CausalLeakageAuditor().audit(online_pipe, market_data, atol=1e-6)
assert audit.passed, audit.summary()

report = FeatureDiagnostics().evaluate(test_features, horizon=5)
df_quality = report.to_dataframe()
flagged = report.flagged_features(max_vif=10.0)
```

---

## End-to-End Presets & Downstream Integration

`pyalloq_features.presets` ships curated starting pipelines aligned to each modeling paradigm:

| Preset | Default Stack | Downstream Target |
| --- | --- | --- |
| `make_classical_feature_pipeline(...)` | `FractionalDiffTransformer` + `IBSAndTSMOMTransformer` + `LiquidityMicrostructureTransformer` + `RealizedVolatilityAndSemivarianceTransformer` + `AbsorptionRatioTransformer` + `MarchenkoPasturExcessTransformer` + optional `SectorNeutralizer` & `RankGaussTransformer` + optional governance (`RedundancyPruner`, `RollingRankICSelector`) | `pyalloq-backtest` (`WalkForwardEngine`), `pyalloq.classical` |
| `make_dl_feature_pipeline(...)` | Purely causal-online stack: `FractionalDiffTransformer` + `CausalDenoisingTransformer` + `IBSAndTSMOMTransformer` + `LiquidityMicrostructureTransformer` + `RealizedVolatilityAndSemivarianceTransformer` + `LogSignatureTransformer` + `AbsorptionRatioTransformer` + `MarchenkoPasturExcessTransformer` + `RollingRobustScaler` | `MarketDataset(..., separate_macro=True)` |
| `make_rl_feature_pipeline(...)` | Compact stationary state stack: `IBSAndTSMOMTransformer` + `LiquidityMicrostructureTransformer` + `RealizedVolatilityAndSemivarianceTransformer` + `EntropyTransformer` + `AbsorptionRatioTransformer` + `MarchenkoPasturExcessTransformer` + `RollingRobustScaler` + optional `CausalOrthogonalizer(method="pca", n_components=...)` | `PortfolioGymEnv(..., feature_roles=..., max_state_features=...)`, `POMDPPortfolioEnv` |

See the consumer guides for integration details:

- [Backtesting (`WalkForwardEngine`)](backtesting.md) — pass `feature_pipeline=` to fit/transform strictly per walk-forward fold.
- [Deep Learning (`MarketDataset`)](deep-learning.md) — handle multi-column `MACRO` covariates, `separate_macro=True`, `feature_roles`, and `return_relational`.
- [Reinforcement Learning (`PortfolioGymEnv` / `POMDPPortfolioEnv`)](reinforcement-learning.md) — role-filtered observation vectors and `max_state_features` governance.
