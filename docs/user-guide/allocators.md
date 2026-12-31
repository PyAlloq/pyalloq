# Allocators

Allocators solve for optimal portfolio weights given market data, a covariance matrix, and optionally expected returns. All allocators implement `BaseAllocator` and can be dropped into any `StrategyPipeline`.

!!! tip "Not sure which allocator to pick?"
    Check the [Choosing a Strategy](../getting-started/choosing-a-strategy.md) decision guide or call `pyalloq.list_strategies()` in Python for a plain-English table of beginner, intermediate, and advanced presets.

---

## Classical Allocators

### Equal Weight, Inverse Volatility & Market Cap Baselines

PyAlloq provides four fast analytical baselines in `pyalloq.classical.optimizers.naive`:

- **`EqualWeightAllocator`**: Assigns identical weight \(1/N\) to every asset.
- **`InverseVolatilityAllocator`**: Assigns weights inversely proportional to standalone asset volatility \(w_i \propto 1/\sigma_i\) (ignoring cross-correlations).
- **`MarketCapWeightAllocator`**: Assigns weights proportional to `data.cross_sectional["market_cap"]` (or falls back to \(1/N\)).
- **`RandomAllocator`**: Samples simplex weights from a symmetric Dirichlet distribution.
- **`CustomWeightAllocator`**: Allocates user-supplied static weights (`dict`, `pd.Series`, `OptimizationResult`, or positional sequence) or a point-in-time `pd.DataFrame` weight schedule. By default (`normalize=False`), cash (`sum(w) < 1`), leverage (`sum(w) > 1`), and short weights (`w_i < 0`) are preserved.

\[
w_i^{\text{EW}} = \frac{1}{N}, \qquad w_i^{\text{IV}} = \frac{1/\sigma_i}{\sum_{j=1}^N 1/\sigma_j}, \qquad w_i^{\text{MCap}} = \frac{\text{MCap}_i}{\sum_{j=1}^N \text{MCap}_j}
\]

```python
import pyalloq as pq
from pyalloq import (
    CustomWeightAllocator,
    EqualWeightAllocator,
    InverseVolatilityAllocator,
    MarketCapWeightAllocator,
    StrategyPipeline,
)

pipeline_ew = StrategyPipeline(allocator=EqualWeightAllocator(tickers=data.assets))
pipeline_iv = StrategyPipeline(allocator=InverseVolatilityAllocator(tickers=data.assets))
pipeline_mc = StrategyPipeline(allocator=MarketCapWeightAllocator(tickers=data.assets))
pipeline_custom = StrategyPipeline(
    allocator=CustomWeightAllocator({"SPY": 0.6, "TLT": 0.4}, name="60/40")
)

# Or pass custom weights directly in pq.compare():
report = pq.compare(
    data,
    strategies={
        "My 60/40": {"SPY": 0.6, "TLT": 0.4},
        "Risk Parity": "risk_parity",
        "Equal Weight": "equal_weight",
    },
)
```

!!! tip "Use as baselines"
    Always include `EqualWeightAllocator` and `InverseVolatilityAllocator` as benchmarks in your backtest comparisons.

---

### Markowitz (`MarkowitzAllocator`)

Classical mean-variance optimizer supporting five objectives (`MIN_VOLATILITY`, `MAX_SHARPE`, `MAX_RETURN`, `EFFICIENT_RETURN`, `EFFICIENT_RISK`), institutional constraints, and efficient frontier tracing.

```python
from pyalloq import MarkowitzAllocator, ObjectiveFunction
```

=== "Min Volatility"
    Minimizes total portfolio variance with no expected return input needed.

    \[
    \min_w \; w^\top \Sigma w \quad \text{s.t.} \quad \mathbf{1}^\top w = 1,\; w \geq 0
    \]

    ```python
    allocator = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_VOLATILITY
    )
    ```

=== "Max Sharpe"
    Maximizes the Sharpe ratio using the homogenized Cornuéjols-Tütüncü / Tobin transformation. Requires expected returns.

    \[
    \max_w \frac{w^\top \mu - r_f}{\sqrt{w^\top \Sigma w}} \;\equiv\; \min_{y, \kappa \ge 0} \; y^\top \Sigma y \quad \text{s.t.} \quad (\mu - r_f)^\top y = 1,\; \mathbf{1}^\top y = \kappa
    \]

    ```python
    allocator = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MAX_SHARPE
    )
    pipeline = StrategyPipeline(
        allocator=allocator,
        returns_estimator=JamesSteinReturnEstimator(),
    )
    ```

    !!! note "All-Cash Fallback"
        When every asset's expected return is at or below the risk-free rate (for example, after a market drawdown), no risky mix beats holding cash. Rather than raising an error, `MarkowitzAllocator(objective=ObjectiveFunction.MAX_SHARPE)` moves to **100% cash** (all-zero asset weights with `status="ALL_CASH_FALLBACK"`), and `WalkForwardEngine` earns the risk-free rate for that period.

=== "Max Return (Utility)"
    Maximizes mean-variance utility, controlled by `risk_aversion` in `MarketData`.

    \[
    \max_w \; \mu^\top w - \lambda \cdot w^\top \Sigma w \quad \text{s.t.} \quad \mathbf{1}^\top w = 1,\; w \geq 0
    \]

    ```python
    allocator = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MAX_RETURN
    )
    ```

=== "Efficient Return & Efficient Risk"
    Target a specific expected return (`EFFICIENT_RETURN`) or volatility ceiling (`EFFICIENT_RISK`), or trace the entire **Efficient Frontier**:

    ```python
    # Minimize volatility subject to portfolio return >= 12%
    alloc_ret = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.EFFICIENT_RETURN,
        target_return=0.12,
    )

    # Maximize expected return subject to portfolio volatility <= 15%
    alloc_risk = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.EFFICIENT_RISK,
        target_volatility=0.15,
    )

    # Trace 20 portfolios along the Efficient Frontier
    frontier_results = alloc_ret.efficient_frontier(
        data, cov_matrix=cov, expected_returns=mu, n_points=20
    )
    ```

=== "Constraints (Bounds, Market-Neutral, Sectors, Turnover)"
    `MarkowitzAllocator` natively supports box bounds, dollar-neutrality, gross leverage limits, single-period turnover limits, L2 diversification regularization, and sector caps/floors:

    ```python
    constrained_allocator = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MAX_SHARPE,
        weight_bounds=(0.02, 0.35),                     # Per-asset min/max bounds
        market_neutral=False,                           # Set True for sum(w) == 0
        max_leverage=1.0,                               # L1 gross leverage ||w||_1 <= L
        max_turnover=0.40,                              # ||w - w_prev||_1 <= 0.40
        l2_gamma=0.01,                                  # L2 weight regularization
        sector_mapper={"AAPL": "Tech", "MSFT": "Tech", "JPM": "Finance"},
        sector_upper={"Tech": 0.50},
        sector_lower={"Finance": 0.15},
    )
    ```

#### Combinatorial Constraints (Cardinality, Buy-In & Trade Deadbands)

`MarkowitzAllocator`, `MeanCVaRAllocator`, and `CDaRAllocator` accept an optional `CombinatorialConstraintSpec` to enforce mixed-integer constraints **jointly inside the optimization** instead of relying on sub-optimal post-hoc rounding:

- **Hard Cardinality (`max_assets`, `min_assets`)**: Enforce \(\sum_i z_i \le K\) directly during optimization.
- **Semi-Continuous Buy-In Thresholds (`min_position`, `max_position`)**: Require any selected position to satisfy \(|w_i| \ge w_{\min}\) or be exact zero.
- **Trade Deadbands & Trade Counts (`min_trade`, `max_trades`)**: Skip rebalances smaller than `min_trade` relative to `current_weights` and cap the total number of traded names.

When a native MIQP solver (such as `SCIP` via `pip install pyalloq[mip]`, `GUROBI`, or `MOSEK`) is installed, quadratic combinatorial objectives solve directly in one branch-and-bound call. Without external solvers, PyAlloq automatically falls back to a built-in Duran–Grossmann Outer-Approximation solver (`HIGHS` master MILP + `CLARABEL` subproblems) and Dinkelbach parametric iterations for `MAX_SHARPE`. Discrete share and round-lot sizing stays decoupled in `DiscreteShareAllocator`.

```python
from pyalloq import CombinatorialConstraintSpec, MarkowitzAllocator, ObjectiveFunction

spec = CombinatorialConstraintSpec(
    max_assets=15,
    min_position=0.02,
    max_position=0.15,
    min_trade=0.01,
)
comb_alloc = MarkowitzAllocator(
    tickers=data.assets,
    objective=ObjectiveFunction.MAX_SHARPE,
    combinatorial_constraints=spec,
)
```

---

### Conditional Value-at-Risk & Drawdown (`MeanCVaRAllocator` & `CDaRAllocator`)

When asset returns exhibit fat tails or negative skewness, variance-based optimization underestimates tail risk. PyAlloq provides two single-period linear/conic downside risk allocators in `pyalloq.classical.optimizers.cvar`:

- **`MeanCVaRAllocator`**: Minimizes portfolio Expected Shortfall (\(\text{CVaR}_\beta\)) via the Rockafellar & Uryasev (2000) linear program (supports `MIN_CVAR`, `EFFICIENT_RETURN`, and `MAX_RETURN` objectives plus box bounds, market neutrality, turnover, and L2 regularization).
- **`CDaRAllocator`**: Minimizes Conditional Drawdown-at-Risk (\(\text{CDaR}_\beta\)) over the historical cumulative return path (Chekhlov, Uryasev & Zabarankin, 2005).

```python
from pyalloq import CDaRAllocator, MeanCVaRAllocator, ObjectiveFunction

# 95% CVaR minimization with 40% per-asset cap
cvar_allocator = MeanCVaRAllocator(
    tickers=data.assets,
    beta=0.95,
    objective=ObjectiveFunction.MIN_CVAR,
    weight_bounds=(0.0, 0.40),
)

# 90% Conditional Drawdown-at-Risk minimization
cdar_allocator = CDaRAllocator(
    tickers=data.assets,
    beta=0.90,
    weight_bounds=(0.0, 0.50),
)
```

---

### Wasserstein Distributionally Robust Optimization (`WassersteinDROAllocator`)

Optimizes portfolio weights against the **worst-case return distribution** \(\mathbb{Q}\) inside a Wasserstein ambiguity ball \(\mathcal{B}_{\varepsilon_t}(\hat{\mathbb{P}})\) centered at either historical returns (`MarketData`) or synthetic 3D trajectory tensors (`ScenarioMarketData`), optionally intersected with **Fonseca & Junca (2021) linear expected-value constraints** \(\mathbb{E}_{\mathbb{Q}}[G r] = q\):

- **`ObjectiveFunction.WASSERSTEIN_KELLY` (Li, 2023)**: Maximizes worst-case expected geometric log-growth \(\inf_{\mathbb{Q}} \mathbb{E}_{\mathbb{Q}}[\ln(1 + \eta r^\top w)]\) with optional fractional Kelly scaling `kelly_fraction`.
- **`ObjectiveFunction.WASSERSTEIN_CVAR` (Esfahani & Kuhn, 2018)**: Minimizes worst-case Conditional Value-at-Risk (\(\text{CVaR}_\beta\)) over the Wasserstein ball.
- **`ObjectiveFunction.WASSERSTEIN_MEAN_RISK`**: Maximizes worst-case expected return minus worst-case CVaR.
- **Geometry-Aware Ground Metrics (`ground_metric`)**: Supports `"mahalanobis"` (dual norm \(\|\Sigma^{1/2}(w - G^\top \lambda)\|_2\)), `"quantile_mahalanobis"` (Blanchet, Kang & Murthy 2019 anisotropic transport geometry calibrated to the Riemann Bar inter-decile spread \(q_{0.90} - q_{0.10}\) and negative Bowley skewness), `"l2"`, and `"l1"`.
- **Dynamic Optimal-Transport Radius (`radius_mode="regime_adaptive"`)**: Automatically scales \(\varepsilon_t = \varepsilon + \kappa \cdot W_2(\mathcal{N}_{\text{fast}}, \mathcal{N}_{\text{slow}})\) using `WassersteinRegimeGate`.

```python
import numpy as np
from pyalloq import ObjectiveFunction, WassersteinDROAllocator

# 1. Wasserstein-Kelly Portfolio with adaptive regime-shift radius
kelly_dro = WassersteinDROAllocator(
    tickers=data.assets,
    objective=ObjectiveFunction.WASSERSTEIN_KELLY,
    epsilon=0.005,
    ground_metric="mahalanobis",
    radius_mode="regime_adaptive",
    kelly_fraction=0.5,
)
res_kelly = kelly_dro.allocate(data)

# 2. Worst-Case Mean-CVaR with Fonseca & Junca (2021) expected-value view constraints
view_G = np.array([[1.0, -1.0, 0.0, 0.0]])  # Asset 0 outperforms Asset 1
view_q = np.array([0.0008])                 # by +8 bps/day in expectation
view_dro = WassersteinDROAllocator(
    tickers=data.assets,
    objective=ObjectiveFunction.WASSERSTEIN_MEAN_RISK,
    epsilon=0.005,
    view_matrix=view_G,
    view_targets=view_q,
)
res_view = view_dro.allocate(data)
```

---

### Risk Parity (`RiskParityAllocator`)

Equal Risk Contribution (ERC). Every asset contributes the same amount of marginal risk to the portfolio. No expected return input needed — purely covariance-driven.

\[
\min_y \; \frac{1}{2} y^\top \Sigma y - \sum_{i=1}^{N} \ln y_i \quad \text{s.t.} \quad y \geq 0
\]

Then normalize: \(w = y / \mathbf{1}^\top y\)

```python
from pyalloq.classical.optimizers.risk_parity import RiskParityAllocator

pipeline = StrategyPipeline(
    allocator=RiskParityAllocator(tickers=data.assets)
)
```

---

### Risk Budgeting (`RiskBudgetingAllocator`)

Generalization of Risk Parity where each asset is assigned a **target risk budget** \(b_i\). If no budgets are provided, defaults to equal budgeting (identical to Risk Parity).

\[
\min_y \; \frac{1}{2} y^\top \Sigma y - \sum_{i=1}^{N} b_i \ln y_i \quad \text{s.t.} \quad y \geq 0
\]

```python
from pyalloq.classical.optimizers.risk_budgeting import RiskBudgetingAllocator
import pandas as pd

# Provide risk budgets through MarketData.features
risk_budgets = pd.DataFrame(
    {"AAPL": [0.4], "MSFT": [0.3], "GOOGL": [0.3]},
    index=data.prices.index[:1]
).reindex(data.prices.index).ffill()

data_with_budgets = MarketData(
    prices=data.prices,
    features={"risk_budgets": risk_budgets},
)

pipeline = StrategyPipeline(
    allocator=RiskBudgetingAllocator(tickers=data.assets)
)
```

---

### Max Diversification (`MaxDiversificationAllocator`)

Maximizes the **Diversification Ratio** — the weighted sum of individual asset volatilities divided by portfolio volatility.

\[
\max_w \; D(w) = \frac{w^\top \sigma}{\sqrt{w^\top \Sigma w}}
\]

Implemented via the equivalent dual: minimize portfolio variance subject to weighted volatilities summing to 1.

```python
from pyalloq.classical.optimizers.max_diversification import MaxDiversificationAllocator

pipeline = StrategyPipeline(
    allocator=MaxDiversificationAllocator(tickers=data.assets)
)
```

---

## Graph-Based ML Allocators

These allocators use hierarchical clustering on the correlation matrix to build a dendrogram-based weight allocation. They **do not invert the covariance matrix**, making them more numerically stable for large universes.

### HRP (`HRPAllocator`)

Hierarchical Risk Parity (López de Prado, 2016). Uses single-linkage clustering on correlation distance, quasi-diagonalization of the covariance matrix, and recursive bisection to assign inverse-variance weights.

```python
from pyalloq.ml.optimizers.hrp import HRPAllocator

pipeline = StrategyPipeline(
    allocator=HRPAllocator(tickers=data.assets)
)
```

Steps:
1. Compute correlation distance matrix: \(d_{ij} = \sqrt{\frac{1 - \rho_{ij}}{2}}\)
2. Build hierarchical cluster tree (dendrogram)
3. Sort assets by quasi-diagonalization
4. Assign weights via recursive bisection using cluster inverse-variance portfolios

#### Spectral Graph Laplacian HRP (`SpectralLaplacianHRPAllocator`)

Instead of single-linkage agglomerative clustering (which can suffer from "chaining" artifacts), `SpectralLaplacianHRPAllocator` (or `HRPAllocator(clustering_mode="spectral_laplacian")`) performs recursive **Fiedler vector** (\(v_2\)) spectral sweep cuts on the normalized Graph Laplacian \(\mathcal{L}_S = I - D_S^{-1/2} W_S D_S^{-1/2}\) of each induced subgraph, with an optional fragility penalty tilting capital away from sub-graphs with high internal algebraic connectivity \(\lambda_2(\mathcal{L}_S)\):

```python
from pyalloq.ml.optimizers import SpectralLaplacianHRPAllocator

pipeline = StrategyPipeline(
    allocator=SpectralLaplacianHRPAllocator(
        tickers=data.assets,
        fragility_penalty=0.25,
    )
)
```

---

### HERC (`HERCAllocator`)

Hierarchical Equal Risk Contribution. Similar to HRP but allocates risk budget equally across the hierarchical clusters at each level, then inverse-variance within each cluster.

```python
from pyalloq.ml.optimizers.herc import HERCAllocator

pipeline = StrategyPipeline(
    allocator=HERCAllocator(tickers=data.assets)
)
```

---

### NCO (`NCOAllocator`)

Nested Cluster Optimization. Divides the universe into clusters via k-means on the correlation matrix, runs a Markowitz optimization within each cluster (intra-cluster), and then a second Markowitz optimization across cluster representatives (inter-cluster).

```python
from pyalloq.ml.optimizers.nco import NCOAllocator

pipeline = StrategyPipeline(
    allocator=NCOAllocator(tickers=data.assets)
)
```

---

## Size-Invariant Set Transformer End-to-End Policies (`SetTransformerPolicyNet` & `DeepAllocator`)

`SetTransformerPolicyNet` implements PyAlloq's `BasePolicyNetwork` (`forward(x, w_current=None, mask=None, attn_bias=None) -> w_target`) using **Induced Set Attention Blocks (`ISAB`)**, **Pooling by Multihead Attention (`PMA_1`)**, and **Scalable-Softmax (`SSMax`)**. A policy trained on a 500-stock universe with `UniverseSubsampler` transfers zero-shot to a 50-stock inference subset without tensor shape errors or Softmax concentration collapse.

It supports five strictly equivariant, mask-aware mandate output heads:

- **`mandate="capped_simplex"` (`CappedSimplexProjection`)**: Exact vectorized bisection projection onto \(\{w : \sum_i w_i = 1, 0 \le w_i \le w_{\max}\}\) with zero weight on padded/untradable slots.
- **`mandate="sparsemax"`**: Exact Euclidean simplex projection (\(w_{\max} = 1\)) inducing sparse active holdings.
- **`mandate="masked_dirichlet"` (`MaskedDirichletCashHead`)**: Simplex concentration parameters over active assets plus an invariant cash logit derived from the `PMA_1` `[REGIME]` token (for `POMDPPortfolioEnv` and `SB3PortfolioAgent(policy_backbone="set_transformer")`).
- **`mandate="dollar_neutral"` (`DollarNeutralStatArbHead`)**: Strictly zero net exposure (\(\sum_i w_i = 0\)) and exact target gross leverage (\(\sum_i |w_i| = G_{\text{gross}}\)) across any active asset count.
- **`mandate="vol_targeted"` (`VolTargetedContinuousRiskHead`)**: Directional risk weights scaled by inverse asset volatility \(1 / \hat{\sigma}_{i,t}\).

```python
from pyalloq import StrategyPipeline
from pyalloq.dl import DeepAllocator, SetTransformerPolicyNet

policy_net = SetTransformerPolicyNet(
    n_features=1,
    hidden_dim=64,
    num_heads=4,
    num_inds=16,
    mandate="capped_simplex",
    max_weight=0.20,
    temporal_type="vsn_conv",
)

pipeline = StrategyPipeline(
    allocator=DeepAllocator(
        model=policy_net,
        lookback_window=30,
        tickers=data.assets,
    )
)
```

---

## Choosing an Allocator

| Scenario | Recommended Allocator |
|----------|----------------------|
| Quick analytical baselines | `EqualWeightAllocator`, `InverseVolatilityAllocator`, `MarketCapWeightAllocator` |
| Minimize portfolio risk, no return forecast needed | `RiskParityAllocator` |
| Minimize portfolio risk, trust your return forecast | `MarkowitzAllocator(MIN_VOLATILITY)` |
| Maximize Sharpe with box/sector/turnover constraints | `MarkowitzAllocator(MAX_SHARPE, weight_bounds=..., sector_upper=...)` |
| Target return or target volatility / Efficient Frontier | `MarkowitzAllocator(EFFICIENT_RETURN)` / `MarkowitzAllocator(EFFICIENT_RISK)` |
| Heavy-tailed downside or drawdown control | `MeanCVaRAllocator` or `CDaRAllocator` |
| Structural breaks, regime shifts, or worst-case log-growth (Kelly) | `WassersteinDROAllocator` (`WASSERSTEIN_KELLY` / `WASSERSTEIN_CVAR`) |
| Large universe (50+ assets), covariance unstable | `HRPAllocator`, `NCOAllocator`, or `BayesianHRPAllocator` |
| Maximize portfolio diversification | `MaxDiversificationAllocator` |
| Assign specific risk budgets per asset | `RiskBudgetingAllocator` |
| Finite-sample distribution-free risk certificates & safety projection | `ConformalSafetyGateAllocator`, `CPPSAllocator`, `ConformalKellyOverlay` |
| Online meta-ensembling across multiple child strategies | `EnsembleAllocator` (`pyalloq_core.meta` strategies) |
| Regime-adaptive soft blending across market states | `RegimeSwitchingAllocator` + `ContinuousJumpModelDetector` |

---

## Higher-Order Wrappers: Conformal, Meta-Ensembling & Regime Switching

Because these allocators implement `BaseAllocator` while wrapping one or more child `BaseAllocator` instances, they can be nested arbitrarily and dropped directly into `StrategyPipeline`.

### 1. Conformal Risk & Safety-Gated Allocators

Built on `ConformalPIDCalibrator` (`"pid"`, `"dtaci"`, `"nexcp"`) and `ConformalRiskController` in `pyalloq_core.conformal`:

- **`CPPSAllocator`**: Two-stage Conformal Predictive Portfolio Selection (Kato 2025) — generates candidate portfolios, retains top defensive portfolios by conformal lower bound \(L_T^{w,\alpha}\), and selects the maximum upper bound \(U_T^{w,\alpha}\).
- **`ConformalKellyOverlay`**: Replaces Gaussian variance in fractional Kelly sizing with the distribution-free conformal interval width \(W_{t,i}^2 = (U_{t,i} - L_{t,i})^2\), shrinking exposure into cash when intervals widen.
- **`ConformalSafetyGateAllocator` (Gated-CSRC)**: Projects any base allocator's weights \(\hat{w}_t\) onto a convex `RiskCertificate` feasible set (tail loss, annual volatility, turnover, gross leverage, box/sector/restricted caps) with finite-sample conformal guarantees.

```python
from pyalloq.classical.optimizers.conformal import ConformalSafetyGateAllocator, RiskCertificate
from pyalloq.classical.optimizers.risk_parity import RiskParityAllocator

cert = RiskCertificate(
    max_tail_loss=0.04,
    max_annual_volatility=0.20,
    max_turnover=0.30,
    max_asset_weight=0.35,
)
safe_alloc = ConformalSafetyGateAllocator(
    base_allocator=RiskParityAllocator(tickers=data.assets),
    certificate=cert,
    alpha=0.15,
    method="pid",
)
```

### 2. Online Meta-Ensembling (`EnsembleAllocator`)

`EnsembleAllocator` dynamically blends \(K\) child allocators with pre-TCA internal trade crossing and optional \(1/N\) anchor shrinkage using any `BaseMetaWeightingStrategy` from `pyalloq_core.meta`:

| `meta_strategy` Key / Class | Algorithm |
|-----------------------------|-----------|
| `"dual_scaled_olo"` (`DualScaledSwitchingCostStrategy`) | Minimax switching-cost online linear optimization (default) |
| `"fixed_share"` (`FixedShareStrategy`) | Multiplicative weights with fixed-share regime-switching pool |
| `"cbce"` (`CBCEStrategy`) | Coin Betting for Changing Environments over dyadic horizons |
| `"adanormalhedge"` (`AdaNormalHedgeStrategy`) | Parameter-free normal-potential regret minimization |
| `"adahedge"` (`AdaHedgeStrategy`) | Mixability-gap adaptive Hedge baseline |
| `"bpds"` (`BPDSMetaStrategy`) | Bayesian Predictive Decision Synthesis with Gibbs utility tilting |
| `"elliptical_shrinkage"` (`EllipticalShrinkageStrategy`) | Elliptical-kurtosis \(\kappa\) optimal shrinkage toward \(1/N\) |
| `"cadts"` (`CADTSBanditStrategy`) | Pessimistic discounted + sliding-window Thompson Sampling |

### 3. Regime-Switching Allocation (`RegimeSwitchingAllocator`)

`RegimeSwitchingAllocator` pairs a `BaseRegimeDetector` (defaulting to `ContinuousJumpModelDetector`) with a list of regime-specific child allocators, smoothly blending \(w_t = \sum_k p_{t,k} w_t^{(k)}\) (`mode="probability_blend"`) without sample starvation.

---

## High-Dimensional Feature & Geometric Allocators (Non-Markowitz)

These eight classical methods map cross-sectional feature matrices \(X_t \in \mathbb{R}^{N \times K}\) directly into portfolio weights without inverting a noisy \(N \times N\) sample covariance matrix. Allocators with `requires_cov = False` and `requires_returns = False` automatically skip default `EWMAReturnEstimator` and `EmpiricalCovariance` computation inside `StrategyPipeline`.

| Allocator | Input Mode | Mathematical Core |
|-----------|------------|-------------------|
| `EntropyPoolingAllocator` | **2D Snapshot** or 3D Panel | Scenario-space KL projection (`F = R @ X_t / N`, hurdles) + weighted CVaR / MV |
| `FactorEntropyPoolingAllocator` | **2D Snapshot** or 3D Panel | Low-rank factor Gaussian KL projection onto Sharpe-ranking & hurdle hyperplanes |
| `MinTorsionENBAllocator` | **2D Snapshot**, 3D Panel, or `(T, K)` | Minimum Torsion orthogonal rotation + Effective Number of Bets (with residual bet) |
| `EllipsoidalRobustAllocator` | Cov + Returns (optional 2D/3D features) | Location-dispersion uncertainty ellipsoid SOCP (`feature_residual`, `feature_disagreement`) |
| `PolytopeCenterAllocator` | **2D Snapshot (Return-Free)** | Chebyshev inscribed sphere & Analytic log-barrier center inside feature half-spaces |
| `ParametricPolicyAllocator` | **3D Historical Panel** | Brandt–Santa-Clara–Valkanov / DeMiguel Regularized PPP (`mean_variance`, `crra`, `cvar`) |
| `FeatureProjectionAllocator` | **3D Historical Panel** | Fama–MacBeth OLS/GLS characteristic projection & Kelly–Pruitt–Su IPCA + meta-allocator |
| `MAXSERAllocator` | Returns + Optional **3D Panel** | Ao–Li–Zheng LASSO onto bias-corrected Sharpe target + MAXSER-PR feature integration |

### 2D Cross-Sectional Snapshot (`N × K`) Recipes

Use these when you start with a single cross-sectional snapshot `X_2d` (shape `N × K`) — including **return-free** polytope centering:

```python
import pandas as pd
from pyalloq import (
    EntropyPoolingAllocator,
    MinTorsionENBAllocator,
    EllipsoidalRobustAllocator,
    PolytopeCenterAllocator,
)

# 1. Scenario-based Entropy Pooling: bend 1,000 PCA scenarios with directional hurdles
ep = EntropyPoolingAllocator(
    tickers=data.assets,
    n_scenarios=1000,
    solver="weighted_cvar",
    feature_directions={"momentum": 1, "volatility": -1},
    feature_hurdles={"momentum": 0.002},
    confidence=0.85,
)
res_ep = ep.allocate(data, features=X_2d)

# 2. Return-free Polytope Center (Chebyshev or Analytic) using only X_2d
poly = PolytopeCenterAllocator(
    tickers=data.assets,
    center_type="analytic",
    feature_bounds={"momentum": (0.3, None), "volatility": (None, 0.0)},
)
res_poly = poly.allocate(data, features=X_2d)

# 3. Minimum Torsion ENB with idiosyncratic residual risk bet
mt = MinTorsionENBAllocator(tickers=data.assets, include_residual_bet=True)
res_mt = mt.allocate(data, features=X_2d)

# 4. Ellipsoidal Robust scaling uncertainty by cross-feature disagreement
rob = EllipsoidalRobustAllocator(
    tickers=data.assets,
    uncertainty_cov_mode="feature_disagreement",
    use_features=True,
)
```

### 3D Historical Panel (`T × N × K`) Recipes

Use these inside `StrategyPipeline` and `WalkForwardEngine` when `MarketData.features` holds a causal historical panel:

```python
from pyalloq import (
    ParametricPolicyAllocator,
    FeatureProjectionAllocator,
    MAXSERAllocator,
    FactorEntropyPoolingAllocator,
    StrategyPipeline,
)

# 1. Covariance-free Parametric Portfolio Policy with Elastic-Net + drifted turnover
ppp = ParametricPolicyAllocator(
    tickers=data.assets,
    utility="mean_variance",
    annualize_objective=True,
    l1_reg=1e-3,
    l2_reg=1e-2,
    turnover_cost_bps=10.0,
)
pipeline = StrategyPipeline(allocator=ppp)
weights = pipeline.generate_weights(data)

# 2. Unrestricted IPCA (with alpha intercept & benchmark overlay)
ipca = FeatureProjectionAllocator(
    tickers=data.assets,
    mode="ipca",
    n_factors=3,
    include_alpha=True,
    benchmark="equal",
    enforce_constraints=True,
)

# 3. MAXSER-PR with long-only simplex active-deviation regularization
maxser_pr = MAXSERAllocator(
    tickers=data.assets,
    target_volatility=0.15,
    use_features=True,
    pr_mode="conditional_mean",
    fully_invested=True,
    long_only=True,
)

# 4. Continuous Low-Rank Factor Entropy Pooling with covariance reduction
fep = FactorEntropyPoolingAllocator(
    tickers=data.assets,
    n_factors=5,
    update_covariance=True,
    confidence=0.75,
)
```

---

## Converting Continuous Weights to Integer Shares (`DiscreteShareAllocator`)

In live trading, continuous portfolio weights \(w \in \mathbb{R}^N\) must be converted into whole share or lot orders given current asset prices and total account cash. `DiscreteShareAllocator` supports both `method="greedy"` and Mixed-Integer Linear Programming (`method="lp"`), handling both long-only and long-short portfolios:

```python
from pyalloq import DiscreteShareAllocator

weights = pipeline.generate_weights(data)

disc = DiscreteShareAllocator(total_portfolio_value=100_000.0, lot_size=1)
order_plan = disc.allocate(weights, latest_prices=data, method="greedy")

print(order_plan.shares)          # {'AAPL': 142, 'MSFT': 88, 'GOOGL': 115, ...}
print(order_plan.leftover_cash)   # 43.18
print(order_plan.rmse_error)      # 0.0004
```

---

## Implementing a Custom Allocator

```python
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from pyalloq_core.data import MarketData
import pandas as pd

class MyCustomAllocator(BaseAllocator):
    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame,
        expected_returns: pd.Series | None = None,
        **kwargs,
    ) -> OptimizationResult:
        # Your optimization logic here
        weights = pd.Series(1.0 / len(data.assets), index=data.assets)
        return OptimizationResult(weights=weights, status="OPTIMAL")

# Drop it into any pipeline — no other changes needed
pipeline = StrategyPipeline(allocator=MyCustomAllocator(tickers=data.assets))
```

---

## Orthogonal Model-Free & Log-Growth Paradigms

PyAlloq provides three estimation-free or log-growth alternatives to plug-in Markowitz optimization:

1. **Stochastic Portfolio Theory (SPT) / Functionally Generated Portfolios (`DiversityWeightedAllocator`, `EntropyWeightedAllocator`, `RankBasedFGPAllocator`)**:
   Requires zero \(\mu\) or \(\Sigma\) estimation—consumes point-in-time `market_cap` weights (e.g. from `EDGARSharesOutstandingClient` + `ExogenousFeatureBridge(compute_market_cap=True)`) to harvest the volatility-pumping excess growth rate:

```python
from pyalloq import DiversityWeightedAllocator, StrategyPipeline

pipeline = StrategyPipeline(allocator=DiversityWeightedAllocator(p=0.5))
```

2. **Stateless Online Portfolio Selection (`OLPSAllocator`)**:
   Replays distribution-free regret-minimizing strategies (`"universal"`, `"eg"`, `"ons"`, `"olmar"`, `"pamr"`) strictly over each lookback window so `CPCVSplitter` fold independence is preserved:

```python
from pyalloq import OLPSAllocator

pipeline = StrategyPipeline(allocator=OLPSAllocator(strategy="ons", lookback=126))
```

3. **Empirical & Drawdown-Constrained Fractional Kelly (`FractionalKellyAllocator`)**:
   Exact concave log-growth maximization with optional Chekhlov–Uryasev drawdown (`max_drawdown`) and CDaR (`max_cdar`) caps—the non-robust baseline alongside `WassersteinDROAllocator(objective=ObjectiveFunction.WASSERSTEIN_KELLY)` and `ConformalKellyOverlay`:

```python
from pyalloq import FractionalKellyAllocator

pipeline = StrategyPipeline(
    allocator=FractionalKellyAllocator(kelly_fraction=0.5, max_drawdown=0.10)
)
```

4. **Convex Signature Trading (`SignaturePortfolioAllocator`)**:
   Solves a ridge-regularized QP directly over truncated depth 2–3 path signatures without deep-learning instability:

```python
from pyalloq import SignaturePortfolioAllocator

pipeline = StrategyPipeline(
    allocator=SignaturePortfolioAllocator(mode="per_asset", depth=2, window=20)
)
```

5. **Multi-Speed Aim Portfolio (`GarleanuPedersenAllocator`)**:
   Solves the discrete Algebraic Riccati Equation to balance trading friction against heterogeneous signal decay half-lives:

```python
from pyalloq import GarleanuPedersenAllocator

pipeline = StrategyPipeline(
    allocator=GarleanuPedersenAllocator(rebalance_dt_days=21.0, impact_lambda=0.02)
)
```

6. **Environment-Invariant Optimization (`IRMRegularizedAllocator`)**:
   Minimizes worst-environment loss (`penalty="group_dro"`, exact convex CVXPY) or cross-regime variance (`penalty="vrex"`):

```python
from pyalloq import IRMRegularizedAllocator

pipeline = StrategyPipeline(
    allocator=IRMRegularizedAllocator(penalty="group_dro", loss_type="mean_variance")
)
```

7. **Short-Borrow-Aware Markowitz & Multi-Manager Central Book (`CentralBookOptimizer`)**:
   `MarkowitzAllocator` accepts per-asset annualized `borrow_rates` (or `borrow_rate_feature_key`) as linear short-financing drag inside continuous and combinatorial objectives, while `CentralBookOptimizer` nets pod-shop sleeves, throttles overlapping pods, logs internal crossing savings, and hedges residual book factor exposures via liquid instruments:

```python
from pyalloq import CentralBookOptimizer, MarkowitzAllocator, ObjectiveFunction

pod1 = MarkowitzAllocator(
    objective=ObjectiveFunction.MAX_RETURN,
    market_neutral=True,
    borrow_rates={"HTB": 0.25, "GC": 0.004},
)
pod2 = EqualWeightAllocator()

central = CentralBookOptimizer(
    pods={"stat_arb": pod1, "beta_anchor": pod2},
    crowding_penalty=1.5,
    hedge_instruments=["SPY"],
    target_factor_exposure=0.0,
)
```

8. **Tax-Aware Direct Indexing & Multi-Account Asset Location (`TaxAwareDirectIndexingAllocator`, `MultiAccountAssetLocationAllocator`)**:
   Track-error optimization with lot-level capital gains tax awareness, 30-day wash-sale locks, and multi-wrapper asset placement:

```python
from pyalloq import (
    AccountSpec,
    MultiAccountAssetLocationAllocator,
    TaxAwareDirectIndexingAllocator,
)

di_alloc = TaxAwareDirectIndexingAllocator(
    tickers=data.assets,
    tax_aversion=2.0,
    capital_gains_budget=0.02,
)

accounts = [
    AccountSpec("Brokerage", "taxable", balance=400_000.0),
    AccountSpec("Trad401k", "tax_deferred", balance=400_000.0),
    AccountSpec("RothIRA", "tax_exempt", balance=200_000.0),
]
loc_alloc = MultiAccountAssetLocationAllocator(accounts=accounts)
```

9. **Joint Multi-Currency & FX Forward Hedging (`CurrencyHedgedAllocator`)**:
   Jointly solves for asset weights and FX forward hedge ratios using `Cov([r_local, r_fx])` and `CovariateKey.FX_RATE_DIFF`:

```python
from pyalloq import CurrencyHedgedAllocator, ObjectiveFunction

fx_alloc = CurrencyHedgedAllocator(
    tickers=data.assets,
    objective=ObjectiveFunction.MAX_RETURN,
    hedge_ratio_bounds=(0.0, 1.0),
)
```

---

## Further Reading

- **[Institutional & Orthogonal Paradigms Guide](institutional-and-orthogonal.md)** — complete runnable recipes for SPT, OLPS, Kelly, Signature Trading, Gârleanu–Pedersen, IRM, Combinatorial MIQP, Financing/Central Book, Tax-Aware Direct Indexing, Asset Location, and Multi-Currency FX Hedging.
- **[Orthogonal Paradigms Mathematics](../mathematics/orthogonal-paradigms.md)** & **[Institutional Mandates Mathematics](../mathematics/institutional-mandates.md)** — full proofs, KKT/DARE/OA derivations, and worked numerical examples.
