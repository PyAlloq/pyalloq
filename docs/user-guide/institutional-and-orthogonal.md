# Institutional Mandates & Orthogonal Paradigms

This guide provides end-to-end, runnable Python recipes for PyAlloq's **orthogonal portfolio paradigms** (model-free SPT, online convex learning, drawdown-constrained Kelly, path signatures, multi-speed Gârleanu–Pedersen control, and cross-regime invariance) and **institutional mandates** (combinatorial MIQP constraints, prime-brokerage financing & margin overlays, multi-manager Central Books, tax-aware direct indexing & asset location, and joint multi-currency FX hedging).

For complete mathematical derivations, see:
- **[Orthogonal Portfolio Optimization Paradigms](../mathematics/orthogonal-paradigms.md)**
- **[Institutional Mandates, Combinatorial & Tax/FX Mathematics](../mathematics/institutional-mandates.md)**

---

## 1. Orthogonal Paradigms (Beyond Plug-In Markowitz)

### 1a. Stochastic Portfolio Theory (`DiversityWeightedAllocator`, `EntropyWeightedAllocator`, `MarketDiversityDiagnostic`)

Requires **zero return or covariance estimation** — weights depend purely on point-in-time market capitalization shares (`market_cap` feature or `shares_outstanding * prices`):

```python
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq import (
    DiversityWeightedAllocator,
    EntropyWeightedAllocator,
    MarketDiversityDiagnostic,
    RankBasedFGPAllocator,
)

# Diversity-weighted (p = 0.5) & Entropy-weighted FGPs
pipe_spt = StrategyPipeline(allocator=DiversityWeightedAllocator(p=0.5))
res_spt = pipe_spt.generate_weights(data)

pipe_ent = StrategyPipeline(allocator=EntropyWeightedAllocator(c=0.1))
pipe_rank = StrategyPipeline(allocator=RankBasedFGPAllocator(top_k=5, exponent=0.5))

# Track market diversity, Shannon entropy, and annual rebalancing premium gamma*_w
diversity_df = MarketDiversityDiagnostic.compute(data, p=0.5, window=60)
print(diversity_df[["diversity_p", "shannon_entropy", "excess_growth_rate"]].tail())
```

### 1b. Stateless Online Portfolio Selection (`OLPSAllocator`)

Operates strictly on price relatives \(x_t = P_t / P_{t-1}\) with deterministic window replay (`universal`, `eg`, `ons`, `olmar`, `pamr`) so `CPCVSplitter` fold order independence holds:

```python
from pyalloq import OLPSAllocator

olps_ons = OLPSAllocator(strategy="ons", lookback=126)
olps_olmar = OLPSAllocator(strategy="olmar", olmar_window=5, max_turnover=0.25)
```

### 1c. Exact Empirical & CDaR-Constrained Kelly (`FractionalKellyAllocator`)

Solves the exact exponential-cone log-growth problem with optional Chekhlov–Uryasev drawdown/CDaR caps and half-Kelly (`kelly_fraction=0.5`) scaling:

```python
from pyalloq import FractionalKellyAllocator

kelly = FractionalKellyAllocator(
    kelly_fraction=0.5,
    lookback=252,
    fully_invested=False,   # allows cash allocation (1 - sum(w))
    max_cdar=0.15,          # 15% Conditional Drawdown-at-Risk cap
    cdar_alpha=0.95,
)
```

### 1d. Convex Signature Trading (`SignaturePortfolioAllocator`)

Transforms path-dependent trading rules on Hoff lead-lag augmented paths into a closed-form Ridge QP in signature-PnL space:

```python
from pyalloq import SignaturePortfolioAllocator

sig_alloc = SignaturePortfolioAllocator(
    mode="per_asset",   # "per_asset" | "factor" | "joint"
    depth=2,
    window=20,
    lookback=126,
    lead_lag=True,
    risk_aversion=2.0,
    ridge_alpha=1e-2,
)
```

### 1e. Multi-Speed Aim Portfolio (`GarleanuPedersenAllocator`)

Solves the Discrete Algebraic Riccati Equation (`solve_discrete_are`) to trade faster toward persistent slow signals and attenuate fast-decaying signals under quadratic impact:

```python
from pyalloq import GarleanuPedersenAllocator, LedoitWolfShrinkage

gp_pipe = StrategyPipeline(
    cov_estimator=LedoitWolfShrinkage(),
    allocator=GarleanuPedersenAllocator(
        signal_keys=["sig_fast_5d", "sig_slow_63d"],
        half_lives_days={"sig_fast_5d": 5.0, "sig_slow_63d": 63.0},
        rebalance_dt_days=5.0,
        risk_aversion=2.0,
        impact_lambda=1e-2,
    ),
)
```

### 1f. Cross-Regime Invariance (`RegimeInvariantFeatureSelector` & `IRMRegularizedAllocator`)

Filter features with stable Rank-IC across macro/regime environments and optimize minimax Group-DRO or V-REx portfolios:

```python
from pyalloq_features import RegimeInvariantFeatureSelector
from pyalloq import IRMRegularizedAllocator

selector = RegimeInvariantFeatureSelector(
    horizon=5,
    n_environments=3,
    regime_feature_key="regime_flag",
    invariance_lambda=1.5,
    top_k=5,
)
irm_alloc = IRMRegularizedAllocator(
    penalty="group_dro",          # or "vrex"
    loss_type="mean_variance",
    n_environments=3,
    regime_feature_key="regime_flag",
)
```

---

## 2. Combinatorial MIQP / MILP Constraints (`CombinatorialConstraintSpec`)

Attach `CombinatorialConstraintSpec` to `MarkowitzAllocator`, `MeanCVaRAllocator`, or `CDaRAllocator` to enforce hard cardinality bounds (`max_assets`, `min_assets`), buy-in holding thresholds (`min_position`), position caps (`max_position`), and trade deadbands (`min_trade`, `max_trades`) jointly inside the solver:

```python
from pyalloq_core import CombinatorialConstraintSpec, ObjectiveFunction, StrategyPipeline
from pyalloq import LedoitWolfShrinkage, MarkowitzAllocator, MeanCVaRAllocator, EWMAReturnEstimator

spec = CombinatorialConstraintSpec(
    min_assets=2,
    max_assets=4,
    min_position=0.10,   # if active, |w_i| >= 10%
    max_position=0.45,
    min_trade=0.02,      # skip trades smaller than 2% of NAV
    max_trades=3,
)

# Quadratic Markowitz MIN_VOLATILITY via Duran-Grossmann OA (HIGHS + CLARABEL) or native SCIP/GUROBI
mv_comb = MarkowitzAllocator(
    objective=ObjectiveFunction.MIN_VOLATILITY,
    combinatorial_constraints=spec,
)

# Combinatorial MAX_SHARPE via Dinkelbach parametric iteration
sharpe_comb = MarkowitzAllocator(
    objective=ObjectiveFunction.MAX_SHARPE,
    combinatorial_constraints=spec,
)

# Pure MILP CVaR with cardinality & trade deadband
cvar_comb = MeanCVaRAllocator(
    beta=0.95,
    combinatorial_constraints=spec,
)
```

!!! tip "Open-Source vs. Native MIQP Solvers"
    By default, PyAlloq requires **no commercial solver**: `MeanCVaRAllocator` and `CDaRAllocator` solve as exact MILPs in `HIGHS`, and quadratic/conic `MarkowitzAllocator` problems solve via Duran–Grossmann Outer Approximation (`HIGHS` + `CLARABEL`). Install optional `pip install "pyalloq[mip]"` (`pyscipopt`) if you prefer a native branch-and-bound MIQP/MISOCP backend.

---

## 3. Prime-Broker Financing, Margin Overlays & Multi-Manager Central Book

### 3a. Per-Asset Borrow Schedules & Forced Margin Deleveraging

```python
from pyalloq_backtest import (
    FlatBpsCostModel,
    MarginDeleveragingHook,
    RollingWindowSplitter,
    ScheduleFinancingModel,
    WalkForwardEngine,
)
from pyalloq import LedoitWolfShrinkage, MarkowitzAllocator, ObjectiveFunction

# Embed short-borrow drag directly into ex-ante Markowitz optimization
borrow_rates = {"HTB_SHORT": 0.25, "US_TECH": 0.004}
alloc = MarkowitzAllocator(
    objective=ObjectiveFunction.MAX_RETURN,
    market_neutral=True,
    max_leverage=3.0,
    borrow_rates=borrow_rates,
)

financing = ScheduleFinancingModel(
    borrow_rates=borrow_rates,
    default_borrow_rate=0.004,
    short_rebate_haircut=0.005,
    margin_spread=0.015,
    margin_mode="gross_long",
)
margin_hook = MarginDeleveragingHook(
    maintenance_margin=0.25,     # triggers if gross leverage > 4.0x
    target_gross_leverage=3.0,
    liquidation_cost_multiplier=1.5,
)

engine = WalkForwardEngine(
    pipeline=StrategyPipeline(cov_estimator=LedoitWolfShrinkage(), allocator=alloc),
    splitter=RollingWindowSplitter(lookback_window=63),
    cost_model=FlatBpsCostModel(bps=5.0),
    financing_model=financing,
    risk_hooks=[margin_hook],
    initial_nav=1_000_000.0,
)
```

### 3b. Multi-Manager Central Book (`CentralBookOptimizer`)

Aggregate \(K\) independent pod allocators, throttle pairwise cosine crowding, net offsetting pod trades internally (`crossing_ledger_df`), and neutralize factor betas via liquid hedge ETFs (`SPY`):

```python
from pyalloq import CentralBookOptimizer, EqualWeightAllocator, MarkowitzAllocator, ObjectiveFunction

pod_stat_arb = MarkowitzAllocator(
    objective=ObjectiveFunction.MAX_RETURN,
    market_neutral=True,
    max_leverage=1.5,
)
pod_equal = EqualWeightAllocator()

central = CentralBookOptimizer(
    pods={"stat_arb": pod_stat_arb, "balanced": pod_equal},
    pod_capital_weights={"stat_arb": 0.6, "balanced": 0.4},
    crowding_penalty=1.5,
    overlap_threshold=0.25,
    crossing_cost_bps=10.0,
    hedge_instruments=["SPY"],
    target_factor_exposure=0.0,
    factor_penalty=100.0,
    dollar_neutral=False,
)
res = central.allocate(data)
print(central.crossing_ledger_df)
```

---

## 4. Lot-Level Tax-Aware Direct Indexing & Multi-Account Asset Location

### 4a. Tax-Aware Direct Indexing & Walk-Forward After-Tax Accounting

```python
from pyalloq_backtest import PerformanceAttributor
from pyalloq_core import PortfolioState, TaxLot, TaxLotLedger, USTaxRules
from pyalloq import TaxAwareDirectIndexingAllocator

rules = USTaxRules(
    short_term_rate=0.37,
    long_term_rate=0.20,
    wash_sale_window_days=30,
    substantially_identical_groups={"GOOGL": ("GOOG",)},
)
ledger = TaxLotLedger(rules=rules, lot_relief="min_tax")

di_alloc = TaxAwareDirectIndexingAllocator(
    benchmark_weights=target_index_weights,
    tax_rules=rules,
    tax_aversion=2.0,
    tracking_error_limit=0.03,
    capital_gains_budget=0.02,
    turnover_cost_bps=5.0,
)

tax_bt = WalkForwardEngine(
    pipeline=StrategyPipeline(cov_estimator=LedoitWolfShrinkage(), allocator=di_alloc),
    splitter=RollingWindowSplitter(lookback_window=63),
    cost_model=FlatBpsCostModel(bps=5.0),
    tax_ledger=ledger,
    initial_nav=1_000_000.0,
).run(data)

attr = PerformanceAttributor().attribute(tax_bt, data)
print(attr.summary())  # includes short_borrow_drag and tax_drag
```

### 4b. Multi-Account Asset Location (`MultiAccountAssetLocationAllocator`)

Place high-yield / high-turnover assets into tax-deferred or Roth accounts and tax-efficient growth equities into taxable brokerage accounts while matching household aggregate risk or target weights:

```python
from pyalloq import AccountSpec, MultiAccountAssetLocationAllocator

accounts = [
    AccountSpec("Brokerage", "taxable", balance=400_000.0),
    AccountSpec("Trad401k", "tax_deferred", balance=400_000.0),
    AccountSpec("RothIRA", "tax_exempt", balance=200_000.0),
]

loc = MultiAccountAssetLocationAllocator(
    accounts=accounts,
    ordinary_income_rate=0.37,
    qualified_dividend_rate=0.20,
    short_term_cap_gains_rate=0.37,
    long_term_cap_gains_rate=0.20,
    deferred_withdrawal_tax_rate=0.25,
)

loc_res = loc.allocate(
    expected_returns=mu,
    cov_matrix=cov,
    ordinary_income_yield=y_ord,
    qualified_dividend_yield=y_qual,
    annual_turnover=turnover_est,
    target_household_weights=target_hh,
)
print(f"Annual Location Tax Alpha: {loc_res.location_tax_alpha:.4%}")
print(loc_res.account_weights)
```

---

## 5. Joint Multi-Currency & FX Forward Hedging (`CurrencyHedgedAllocator`)

Supply local-currency asset prices (`prices_in_local_currency=True`), FX spot quotes (`CovariateKey.FX_SPOT`), and CIP interest-rate differentials (`CovariateKey.FX_RATE_DIFF`) to optimize asset weights \(w\) and currency forward hedges \(h\) jointly:

```python
from pyalloq_core import CovariateKey, MarketData, ObjectiveFunction
from pyalloq import CurrencyHedgedAllocator

fx_data = MarketData(
    prices=local_prices_df,
    base_currency="USD",
    prices_in_local_currency=True,
    features={
        CovariateKey.FX_SPOT.value: fx_spot_df,            # USD per 1 EUR / JPY
        CovariateKey.FX_RATE_DIFF.value: fx_rate_diff_df,  # r_USD - r_foreign
    },
)

fx_alloc = CurrencyHedgedAllocator(
    tickers=list(local_prices_df.columns),
    objective=ObjectiveFunction.MAX_RETURN,
    base_currency="USD",
    currency_map={"US_TECH": "USD", "EU_IND": "EUR", "JP_AUTO": "JPY"},
    fx_return_mode="zero",
    hedge_ratio_bounds=(0.0, 1.0),
    hedge_cost_bps=2.0,
    risk_aversion=2.5,
)
fx_res = fx_alloc.allocate(fx_data)
print("Optimal FX hedge ratios:", fx_res.metadata["hedge_ratios"])
print("Unhedged vol:", fx_res.metadata["unhedged_vol"], "Hedged vol:", fx_res.metadata["hedged_vol"])
```

---

## Benchmark Showcase Scripts

Two self-contained scripts in `scripts/` exercise all of these workflows end-to-end:

```bash
uv run --no-sync python scripts/run_cross_paradigm_arena.py
uv run --no-sync python scripts/run_institutional_mandates_benchmark.py
```
