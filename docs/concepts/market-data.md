# MarketData

`MarketData` is the **single source of truth** for all financial data in PyAlloq. Every building block — estimators, allocators, the backtest engine — consumes and produces `MarketData`.

Understanding how it works is essential to keeping estimation windows aligned in backtesting.

---

## Data Fields

```python
from pyalloq_core.data import MarketData
import pandas as pd

data = MarketData(
    prices=prices_df,                    # required: (T × N) closing prices
    features={"volume": volume_df},      # optional: time-series features
    cross_sectional=market_caps_df,      # optional: static cross-sectional data
    risk_free_rate=0.04,                 # constant or pd.Series
    risk_aversion=1.0,                   # 0 = aggressive, 1 = conservative
)
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `prices` | `pd.DataFrame` | ✅ | Closing prices. Rows = dates, Columns = ticker symbols |
| `assets` | `list[str]` | Auto | Auto-inferred from `prices.columns` if not provided |
| `features` | `dict[str, pd.DataFrame]` | ❌ | Named time-series feature matrices (`ASSET` \(T \times N\) or `MACRO` \(T \times K\)). Must share the same DatetimeIndex as `prices` |
| `future_features` | `dict[str, pd.DataFrame]` | ❌ | Known-in-advance temporal covariates aligned to `prices.index` (optional) |
| `feature_metadata` | `dict[str, FeatureMeta]` | ❌ | Scope, role, frequency, causality, and dependency metadata per feature key |
| `relational_features` | `dict[str, RelationalTensor]` | ❌ | Sparse-first pairwise \(T \times N \times N\) network/graph tensors |
| `cross_sectional` | `pd.DataFrame \| None` | ❌ | Cross-sectional data (e.g., market caps, sector labels, `currency`). Not time-indexed |
| `risk_free_rate` | `pd.Series \| float` | ❌ | Annual risk-free rate. Defaults to `0.0` |
| `risk_aversion` | `pd.Series \| float` | ❌ | Used by `MarkowitzAllocator` for MAX_RETURN utility. Defaults to `1.0` |
| `base_currency` | `str` | ❌ | Reporting numéraire currency (default `"USD"`). Used by `CurrencyHedgedAllocator` |
| `prices_in_local_currency` | `bool` | ❌ | If `True`, `prices` are denominated in each asset's local currency (`cross_sectional["currency"]`) rather than `base_currency` |

---

## The Features Dictionary

`features` is a flexible dictionary of named `pd.DataFrame` matrices. Use it to attach any time-series signal to your market data:

```python
data = MarketData(
    prices=prices_df,
    features={
        "volume":        volume_df,           # daily traded volume
        "momentum_12m":  momentum_df,         # 12-month momentum signals
        "risk_budgets":  risk_budget_df,      # per-asset risk budgets (for RiskBudgetingAllocator)
        "vix":           vix_df,              # macro features
    }
)
```

!!! tip "Risk Budgets"
    `RiskBudgetingAllocator` reads its target budgets from `data.features["risk_budgets"]`. This is the standard way to pass allocator-specific inputs through the pipeline.

!!! tip "Almgren-Chriss Cost Model"
    `AlmgrenChrissCostModel` requires `data.features["volume"]` to be set for calculating market impact costs.

### Multi-Currency FX Contract

For international portfolios using `CurrencyHedgedAllocator`, set:

- `cross_sectional["currency"]`: maps each ticker to its ISO currency code (e.g., `"USD"`, `"EUR"`, `"JPY"`). Unmapped assets default to `base_currency`.
- `features[CovariateKey.FX_SPOT.value]` (`"fx_spot"`): spot FX rates quoted as **`base_currency` units per 1 unit of foreign currency** (e.g., `~1.10` USD per 1 EUR, `~0.0067` USD per 1 JPY).
- `features[CovariateKey.FX_RATE_DIFF.value]` (`"fx_rate_diff"`): optional annualized Covered Interest Parity (CIP) carry `r_base - r_foreign` earned when hedging foreign exposure back to `base_currency`.
- `base_currency` and `prices_in_local_currency`: declare the portfolio numéraire and whether `prices` are already translated into `base_currency` (default `False`) or denominated in local currency (use `data.to_base_currency_prices()` to translate on demand).

---

## Point-in-Time Slicing & Execution Timing

### `validate_alignment()`

Called automatically at construction time. Raises a `ValueError` if any feature matrix's index does not exactly match `prices.index`. This prevents silent data misalignment bugs.

```python
# This raises ValueError immediately — catching the bug at construction, not later
data = MarketData(
    prices=daily_prices,
    features={"macro": weekly_macro_df},  # ❌ weekly index ≠ daily index
)
# ValueError: Data misalignment: Feature: macro index does not perfectly match 'prices' index.
```

### `slice_time(end_date, lookback)`

Creates a **new** `MarketData` instance sliced up to (and including) `end_date`. The backtest engine calls this for every rebalance window: weights use only past data. Trades are assumed to fill at that day's close.

```python
# Inside WalkForwardEngine — what happens at each rebalance date:
window_data = data.slice_time(
    end_date=pd.Timestamp("2023-06-30"),
    lookback=252,  # use 1 year of history
)

# window_data.prices ends at 2023-06-30 — no future data leaks through
weights = pipeline.generate_weights(window_data)
```

`slice_time` slices **all** temporal fields consistently: `prices`, all `features`, `future_features`, every `RelationalTensor` in `relational_features`, and `risk_free_rate` (if a Series). The `cross_sectional` and `feature_metadata` fields are preserved consistently across slices.

---

## Three-Tier Feature Shape Contract (`FeatureScope` & `RelationalTensor`)

To support multi-frequency, multi-modal inputs without premature tensor duplication, `MarketData` supports three feature scopes declared via [`FeatureMeta`](../api/core.md#pyalloq_core.features.FeatureMeta):

1. **`FeatureScope.ASSET` (\(T \times N\))**: Asset-aligned `DataFrame` in `features` sharing columns with `assets` (e.g., `volume`, `fracdiff_price`, `amihud_illiquidity`).
2. **`FeatureScope.MACRO` (\(T \times K\))**: Global or broadcast state `DataFrame` in `features` with \(1\) or \(K\) non-asset columns (e.g., Nelson-Siegel yield curve factors, `absorption_ratio`, `hy_ig_oas`). Call `data.infer_feature_scope(key)` to resolve whether a feature is `ASSET`, `MACRO`, or `RELATIONAL`, and `data.extract_covariates(...)` to assemble tensors consistently (broadcasting single- or multi-column macro channels when needed).
3. **`FeatureScope.RELATIONAL` (\(T \times N \times N\))**: Pairwise graphs stored in `relational_features[key]` as a sparse-first [`RelationalTensor`](../api/core.md#pyalloq_core.features.RelationalTensor). Query a single cutoff slice with `.at(ts, mode="asof", as_dense=True)`, convert blocks with `.to_dense(index, max_bytes=...)`, or align universes with `.reindex_assets(new_assets)`.

For strict Point-in-Time cutoff semantics across heterogeneous calendars, pair `MarketData` with [`DecisionClock`](../api/core.md#pyalloq_core.clock.DecisionClock) and see [Feature Engineering](../user-guide/feature-engineering.md) and standardized `CovariateKey` identifiers in [`pyalloq_core.enums`](../api/core.md#pyalloq_core.enums).

---

## Working with `MarketData` Directly

You can generate returns from prices:

```python
returns = data.prices.pct_change().dropna()
```

Or select a sub-universe:

```python
us_data = MarketData(
    prices=data.prices[["AAPL", "MSFT", "GOOGL"]],
    risk_free_rate=data.risk_free_rate,
)
```

---

## Design Philosophy

`MarketData` is intentionally a **dumb container**, not a class with business logic. This design choice means:

- All components receive the same type of input
- There is one canonical data format — no per-component data munging
- Time alignment is validated once at construction, not repeatedly inside each component
- The backtest engine can slice the data safely without knowing what's inside it

---

## `ScenarioMarketData` (3D Synthetic Tensors)

For Monte Carlo simulation (`pyalloq-simulation`), `ScenarioMarketData` wraps 3D \((M, T, N)\) synthetic price, return, and exogenous feature tensors while providing a zero-copy bridge back to 2D `MarketData` per path:

```python
from pyalloq_core.data import ScenarioMarketData

# Slice path m into a standard 2D MarketData instance compatible with WalkForwardEngine
path_data = scenario_data.get_path(path_idx=0, feature_pipeline=my_feature_pipeline)

# Compute full-horizon cumulative asset returns (M × N) anchored at t=0 initial_prices
cum_returns = scenario_data.get_cumulative_returns()
```

| Field | Type | Shape | Description |
|-------|------|-------|-------------|
| `prices` | `np.ndarray` | `(M, T, N)` | Simulated asset price paths |
| `returns` | `np.ndarray` | `(M, T, N)` | Simulated single-step asset returns |
| `asset_names` | `list[str]` | `(N,)` | Ordered ticker symbols |
| `initial_prices` | `np.ndarray \| None` | `(N,)` | \(t=0\) anchor prices from the end of historical data |
| `timestamps` | `pd.Index` | `(T,)` | Forward-projected `DatetimeIndex` (or `RangeIndex`) |
| `features` | `dict[str, np.ndarray]` | `(M, T, K)` | Jointly synthesized exogenous feature tensors |
