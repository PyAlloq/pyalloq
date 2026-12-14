"""Phase 3 Institutional Mandates & Production Constraints Benchmark Showcase.

Demonstrates end-to-end execution across all four Phase 3 pillars:
1. Phase 3a: Combinatorial MIQP / MILP cardinality & buy-in constraints.
2. Phase 3b: ScheduleFinancingModel, MarginDeleveragingHook, borrow-aware Markowitz,
             and CentralBookOptimizer (crossing savings + liquid SPY beta neutralization).
3. Phase 3c: WalkForwardEngine(tax_ledger=...) after-tax accounting, TaxAwareDirectIndexingAllocator,
             and MultiAccountAssetLocationAllocator.
4. Phase 3d: Joint multi-asset + FX forward hedging via CurrencyHedgedAllocator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_backtest import (
    FlatBpsCostModel,
    MarginDeleveragingHook,
    RollingWindowSplitter,
    ScheduleFinancingModel,
    WalkForwardEngine,
)
from pyalloq_core import (
    CombinatorialConstraintSpec,
    CovariateKey,
    MarketData,
    ObjectiveFunction,
    StrategyPipeline,
    TaxLotLedger,
    USTaxRules,
)

from pyalloq import (
    AccountSpec,
    CentralBookOptimizer,
    CurrencyHedgedAllocator,
    EqualWeightAllocator,
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    MeanCVaRAllocator,
    MultiAccountAssetLocationAllocator,
    TaxAwareDirectIndexingAllocator,
)


def _build_institutional_universe(
    n_days: int = 180,
) -> tuple[MarketData, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    assets = ["US_TECH", "US_VALUE", "EU_IND", "JP_AUTO", "HTB_SHORT", "SPY"]

    spy_r = rng.normal(0.0004, 0.010, size=n_days)
    betas = np.array([1.25, 0.85, 0.95, 0.90, 1.15, 1.00])
    alphas = np.array([0.0005, 0.0003, 0.0003, 0.0004, -0.0005, 0.0001])
    idio = rng.normal(0.0, 0.006, size=(n_days, len(assets)))
    idio[:, -1] = 0.0
    rets = alphas[None, :] + np.outer(spy_r, betas) + idio
    # Mid-sample shock to exercise MarginDeleveragingHook & tax harvesting
    rets[95, 0] = -0.15
    rets[95, -1] = -0.10

    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets
    )
    ret_df = prices.pct_change().dropna()
    cov_df = ret_df.cov() * 252.0
    mu_ser = ret_df.mean() * 252.0

    fx_eur = 1.09 * np.cumprod(1.0 + 0.35 * spy_r + rng.normal(0.0, 0.005, size=n_days))
    fx_jpy = 0.0068 * np.cumprod(
        1.0 - 0.45 * spy_r + rng.normal(0.0, 0.006, size=n_days)
    )

    cross_sec = pd.DataFrame(
        {
            "currency": ["USD", "USD", "EUR", "JPY", "USD", "USD"],
            "sector": ["Tech", "Finance", "Industrials", "Auto", "Consumer", "Index"],
        },
        index=assets,
    )
    borrow_df = pd.DataFrame(
        {a: np.full(n_days, 0.25 if a == "HTB_SHORT" else 0.004) for a in assets},
        index=dates,
    )
    data = MarketData(
        prices=prices,
        features={
            "borrow_rates": borrow_df,
            CovariateKey.FX_SPOT.value: pd.DataFrame(
                {"EUR": fx_eur, "JPY": fx_jpy}, index=dates
            ),
            CovariateKey.FX_RATE_DIFF.value: pd.DataFrame(
                {"EUR": np.full(n_days, 0.015), "JPY": np.full(n_days, 0.045)},
                index=dates,
            ),
        },
        cross_sectional=cross_sec,
        risk_free_rate=0.04,
        risk_aversion=2.5,
        base_currency="USD",
        prices_in_local_currency=False,
    )
    return data, cov_df, mu_ser


def main() -> None:
    data, cov_df, mu_ser = _build_institutional_universe()

    # 1. Phase 3a: Combinatorial MIQP / MILP cardinality + buy-in constraints
    comb_spec = CombinatorialConstraintSpec(max_assets=3, min_position=0.10)
    mk_comb = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_VOLATILITY,
        combinatorial_constraints=comb_spec,
    ).allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    cvar_comb = MeanCVaRAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_CVAR,
        combinatorial_constraints=comb_spec,
    ).allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    print(
        f"[Phase 3a] Markowitz MIQP active={int(np.sum(np.abs(mk_comb.weights) > 1e-6))}, "
        f"MeanCVaR MILP active={int(np.sum(np.abs(cvar_comb.weights) > 1e-6))}"
    )

    # 2. Phase 3b: Financing Schedules, Margin Hook & Central Book Pod-Shop
    pod_ls = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MAX_RETURN,
        market_neutral=True,
        max_leverage=2.2,
        weight_bounds=(-0.55, 0.55),
        borrow_rate_feature_key="borrow_rates",
    )
    pod_anchor = EqualWeightAllocator(tickers=data.assets)
    central = CentralBookOptimizer(
        pods={"StatArbLS": pod_ls, "CoreAnchor": pod_anchor},
        crowding_penalty=1.5,
        hedge_instruments=["SPY"],
        target_factor_exposure=0.0,
        factor_tolerance=0.05,
    )
    cb_res = central.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    print(
        f"[Phase 3b] CentralBook internal_netting={cb_res.metadata['internal_position_netting']:.4f}, "
        f"post_SPY_beta={cb_res.metadata['post_hedge_factor_exposure']['beta_SPY']:.4f}, "
        f"HTB_weight_in_pod_ls={pod_ls.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser).weights['HTB_SHORT']:.4f}"
    )

    # 3. Phase 3c: After-tax WalkForwardEngine, Direct Indexing & Multi-Account Location
    ledger = TaxLotLedger(rules=USTaxRules(), lot_relief="hifo")
    di_alloc = TaxAwareDirectIndexingAllocator(
        tickers=data.assets,
        tax_aversion=2.0,
        turnover_cost_bps=2.0,
    )
    bt_tax = WalkForwardEngine(
        pipeline=StrategyPipeline(
            allocator=di_alloc, cov_estimator=LedoitWolfShrinkage()
        ),
        splitter=RollingWindowSplitter(lookback_window=40),
        cost_model=FlatBpsCostModel(bps=5.0),
        financing_model=ScheduleFinancingModel(borrow_rates={"HTB_SHORT": 0.25}),
        risk_hooks=[MarginDeleveragingHook(maintenance_margin=0.25)],
        tax_ledger=ledger,
        initial_nav=1_000_000.0,
        track_trial=False,
    ).run(data)
    loc = MultiAccountAssetLocationAllocator(
        accounts=[
            AccountSpec("Brokerage", "taxable", 400_000.0),
            AccountSpec("Trad401k", "tax_deferred", 400_000.0),
            AccountSpec("RothIRA", "tax_exempt", 200_000.0),
        ]
    ).allocate(
        expected_returns=pd.Series({"US_TECH": 0.11, "US_VALUE": 0.08, "EU_IND": 0.06}),
        cov_matrix=pd.DataFrame(
            np.diag([0.22**2, 0.14**2, 0.05**2]),
            index=["US_TECH", "US_VALUE", "EU_IND"],
            columns=["US_TECH", "US_VALUE", "EU_IND"],
        ),
        ordinary_income_yield={"US_TECH": 0.0, "US_VALUE": 0.005, "EU_IND": 0.055},
        target_household_weights={"US_TECH": 0.30, "US_VALUE": 0.30, "EU_IND": 0.40},
    )
    print(
        f"[Phase 3c] DirectIndexing tax_alpha={bt_tax.metadata['tax_summary']['tax_alpha']:.6f}, "
        f"AssetLocation tax_alpha={loc.location_tax_alpha:.4%}"
    )

    # 4. Phase 3d: Joint Asset + FX Forward Hedging
    fx_alloc = CurrencyHedgedAllocator(
        tickers=["US_TECH", "EU_IND", "JP_AUTO"],
        objective=ObjectiveFunction.MIN_VOLATILITY,
        weight_bounds=(0.15, 0.60),
    )
    fx_res = fx_alloc.allocate(data)
    print(
        f"[Phase 3d] CurrencyHedged unhedged_vol={fx_res.metadata['unhedged_volatility']:.4f}, "
        f"hedged_vol={fx_res.metadata['hedged_volatility']:.4f}, "
        f"hedge_ratios={fx_res.metadata['hedge_ratios']}"
    )


if __name__ == "__main__":
    main()
