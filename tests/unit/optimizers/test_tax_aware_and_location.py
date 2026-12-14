"""Unit tests for TaxAwareDirectIndexingAllocator and MultiAccountAssetLocationAllocator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import (
    CombinatorialConstraintSpec,
    MarketData,
    PortfolioState,
    StrategyPipeline,
    TaxLot,
    TaxLotLedger,
    USTaxRules,
)

from pyalloq import (
    AccountSpec,
    MultiAccountAssetLocationAllocator,
    TaxAwareDirectIndexingAllocator,
)


def _make_direct_indexing_market() -> tuple[MarketData, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(88)
    dates = pd.bdate_range("2024-01-01", periods=60)
    # 2 correlated pairs: (KO, PEP) and (HD, LOW) + MSFT
    f1 = rng.normal(0.0, 0.012, size=len(dates))
    f2 = rng.normal(0.0, 0.012, size=len(dates))
    f3 = rng.normal(0.0005, 0.014, size=len(dates))
    rets = np.column_stack(
        [
            f1 + rng.normal(0.0, 0.002, len(dates)),
            f1 + rng.normal(0.0, 0.002, len(dates)),
            f2 + rng.normal(0.0, 0.002, len(dates)),
            f2 + rng.normal(0.0, 0.002, len(dates)),
            f3,
        ]
    )
    assets = ["KO", "PEP", "HD", "LOW", "MSFT"]
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets
    )
    cov_df = prices.pct_change().dropna().cov() * 252.0
    bench = pd.Series(0.20, index=assets)
    return MarketData(prices=prices, risk_free_rate=0.02), cov_df, bench


def test_direct_indexing_harvests_losses_respects_wash_lock_and_gains_budget() -> None:
    data, cov_df, bench = _make_direct_indexing_market()
    as_of = pd.Timestamp(data.prices.index[-1])
    px = data.prices.iloc[-1]

    # Seed open lots: KO (-25% embedded loss), PEP (+gain), HD (flat), LOW (+gain), MSFT (wash-locked!)
    lots = (
        TaxLot(
            "L_KO",
            "KO",
            (0.20 * 100_000.0) / float(px["KO"]),
            float(px["KO"]) / 0.75,
            as_of - pd.Timedelta(days=60),
        ),
        TaxLot(
            "L_PEP",
            "PEP",
            (0.20 * 100_000.0) / float(px["PEP"]),
            60.0,
            as_of - pd.Timedelta(days=60),
        ),
        TaxLot(
            "L_HD",
            "HD",
            (0.20 * 100_000.0) / float(px["HD"]),
            float(px["HD"]),
            as_of - pd.Timedelta(days=60),
        ),
        TaxLot(
            "L_LOW",
            "LOW",
            (0.20 * 100_000.0) / float(px["LOW"]),
            60.0,
            as_of - pd.Timedelta(days=60),
        ),
        TaxLot(
            "L_MSFT",
            "MSFT",
            (0.20 * 100_000.0) / float(px["MSFT"]),
            60.0,
            as_of - pd.Timedelta(days=60),
        ),
    )
    state = PortfolioState(
        as_of=as_of,
        nav=100_000.0,
        cash=0.0,
        weights=pd.Series(0.20, index=list(data.assets)),
        lots=lots,
        wash_sale_locked=frozenset({"MSFT"}),
    )

    alloc = TaxAwareDirectIndexingAllocator(
        tickers=list(data.assets),
        benchmark_weights=bench,
        tax_aversion=2.0,
        turnover_cost_bps=2.0,
    )
    res = alloc.allocate(data, cov_matrix=cov_df, portfolio_state=state)
    assert res.status == "OPTIMAL_DIRECT_INDEXING"
    # KO is harvested heavily into correlated peer PEP while MSFT cannot increase above 0.20
    assert float(res.weights["KO"]) < 0.05
    assert float(res.weights["PEP"]) > 0.30
    assert float(res.weights["MSFT"]) <= 0.20 + 1e-6
    assert "KO" in res.metadata["harvested_tickers"]
    assert res.metadata["wash_locked_tickers"] == ["MSFT"]
    assert res.metadata["estimated_tax_impact_fraction"] < 0.0

    # Zero capital-gains budget prevents realizing gains on PEP above threshold
    # Force bench overweight in MSFT so optimizer wants to sell PEP, but budget=0 blocks net gain
    alloc_budget = TaxAwareDirectIndexingAllocator(
        tickers=list(data.assets),
        benchmark_weights={
            "KO": 0.20,
            "PEP": 0.05,
            "HD": 0.20,
            "LOW": 0.20,
            "MSFT": 0.35,
        },
        tax_aversion=1.0,
        capital_gains_budget=0.0,
    )
    state_no_lock = PortfolioState(
        as_of=as_of,
        nav=100_000.0,
        cash=0.0,
        weights=pd.Series(
            {"KO": 0.20, "PEP": 0.20, "HD": 0.20, "LOW": 0.20, "MSFT": 0.20}
        ),
        lots=(lots[1], lots[2], lots[3], lots[4]),  # no KO loss lot to offset PEP gain
    )
    res_budget = alloc_budget.allocate(
        data, cov_matrix=cov_df, portfolio_state=state_no_lock
    )
    assert res_budget.metadata["estimated_realized_gain_fraction"] <= 1e-5


def test_direct_indexing_sparse_combinatorial_and_backtest_tax_alpha() -> None:
    data, cov_df, bench = _make_direct_indexing_market()
    sparse_alloc = TaxAwareDirectIndexingAllocator(
        tickers=list(data.assets),
        benchmark_weights=bench,
        combinatorial_constraints=CombinatorialConstraintSpec(
            max_assets=3, min_position=0.10
        ),
    )
    res_sparse = sparse_alloc.allocate(data, cov_matrix=cov_df)
    w = res_sparse.weights.to_numpy(dtype=float)
    active = np.abs(w) > 1e-6
    assert int(np.sum(active)) <= 3
    assert np.all(w[active] >= 0.10 - 1e-5)

    # Full WalkForwardEngine tax-alpha comparison on synthetic equity drawdowns
    rng = np.random.default_rng(33)
    dates = pd.bdate_range("2024-01-01", periods=90)
    f = rng.normal(0.0004, 0.012, size=len(dates))
    rets = np.column_stack(
        [
            f + rng.normal(0.0, 0.002, len(dates)),
            f + rng.normal(0.0, 0.002, len(dates)),
            f - 0.002 + rng.normal(0.0, 0.002, len(dates)),  # chronic loser in pair
            f + 0.002 + rng.normal(0.0, 0.002, len(dates)),  # chronic winner in pair
        ]
    )
    px_df = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["A", "B", "C", "D"],
    )
    bt_data = MarketData(prices=px_df, risk_free_rate=0.02)
    rules = USTaxRules(short_term_rate=0.37)

    tax_alloc = TaxAwareDirectIndexingAllocator(
        tickers=["A", "B", "C", "D"],
        benchmark_weights=pd.Series(0.25, index=["A", "B", "C", "D"]),
        tax_rules=rules,
        tax_aversion=3.0,
        turnover_cost_bps=1.0,
    )
    blind_alloc = TaxAwareDirectIndexingAllocator(
        tickers=["A", "B", "C", "D"],
        benchmark_weights=pd.Series(0.25, index=["A", "B", "C", "D"]),
        tax_rules=rules,
        tax_aversion=0.0,
        enforce_wash_sale_lock=False,
        turnover_cost_bps=1.0,
    )
    splitter = RollingWindowSplitter(lookback_window=20)
    bt_tax = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=tax_alloc),
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=1.0),
        rebalance_freq="ME",
        tax_ledger=TaxLotLedger(rules=rules, lot_relief="hifo"),
        initial_nav=100_000.0,
        track_trial=False,
    ).run(bt_data)
    bt_blind = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=blind_alloc),
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=1.0),
        rebalance_freq="ME",
        tax_ledger=TaxLotLedger(rules=rules, lot_relief="hifo"),
        initial_nav=100_000.0,
        track_trial=False,
    ).run(bt_data)

    # Tax-aware harvesting captures higher tax alpha (lower net tax bill / larger credit)
    assert (
        bt_tax.metadata["tax_summary"]["tax_alpha"]
        >= bt_blind.metadata["tax_summary"]["tax_alpha"] - 1e-6
    )


def test_multi_account_asset_location_target_match_and_mv_modes() -> None:
    accounts = [
        AccountSpec("Brokerage", "taxable", balance=400_000.0),
        AccountSpec(
            "Trad401k",
            "tax_deferred",
            balance=400_000.0,
            allowed_assets={"BOND", "INDEX_EQ"},
        ),
        AccountSpec("RothIRA", "tax_exempt", balance=200_000.0),
    ]
    assets = ["BOND", "HIGH_GROWTH", "INDEX_EQ"]
    mu = pd.Series({"BOND": 0.06, "HIGH_GROWTH": 0.12, "INDEX_EQ": 0.08})
    cov = pd.DataFrame(
        np.diag([0.05**2, 0.22**2, 0.15**2]),
        index=assets,
        columns=assets,
    )
    ord_y = {"BOND": 0.055, "HIGH_GROWTH": 0.005, "INDEX_EQ": 0.005}
    qual_y = {"BOND": 0.0, "HIGH_GROWTH": 0.005, "INDEX_EQ": 0.015}
    turnover = {"BOND": 0.10, "HIGH_GROWTH": 0.80, "INDEX_EQ": 0.03}
    target_hh = pd.Series({"BOND": 0.40, "HIGH_GROWTH": 0.20, "INDEX_EQ": 0.40})

    loc = MultiAccountAssetLocationAllocator(
        accounts=accounts,
        ordinary_income_rate=0.37,
        short_term_cap_gains_rate=0.37,
        long_term_cap_gains_rate=0.20,
        deferred_withdrawal_tax_rate=0.25,
        exact_target_match=True,
    )
    res = loc.allocate(
        expected_returns=mu,
        cov_matrix=cov,
        ordinary_income_yield=ord_y,
        qualified_dividend_yield=qual_y,
        annual_turnover=turnover,
        target_household_weights=target_hh,
    )
    assert res.status == "OPTIMAL_ASSET_LOCATION"
    pd.testing.assert_series_equal(
        res.household_weights, target_hh, check_names=False, atol=1e-6
    )
    # Textbook tax-location rules:
    # 1. Trad401k allowed only {BOND, INDEX_EQ}; puts BOND heavily in Trad401k
    assert float(res.account_weights.loc["Trad401k", "HIGH_GROWTH"]) == pytest.approx(
        0.0, abs=1e-8
    )
    assert float(res.account_weights.loc["Trad401k", "BOND"]) > 0.80
    # 2. High-growth / high-turnover stock sits cleanly inside tax-exempt RothIRA
    assert float(res.account_weights.loc["RothIRA", "HIGH_GROWTH"]) > 0.90
    # 3. Location optimization generates strictly positive after-tax alpha over naive pro-rata splits
    assert res.location_tax_alpha > 0.0
    assert res.after_tax_expected_return > res.prorata_after_tax_return

    # Joint after-tax mean-variance mode (no target_household_weights)
    mv_res = loc.allocate(
        expected_returns=mu,
        cov_matrix=cov,
        ordinary_income_yield=ord_y,
        qualified_dividend_yield=qual_y,
        annual_turnover=turnover,
    )
    assert mv_res.status == "OPTIMAL_ASSET_LOCATION"
    assert float(mv_res.household_weights.sum()) == pytest.approx(1.0, abs=1e-6)
    assert mv_res.volatility > 0.0
