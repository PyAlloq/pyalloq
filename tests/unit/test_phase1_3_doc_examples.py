"""Offline runnable regression tests for Phase 1-3 documentation examples."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_backtest import (
    FlatBpsCostModel,
    MarginDeleveragingHook,
    PerformanceAttributor,
    RollingWindowSplitter,
    ScheduleFinancingModel,
    WalkForwardEngine,
)
from pyalloq_core import (
    CombinatorialConstraintSpec,
    CovariateKey,
    ExogenousDataset,
    MarketData,
    ObjectiveFunction,
    StrategyPipeline,
    TaxLotLedger,
    USTaxRules,
)
from pyalloq_core.features import FeatureRole, FeatureScope
from pyalloq_data_connector import (
    BaseMicrostructureClient,
    TabularSecurityMasterMapper,
)
from pyalloq_features import ExogenousFeatureBridge, RegimeInvariantFeatureSelector

from pyalloq import (
    AccountSpec,
    CentralBookOptimizer,
    CurrencyHedgedAllocator,
    DiversityWeightedAllocator,
    EntropyWeightedAllocator,
    EqualWeightAllocator,
    FractionalKellyAllocator,
    GarleanuPedersenAllocator,
    IRMRegularizedAllocator,
    LedoitWolfShrinkage,
    MarketDiversityDiagnostic,
    MarkowitzAllocator,
    MeanCVaRAllocator,
    MultiAccountAssetLocationAllocator,
    OLPSAllocator,
    RankBasedFGPAllocator,
    SignaturePortfolioAllocator,
    TaxAwareDirectIndexingAllocator,
)


def _make_sample_market(n_days: int = 120) -> MarketData:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    assets = ["US_TECH", "US_VALUE", "EU_IND", "SPY"]
    spy_r = rng.normal(0.0004, 0.010, size=n_days)
    betas = np.array([1.2, 0.85, 0.95, 1.0])
    idio = rng.normal(0.0001, 0.008, size=(n_days, len(assets)))
    idio[:, -1] = 0.0
    rets = np.outer(spy_r, betas) + idio
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets
    )
    mcap = pd.DataFrame(
        {
            "US_TECH": np.full(n_days, 120.0) * (prices["US_TECH"] / 100.0),
            "US_VALUE": np.full(n_days, 80.0) * (prices["US_VALUE"] / 100.0),
            "EU_IND": np.full(n_days, 50.0) * (prices["EU_IND"] / 100.0),
            "SPY": np.full(n_days, 200.0) * (prices["SPY"] / 100.0),
        },
        index=dates,
    )
    log_p = np.log(prices)
    sig_fast = log_p - log_p.shift(5)
    sig_slow = log_p - log_p.shift(21)
    reg_flag = pd.DataFrame(
        np.where(np.arange(n_days) < n_days // 2, 0.0, 1.0)[:, None].repeat(
            len(assets), axis=1
        ),
        index=dates,
        columns=assets,
    )
    return MarketData(
        prices=prices,
        features={
            "market_cap": mcap,
            "sig_fast_5d": sig_fast.bfill(),
            "sig_slow_63d": sig_slow.bfill(),
            "regime_flag": reg_flag,
        },
    )


def test_doc_exogenous_bitemporal_microstructure_and_entity_mapper() -> None:
    quotes = pd.DataFrame(
        [
            {
                "ts_event": "2024-03-01T14:30:00Z",
                "ticker": "AAPL",
                "bid_px": 100.00,
                "bid_sz": 200.0,
                "ask_px": 100.02,
                "ask_sz": 300.0,
            },
            {
                "ts_event": "2024-03-01T14:31:00Z",
                "ticker": "AAPL",
                "bid_px": 100.00,
                "bid_sz": 350.0,
                "ask_px": 100.02,
                "ask_sz": 250.0,
            },
            {
                "ts_event": "2024-03-01T14:32:00Z",
                "ticker": "AAPL",
                "bid_px": 100.01,
                "bid_sz": 150.0,
                "ask_px": 100.02,
                "ask_sz": 250.0,
            },
            {
                "ts_event": "2024-03-01T14:33:00Z",
                "ticker": "AAPL",
                "bid_px": 100.01,
                "bid_sz": 150.0,
                "ask_px": 100.03,
                "ask_sz": 400.0,
            },
        ]
    )
    ofi_df = BaseMicrostructureClient.aggregate_ofi(quotes)
    assert np.isclose(ofi_df["order_flow_imbalance"].iloc[0], 600.0 / 1550.0, atol=1e-6)

    trades = pd.DataFrame(
        [
            {
                "ts_event": "2024-03-01T14:30:00Z",
                "ticker": "AAPL",
                "price": 100.01,
                "size": 500.0,
                "side": "B",
            },
            {
                "ts_event": "2024-03-01T14:35:00Z",
                "ticker": "AAPL",
                "price": 100.02,
                "size": 500.0,
                "side": "B",
            },
        ]
    )
    vpin_df = BaseMicrostructureClient.aggregate_vpin(trades, n_buckets=2)
    assert np.isclose(vpin_df["vpin"].iloc[0], 1.0, atol=1e-6)

    master_df = pd.DataFrame(
        [
            {
                "vendor_id": "0001326801",
                "ticker": "FB",
                "effective_start": "2012-05-18",
                "effective_end": "2022-06-08",
            },
            {
                "vendor_id": "0001326801",
                "ticker": "META",
                "effective_start": "2022-06-09",
                "effective_end": "2099-12-31",
            },
        ]
    )
    mapper = TabularSecurityMasterMapper(master_df)
    raw = pd.DataFrame(
        [
            {"cik": "0001326801", "observation_date": "2021-01-15"},
            {"cik": "0001326801", "observation_date": "2024-01-15"},
        ]
    )
    resolved = mapper.resolve(
        raw, id_col="cik", as_of_col="observation_date", out_col="ticker"
    )
    assert list(resolved["ticker"]) == ["FB", "META"]

    data = _make_sample_market(40)
    ds = ExogenousDataset(
        data=pd.DataFrame(
            [
                {
                    "observation_date": data.prices.index[5].tz_localize("UTC"),
                    "release_timestamp": data.prices.index[5].tz_localize("UTC"),
                    "sofr_rate": 0.053,
                }
            ]
        ),
        source="nyfed_synthetic",
        scope=FeatureScope.MACRO,
        role=FeatureRole.REGIME,
        value_cols=("sofr_rate",),
    )
    enriched = ExogenousFeatureBridge([ds]).transform(data)
    assert "sofr_rate" in enriched.features


def test_doc_orthogonal_paradigms_suite() -> None:
    data = _make_sample_market(120)

    for alloc in (
        DiversityWeightedAllocator(p=0.5),
        EntropyWeightedAllocator(c=0.1),
        RankBasedFGPAllocator(top_k=3, exponent=0.5),
        OLPSAllocator(strategy="ons", lookback=60),
        FractionalKellyAllocator(kelly_fraction=0.5, lookback=90, max_cdar=0.25),
        SignaturePortfolioAllocator(mode="per_asset", depth=2, window=15, lookback=90),
        GarleanuPedersenAllocator(
            signal_keys=["sig_fast_5d", "sig_slow_63d"],
            half_lives_days={"sig_fast_5d": 5.0, "sig_slow_63d": 63.0},
            rebalance_dt_days=5.0,
        ),
        IRMRegularizedAllocator(
            penalty="group_dro",
            loss_type="mean_variance",
            n_environments=2,
            regime_feature_key="regime_flag",
        ),
    ):
        w_ser = StrategyPipeline(
            cov_estimator=LedoitWolfShrinkage(), allocator=alloc
        ).generate_weights(data)
        assert len(w_ser) == len(data.assets)
        assert np.all(np.isfinite(w_ser.to_numpy()))

    div_df = MarketDiversityDiagnostic.compute(data, p=0.5, window=40)
    assert {"diversity_p", "shannon_entropy", "excess_growth_rate"}.issubset(
        div_df.columns
    )

    sel = RegimeInvariantFeatureSelector(
        horizon=5, n_environments=2, regime_feature_key="regime_flag", top_k=2
    )
    sel.fit(data)
    selected = sel.transform(data)
    assert selected is not None


def test_doc_institutional_mandates_suite() -> None:
    data = _make_sample_market(100)
    spec = CombinatorialConstraintSpec(
        min_assets=2,
        max_assets=3,
        min_position=0.15,
        max_position=0.55,
    )
    for alloc in (
        MarkowitzAllocator(
            objective=ObjectiveFunction.MIN_VOLATILITY, combinatorial_constraints=spec
        ),
        MarkowitzAllocator(
            objective=ObjectiveFunction.MAX_SHARPE, combinatorial_constraints=spec
        ),
        MeanCVaRAllocator(beta=0.95, combinatorial_constraints=spec),
    ):
        w_ser = StrategyPipeline(
            cov_estimator=LedoitWolfShrinkage(), allocator=alloc
        ).generate_weights(data)
        active = np.abs(w_ser.to_numpy()) > 1e-4
        assert 2 <= int(np.sum(active)) <= 3

    borrow_rates = {"EU_IND": 0.15, "US_TECH": 0.004}
    financing = ScheduleFinancingModel(
        borrow_rates=borrow_rates, margin_mode="gross_long"
    )
    margin_hook = MarginDeleveragingHook(
        maintenance_margin=0.25, target_gross_leverage=3.0
    )
    ledger = TaxLotLedger(rules=USTaxRules(), lot_relief="min_tax")

    di_alloc = TaxAwareDirectIndexingAllocator(
        benchmark_weights={a: 0.25 for a in data.assets},
        tax_aversion=1.5,
        capital_gains_budget=0.05,
    )
    bt = WalkForwardEngine(
        pipeline=StrategyPipeline(
            cov_estimator=LedoitWolfShrinkage(), allocator=di_alloc
        ),
        splitter=RollingWindowSplitter(lookback_window=40),
        cost_model=FlatBpsCostModel(bps=5.0),
        financing_model=financing,
        risk_hooks=[margin_hook],
        tax_ledger=ledger,
        initial_nav=1_000_000.0,
    ).run(data)
    attr = PerformanceAttributor().attribute(bt, data)
    assert "tax_drag" in attr.summary().index

    central = CentralBookOptimizer(
        pods={
            "ls": MarkowitzAllocator(
                objective=ObjectiveFunction.MAX_RETURN,
                market_neutral=True,
                max_leverage=1.5,
            ),
            "ew": EqualWeightAllocator(),
        },
        crowding_penalty=1.0,
        hedge_instruments=["SPY"],
        target_factor_exposure=0.0,
    )
    c_res = central.allocate(data)
    assert np.isfinite(c_res.weights.to_numpy()).all()
    assert not central.crossing_ledger_df.empty

    cov = LedoitWolfShrinkage().estimate(data)
    mu = pd.Series([0.09, 0.07, 0.08, 0.07], index=data.assets)
    accounts = [
        AccountSpec("Brokerage", "taxable", balance=400_000.0),
        AccountSpec("Trad401k", "tax_deferred", balance=400_000.0),
        AccountSpec("RothIRA", "tax_exempt", balance=200_000.0),
    ]
    loc_res = MultiAccountAssetLocationAllocator(accounts=accounts).allocate(
        expected_returns=mu,
        cov_matrix=cov,
        target_household_weights=pd.Series(0.25, index=data.assets),
    )
    assert loc_res.location_tax_alpha >= -1e-9

    fx_spot = pd.DataFrame(
        {"EUR": np.linspace(1.08, 1.12, len(data.prices))},
        index=data.prices.index,
    )
    fx_diff = pd.DataFrame(
        {"EUR": np.full(len(data.prices), 0.015)}, index=data.prices.index
    )
    fx_md = MarketData(
        prices=data.prices,
        base_currency="USD",
        prices_in_local_currency=True,
        features={
            CovariateKey.FX_SPOT.value: fx_spot,
            CovariateKey.FX_RATE_DIFF.value: fx_diff,
        },
    )
    fx_alloc = CurrencyHedgedAllocator(
        tickers=list(data.assets),
        objective=ObjectiveFunction.MAX_RETURN,
        base_currency="USD",
        currency_map={
            "US_TECH": "USD",
            "US_VALUE": "USD",
            "EU_IND": "EUR",
            "SPY": "USD",
        },
        hedge_ratio_bounds=(0.0, 1.0),
    )
    fx_res = fx_alloc.allocate(fx_md)
    assert "EUR" in fx_res.metadata["hedge_ratios"]
