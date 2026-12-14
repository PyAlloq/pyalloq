"""Unit tests for FX MarketData contract and CurrencyHedgedAllocator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import CovariateKey, MarketData, ObjectiveFunction, StrategyPipeline

from pyalloq import CurrencyHedgedAllocator


def _make_global_fx_market(
    n_days: int = 160,
    *,
    prices_in_local: bool = True,
    eur_carry: float = 0.015,
    jpy_carry: float = 0.045,
) -> MarketData:
    rng = np.random.default_rng(2025)
    dates = pd.bdate_range("2024-01-01", periods=n_days)

    # Orthogonal common shock so EUR has positive equity correlation while JPY is safe-haven negative!
    mkt = rng.normal(0.0004, 0.010, size=n_days)
    r_eur_fx = 0.45 * mkt + rng.normal(0.0, 0.006, size=n_days)
    r_jpy_fx = -0.55 * mkt + rng.normal(0.0, 0.007, size=n_days)

    r_us = 1.0 * mkt + rng.normal(0.0001, 0.005, size=n_days)
    r_eu_loc = 0.9 * mkt + rng.normal(0.0001, 0.005, size=n_days)
    r_jp_loc = 0.9 * mkt + rng.normal(0.0001, 0.005, size=n_days)

    eur_spot = 1.10 * np.cumprod(1.0 + r_eur_fx)
    jpy_spot = 0.0070 * np.cumprod(1.0 + r_jpy_fx)

    px_us = 100.0 * np.cumprod(1.0 + r_us)
    px_eu_loc = 100.0 * np.cumprod(1.0 + r_eu_loc)
    px_jp_loc = 15000.0 * np.cumprod(1.0 + r_jp_loc)

    if prices_in_local:
        prices = pd.DataFrame(
            {"US_EQ": px_us, "EU_EQ": px_eu_loc, "JP_EQ": px_jp_loc},
            index=dates,
        )
    else:
        prices = pd.DataFrame(
            {
                "US_EQ": px_us,
                "EU_EQ": px_eu_loc * eur_spot,
                "JP_EQ": px_jp_loc * jpy_spot,
            },
            index=dates,
        )

    fx_spot = pd.DataFrame({"EUR": eur_spot, "JPY": jpy_spot}, index=dates)
    fx_rate_diff = pd.DataFrame(
        {"EUR": np.full(n_days, eur_carry), "JPY": np.full(n_days, jpy_carry)},
        index=dates,
    )
    cross_sec = pd.DataFrame(
        {"currency": ["USD", "EUR", "JPY"]},
        index=["US_EQ", "EU_EQ", "JP_EQ"],
    )
    return MarketData(
        prices=prices,
        features={
            CovariateKey.FX_SPOT.value: fx_spot,
            CovariateKey.FX_RATE_DIFF.value: fx_rate_diff,
        },
        cross_sectional=cross_sec,
        risk_free_rate=0.04,
        risk_aversion=3.0,
        base_currency="USD",
        prices_in_local_currency=prices_in_local,
    )


def test_market_data_fx_contract_conversion_and_validation() -> None:
    data = _make_global_fx_market(n_days=40, prices_in_local=True)
    usd_prices = data.to_base_currency_prices()
    expected_eu = (
        data.prices["EU_EQ"].to_numpy()
        * data.features[CovariateKey.FX_SPOT.value]["EUR"].to_numpy()
    )
    assert np.allclose(usd_prices["EU_EQ"].to_numpy(), expected_eu)
    assert np.allclose(usd_prices["US_EQ"].to_numpy(), data.prices["US_EQ"].to_numpy())

    sliced = data.slice_time(pd.Timestamp(data.prices.index[-1]), lookback=20)
    assert sliced.base_currency == "USD"
    assert sliced.prices_in_local_currency is True

    # Missing currency metadata raises clear error
    bad_data = MarketData(
        prices=data.prices,
        features=data.features,
        base_currency="USD",
        prices_in_local_currency=True,
    )
    with pytest.raises(ValueError, match="currency"):
        bad_data.to_base_currency_prices()


@pytest.mark.parametrize("prices_in_local", [True, False])
def test_currency_hedged_min_vol_and_correlation_hedge_ratios(
    prices_in_local: bool,
) -> None:
    data = _make_global_fx_market(n_days=180, prices_in_local=prices_in_local)
    alloc = CurrencyHedgedAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_VOLATILITY,
        weight_bounds=(0.15, 0.60),
        hedge_ratio_bounds=(0.0, 1.0),
    )
    res = alloc.allocate(data)
    assert res.status == "OPTIMAL_CURRENCY_HEDGED"
    assert float(res.weights.sum()) == pytest.approx(1.0, abs=1e-5)

    # Joint FX hedging strictly reduces portfolio volatility
    assert (
        res.metadata["hedged_volatility"] <= res.metadata["unhedged_volatility"] + 1e-8
    )
    assert res.metadata["volatility_reduction"] > 0.0

    # EUR has positive equity correlation (hedging lowers total risk), whereas JPY has negative
    # equity correlation (leaving more JPY unhedged offsets equity drawdowns!)
    hr = res.metadata["hedge_ratios"]
    assert 0.0 <= hr["EUR"] <= 1.0 + 1e-5
    assert 0.0 <= hr["JPY"] <= 1.0 + 1e-5
    assert hr["EUR"] > hr["JPY"]


def test_currency_hedged_carry_sensitivity_efficient_return_and_backtest() -> None:
    # Compare positive vs negative JPY CIP carry under MAX_RETURN
    pos_carry_data = _make_global_fx_market(n_days=150, jpy_carry=0.06, eur_carry=0.05)
    neg_carry_data = _make_global_fx_market(
        n_days=150, jpy_carry=-0.06, eur_carry=-0.05
    )

    alloc = CurrencyHedgedAllocator(
        tickers=pos_carry_data.assets,
        objective=ObjectiveFunction.MAX_RETURN,
        risk_aversion=1.5,
        hedge_ratio_bounds=(0.0, 1.0),
        weight_bounds=(0.20, 0.50),
    )
    res_pos = alloc.allocate(pos_carry_data)
    res_neg = alloc.allocate(neg_carry_data)
    assert (
        res_pos.metadata["hedge_ratios"]["JPY"]
        > res_neg.metadata["hedge_ratios"]["JPY"]
    )
    assert res_pos.metadata["fx_carry_return"] > 0.0

    # EFFICIENT_RETURN mode
    eff_alloc = CurrencyHedgedAllocator(
        tickers=pos_carry_data.assets,
        objective=ObjectiveFunction.EFFICIENT_RETURN,
        target_return=0.05,
        weight_bounds=(0.0, 0.70),
    )
    res_eff = eff_alloc.allocate(pos_carry_data)
    assert res_eff.status == "OPTIMAL_CURRENCY_HEDGED"
    assert float(res_eff.expected_return or 0.0) >= 0.05 - 1e-4

    # Single-currency fallback (all USD)
    usd_only = MarketData(
        prices=pos_carry_data.prices[["US_EQ", "EU_EQ"]], risk_free_rate=0.03
    )
    res_usd = CurrencyHedgedAllocator(
        tickers=["US_EQ", "EU_EQ"], objective=ObjectiveFunction.MIN_VOLATILITY
    ).allocate(usd_only)
    assert res_usd.metadata["hedge_weights"] == {}

    # WalkForwardEngine integration
    bt = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=alloc),
        splitter=RollingWindowSplitter(lookback_window=60),
        rebalance_freq="ME",
        track_trial=False,
    ).run(pos_carry_data)
    assert not bt.returns.empty
