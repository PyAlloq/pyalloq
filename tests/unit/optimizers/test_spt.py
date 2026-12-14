"""Unit and Phase 1a-bridge integration tests for Stochastic Portfolio Theory (SPT) FGPs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import ExogenousDataset, FeatureRole, FeatureScope, MarketData
from pyalloq_features import ExogenousFeatureBridge

from pyalloq import (
    DiversityWeightedAllocator,
    EntropyWeightedAllocator,
    MarketDiversityDiagnostic,
    RankBasedFGPAllocator,
    StrategyPipeline,
)


def _make_mcap_data(n_days: int = 80) -> MarketData:
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rets = rng.normal(0.0006, 0.015, size=(n_days, 4))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["MEGA", "LARGE", "MID", "SMALL"],
    )
    shares = pd.DataFrame(
        {
            "MEGA": np.full(n_days, 50.0),
            "LARGE": np.full(n_days, 20.0),
            "MID": np.full(n_days, 5.0),
            "SMALL": np.full(n_days, 1.0),
        },
        index=dates,
    )
    mcap = prices * shares
    return MarketData(prices=prices, features={"market_cap": mcap})


def test_diversity_weighted_closed_form_and_p_interpolation() -> None:
    data = _make_mcap_data()
    mu_raw = data.features["market_cap"].iloc[-1]
    mu = mu_raw / mu_raw.sum()

    res_cap = DiversityWeightedAllocator(p=1.0).allocate(data)
    pd.testing.assert_series_equal(res_cap.weights, mu, check_names=False, atol=1e-10)

    res_half = DiversityWeightedAllocator(p=0.5).allocate(data)
    assert res_half.weights.sum() == pytest.approx(1.0)
    assert (res_half.weights >= 0.0).all()
    # Smaller assets get strictly higher relative weight than under cap weighting
    assert res_half.weights["SMALL"] > mu["SMALL"]
    assert res_half.weights["MEGA"] < mu["MEGA"]
    assert res_half.metadata["diversity_p"] > 0.0


def test_entropy_weighted_and_rank_based_fgp() -> None:
    data = _make_mcap_data()
    for c_val in (0.0, 1.0):
        res = EntropyWeightedAllocator(c=c_val).allocate(data)
        assert res.weights.sum() == pytest.approx(1.0)
        assert (res.weights >= 0.0).all()
        assert res.metadata["shannon_entropy"] > 0.0

    rank_res = RankBasedFGPAllocator(top_k=2, exponent=0.5).allocate(data)
    assert rank_res.weights.sum() == pytest.approx(1.0)
    assert rank_res.weights["MID"] == pytest.approx(0.0)
    assert rank_res.weights["SMALL"] == pytest.approx(0.0)
    assert rank_res.metadata["top_k_active"] == 2


def test_spt_missing_market_cap_fallback_and_strict_mode() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)
    data = MarketData(
        prices=pd.DataFrame(
            {"A": np.linspace(10, 11, 10), "B": np.linspace(20, 22, 10)},
            index=dates,
        )
    )
    with pytest.warns(UserWarning, match="Market capitalization"):
        res = DiversityWeightedAllocator(allow_equal_weight_fallback=True).allocate(
            data
        )
    assert res.status == "FALLBACK_EQUAL_WEIGHT"
    assert res.weights["A"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="requires market capitalization"):
        DiversityWeightedAllocator(allow_equal_weight_fallback=False).allocate(data)


def test_market_diversity_diagnostic_and_exogenous_bridge_backtest() -> None:
    dates = pd.bdate_range("2024-01-02", periods=90)
    rng = np.random.default_rng(11)
    rets = rng.normal(0.0004, 0.012, size=(len(dates), 3))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["AAPL", "MSFT", "GOOGL"],
    )
    shares_ds = ExogenousDataset(
        data=pd.DataFrame(
            {
                "observation_date": ["2023-12-31", "2023-12-31", "2023-12-31"],
                "release_timestamp": [
                    "2024-01-03T22:30:00Z",
                    "2024-01-03T22:30:00Z",
                    "2024-01-03T22:30:00Z",
                ],
                "ticker": ["AAPL", "MSFT", "GOOGL"],
                "shares_outstanding": [
                    15_000_000_000.0,
                    7_400_000_000.0,
                    12_000_000_000.0,
                ],
            }
        ),
        value_cols=("shares_outstanding",),
        scope=FeatureScope.ASSET,
        role=FeatureRole.CONTEXT,
        source="sec_edgar_companyfacts",
        frequency="quarterly",
        ticker_col="ticker",
    )
    raw_data = MarketData(prices=prices)
    enriched = ExogenousFeatureBridge([shares_ds], compute_market_cap=True).transform(
        raw_data
    )

    diag = MarketDiversityDiagnostic.compute(enriched, window=20)
    assert not diag["excess_growth_rate"].dropna().empty
    assert (diag["excess_growth_rate"].dropna() >= 0.0).all()

    pipe = StrategyPipeline(allocator=DiversityWeightedAllocator(p=0.5))
    bt = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=20),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(enriched)
    assert not bt.returns.empty
