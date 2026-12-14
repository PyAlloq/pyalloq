"""Unit tests for FractionalKellyAllocator (empirical & drawdown-constrained log-growth)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import MarketData

from pyalloq import FractionalKellyAllocator, StrategyPipeline


def _make_kelly_data(n_days: int = 120) -> MarketData:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    r_high = rng.normal(0.0045, 0.012, size=n_days)
    r_low = rng.normal(0.0002, 0.020, size=n_days)
    r_neg = rng.normal(-0.0015, 0.018, size=n_days)
    # Inject a drawdown dip mid-sample so drawdown/CDaR constraints are binding
    r_high[40:46] -= 0.022
    prices = pd.DataFrame(
        {
            "HIGH_EDGE": 100.0 * np.cumprod(1.0 + r_high),
            "LOW_EDGE": 100.0 * np.cumprod(1.0 + r_low),
            "NEG_EDGE": 100.0 * np.cumprod(1.0 + r_neg),
        },
        index=dates,
    )
    return MarketData(prices=prices, risk_free_rate=0.02)


def test_fractional_kelly_cash_scaling_and_edge_tilt() -> None:
    data = _make_kelly_data()
    full = FractionalKellyAllocator(kelly_fraction=1.0, fully_invested=False).allocate(
        data
    )
    half = FractionalKellyAllocator(kelly_fraction=0.5, fully_invested=False).allocate(
        data
    )

    assert full.weights["HIGH_EDGE"] > 0.5
    assert full.weights["HIGH_EDGE"] > full.weights["LOW_EDGE"]
    assert full.weights["HIGH_EDGE"] > full.weights["NEG_EDGE"]
    assert half.weights["HIGH_EDGE"] == pytest.approx(
        0.5 * full.weights["HIGH_EDGE"], abs=1e-4
    )
    assert half.metadata["cash_weight"] == pytest.approx(
        1.0 - float(half.weights.sum()), abs=1e-6
    )


def test_drawdown_and_cdar_constrained_kelly() -> None:
    data = _make_kelly_data()
    unconstrained = FractionalKellyAllocator(
        kelly_fraction=1.0,
        fully_invested=False,
    ).allocate(data)
    dd_capped = FractionalKellyAllocator(
        kelly_fraction=1.0,
        fully_invested=False,
        max_drawdown=0.05,
    ).allocate(data)
    cdar_capped = FractionalKellyAllocator(
        kelly_fraction=1.0,
        fully_invested=False,
        max_cdar=0.04,
        cdar_alpha=0.90,
    ).allocate(data)

    assert dd_capped.metadata["in_sample_max_drawdown"] <= 0.05 + 1e-4
    assert (
        dd_capped.metadata["in_sample_max_drawdown"]
        < unconstrained.metadata["in_sample_max_drawdown"]
    )
    assert (
        cdar_capped.metadata["in_sample_max_drawdown"]
        < unconstrained.metadata["in_sample_max_drawdown"]
    )


def test_kelly_pipeline_preserves_cash_weight_in_walk_forward() -> None:
    data = _make_kelly_data(n_days=90)
    pipe = StrategyPipeline(
        allocator=FractionalKellyAllocator(
            kelly_fraction=0.5, lookback=30, fully_invested=False
        )
    )
    assert pipe.cov_estimator is None
    assert pipe.returns_estimator is None

    w = pipe.generate_weights(data)
    assert float(w.sum()) <= 0.51

    bt = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=30),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(data)
    assert not bt.returns.empty
