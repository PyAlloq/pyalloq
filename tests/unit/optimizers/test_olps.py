"""Unit tests for stateless-window Online Portfolio Selection (OLPSAllocator)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import MarketData

from pyalloq import OLPSAllocator, StrategyPipeline
from pyalloq.classical.optimizers.olps import OLPSStrategy


def _make_olps_data(n_days: int = 120, seed: int = 23) -> MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    # Mix of trending and mean-reverting dynamics
    rets = rng.normal(0.0005, 0.015, size=(n_days, 4))
    rets[:, 0] += 0.0006
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["A", "B", "C", "D"],
    )
    return MarketData(prices=prices)


@pytest.mark.parametrize("strategy", ["universal", "eg", "ons", "olmar", "pamr"])
def test_olps_strategies_valid_simplex_and_stateless_cpcv_invariance(
    strategy: OLPSStrategy,
) -> None:
    data_a = _make_olps_data(n_days=90, seed=23)
    data_b = _make_olps_data(n_days=90, seed=99)

    alloc = OLPSAllocator(strategy=strategy, lookback=60, seed=7)
    assert alloc.requires_cov is False
    assert alloc.requires_returns is False

    res_a1 = alloc.allocate(data_a)
    assert res_a1.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (res_a1.weights >= -1e-9).all()
    assert res_a1.metadata["n_steps_replayed"] == 59

    # Calling on a completely different window must NOT pollute subsequent calls on data_a
    _ = alloc.allocate(data_b)
    res_a2 = alloc.allocate(data_a)
    pd.testing.assert_series_equal(res_a1.weights, res_a2.weights)


def test_olps_walk_forward_integration_and_validation() -> None:
    data = _make_olps_data(n_days=100)
    pipe = StrategyPipeline(allocator=OLPSAllocator(strategy="ons", lookback=30))
    assert pipe.cov_estimator is None
    assert pipe.returns_estimator is None

    bt = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=30),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(data)
    assert not bt.returns.empty

    with pytest.raises(ValueError, match="Unsupported OLPS"):
        OLPSAllocator(strategy="invalid")  # type: ignore[arg-type]
