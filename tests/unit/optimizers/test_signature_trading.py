"""Unit tests for Convex Signature Trading (SignaturePortfolioAllocator)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import MarketData

from pyalloq import SignaturePortfolioAllocator, StrategyPipeline
from pyalloq.classical.optimizers.signature_trading import (
    SignatureMode,
    augment_lead_lag,
    compute_truncated_signature,
)


def _make_sig_data(n_days: int = 100, n_assets: int = 4) -> MarketData:
    rng = np.random.default_rng(31)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    # Create nonlinear lead-lag / momentum pattern
    base = rng.normal(0.0005, 0.012, size=(n_days, n_assets))
    for t in range(2, n_days):
        base[t, 0] += 0.2 * base[t - 1, 1]
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + base, axis=0),
        index=dates,
        columns=[f"A{i}" for i in range(n_assets)],
    )
    return MarketData(prices=prices)


def test_truncated_signature_and_lead_lag_dimensions() -> None:
    path = np.column_stack([np.linspace(0, 1, 12), np.cumsum(np.ones(12) * 0.01)])
    s2 = compute_truncated_signature(path, depth=2)
    s3 = compute_truncated_signature(path, depth=3)
    assert s2.shape == (1 + 2 + 4,)
    assert s3.shape == (1 + 2 + 4 + 8,)
    assert s2[0] == pytest.approx(1.0)

    ll = augment_lead_lag(path[:, 1:2])
    assert ll.shape == (2 * 12 - 1, 2)


@pytest.mark.parametrize("mode", ["per_asset", "factor", "joint"])
def test_signature_allocator_modes_and_constraints(mode: SignatureMode) -> None:
    data = _make_sig_data(n_days=80, n_assets=3)
    alloc = SignaturePortfolioAllocator(
        mode=mode,
        depth=2,
        window=12,
        lookback=70,
        lead_lag=(mode != "factor"),
        weight_bounds=(0.0, 0.6),
    )
    assert alloc.requires_cov is False
    assert alloc.requires_returns is False

    res = alloc.allocate(data)
    assert res.weights.sum() == pytest.approx(1.0, abs=1e-5)
    assert (res.weights >= -1e-6).all()
    assert (res.weights <= 0.6 + 1e-6).all()
    assert res.metadata["mode"] == mode


def test_signature_dimension_guard_and_depth3_per_asset_scaling() -> None:
    huge_joint = _make_sig_data(n_days=60, n_assets=20)
    with pytest.raises(ValueError, match="max_signature_dim"):
        SignaturePortfolioAllocator(
            mode="joint", depth=3, window=10, max_signature_dim=512
        ).allocate(huge_joint)

    # per_asset mode scales linearly to N=20 without blowing up dimension
    per_asset = SignaturePortfolioAllocator(
        mode="per_asset", depth=2, window=10, lookback=50, lead_lag=True
    ).allocate(huge_joint)
    assert per_asset.weights.sum() == pytest.approx(1.0, abs=1e-5)


def test_signature_walk_forward_integration() -> None:
    data = _make_sig_data(n_days=90, n_assets=3)
    pipe = StrategyPipeline(
        allocator=SignaturePortfolioAllocator(mode="per_asset", window=10, lookback=40)
    )
    bt = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=40),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(data)
    assert not bt.returns.empty
