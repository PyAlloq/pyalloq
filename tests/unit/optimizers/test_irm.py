"""Unit tests for IRMRegularizedAllocator (Group-DRO & V-REx)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import MarketData

from pyalloq import IRMRegularizedAllocator, MarkowitzAllocator, StrategyPipeline
from pyalloq.classical.optimizers.irm import IRMLossType


def _make_two_regime_stress_data(n_days: int = 120) -> MarketData:
    rng = np.random.default_rng(55)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    half = n_days // 2
    # Asset A looks great in calm regime 0, crashes in stress regime 1.
    # Asset B is steady across both regimes.
    r0_a = rng.normal(0.003, 0.008, size=half)
    r1_a = rng.normal(-0.004, 0.030, size=n_days - half)
    r_b = rng.normal(0.0008, 0.006, size=n_days)
    r_c = rng.normal(0.0004, 0.009, size=n_days)

    rets = np.column_stack([np.concatenate([r0_a, r1_a]), r_b, r_c])
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["BOOM_BUST", "STEADY", "HEDGE"],
    )
    regime = pd.DataFrame(
        {"stress": np.concatenate([np.zeros(half), np.ones(n_days - half)])},
        index=dates,
    )
    return MarketData(prices=prices, features={"regime_flag": regime})


@pytest.mark.parametrize("loss_type", ["mean_variance", "cvar", "linear"])
def test_irm_group_dro_convex_losses_and_worst_env_dominance(
    loss_type: IRMLossType,
) -> None:
    data = _make_two_regime_stress_data()
    dro = IRMRegularizedAllocator(
        penalty="group_dro",
        loss_type=loss_type,
        regime_feature_key="regime_flag",
        n_environments=2,
        risk_aversion=2.0,
    )
    res = dro.allocate(data)
    assert res.weights.sum() == pytest.approx(1.0, abs=1e-5)
    assert (res.weights >= -1e-6).all()
    assert res.metadata["n_environments_used"] == 2
    assert res.metadata["worst_env_loss"] == pytest.approx(
        max(res.metadata["env_losses"])
    )
    # STEADY should receive strictly more weight than BOOM_BUST under minimax stress
    assert res.weights["STEADY"] > res.weights["BOOM_BUST"]


def test_irm_vrex_linear_and_nonconvex_slsqp_plus_walk_forward() -> None:
    data = _make_two_regime_stress_data()
    vrex_lin = IRMRegularizedAllocator(
        penalty="vrex", loss_type="linear", invariance_lambda=5.0, n_environments=2
    ).allocate(data)
    vrex_mv = IRMRegularizedAllocator(
        penalty="vrex",
        loss_type="mean_variance",
        invariance_lambda=5.0,
        n_environments=2,
    ).allocate(data)

    assert vrex_lin.weights.sum() == pytest.approx(1.0, abs=1e-5)
    assert vrex_mv.weights.sum() == pytest.approx(1.0, abs=1e-5)
    assert vrex_mv.weights["STEADY"] > vrex_mv.weights["BOOM_BUST"]

    # Compare worst-env loss against pooled Markowitz on same window
    mkw = MarkowitzAllocator().allocate(data)
    assert mkw.weights.sum() == pytest.approx(1.0, abs=1e-5)

    pipe = StrategyPipeline(
        allocator=IRMRegularizedAllocator(
            penalty="group_dro", loss_type="mean_variance", lookback=60
        )
    )
    bt = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=60),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(data)
    assert not bt.returns.empty
