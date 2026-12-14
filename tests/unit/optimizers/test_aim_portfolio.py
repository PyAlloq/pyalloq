"""Unit tests for Multi-Speed Aim Portfolio (GarleanuPedersenAllocator)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import FlatBpsCostModel, RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import MarketData

from pyalloq import GarleanuPedersenAllocator, StrategyPipeline


def _make_gp_data(n_days: int = 140) -> MarketData:
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    # Slow persistent signal + fast noisy signal
    slow_sig = np.zeros((n_days, 3))
    fast_sig = rng.normal(0.0, 1.0, size=(n_days, 3))
    for t in range(1, n_days):
        slow_sig[t] = 0.985 * slow_sig[t - 1] + rng.normal(0.0, 0.15, size=3)

    rets = (
        0.002 * slow_sig + 0.0005 * fast_sig + rng.normal(0.0, 0.008, size=(n_days, 3))
    )
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["AAA", "BBB", "CCC"],
    )
    return MarketData(
        prices=prices,
        features={
            "sig_slow": pd.DataFrame(
                slow_sig, index=dates, columns=["AAA", "BBB", "CCC"]
            ),
            "sig_fast": pd.DataFrame(
                fast_sig, index=dates, columns=["AAA", "BBB", "CCC"]
            ),
        },
    )


def test_garleanu_pedersen_half_life_and_dt_attenuation() -> None:
    data = _make_gp_data()
    # Compare daily (dt=1) vs monthly (dt=21) step scaling for fast vs slow signals
    gp_daily = GarleanuPedersenAllocator(
        signal_keys=["sig_slow", "sig_fast"],
        half_lives_days={"sig_slow": 60.0, "sig_fast": 2.0},
        rebalance_dt_days=1.0,
        impact_lambda=0.05,
        market_neutral=True,
        weight_bounds=(-0.5, 0.5),
    )
    gp_monthly = GarleanuPedersenAllocator(
        signal_keys=["sig_slow", "sig_fast"],
        half_lives_days={"sig_slow": 60.0, "sig_fast": 2.0},
        rebalance_dt_days=21.0,
        impact_lambda=0.05,
        market_neutral=True,
        weight_bounds=(-0.5, 0.5),
    )
    res_d = gp_daily.allocate(data)
    res_m = gp_monthly.allocate(data)

    assert res_d.weights.sum() == pytest.approx(0.0, abs=1e-5)
    assert (
        res_d.metadata["step_persistences"]["sig_slow"]
        > res_d.metadata["step_persistences"]["sig_fast"]
    )
    # Over a 21-day rebalance step, 2-day fast persistence decays nearly to 0
    assert res_m.metadata["step_persistences"]["sig_fast"] < 0.01
    assert res_m.metadata["step_persistences"]["sig_slow"] > 0.75


def test_garleanu_pedersen_turnover_damping_and_auto_signals_backtest() -> None:
    data = _make_gp_data()
    prev_w = pd.Series({"AAA": 0.6, "BBB": 0.2, "CCC": 0.2})

    low_friction = GarleanuPedersenAllocator(impact_lambda=1e-4).allocate(
        data, current_weights=prev_w
    )
    high_friction = GarleanuPedersenAllocator(impact_lambda=5.0).allocate(
        data, current_weights=prev_w
    )
    turn_low = float((low_friction.weights - prev_w).abs().sum())
    turn_high = float((high_friction.weights - prev_w).abs().sum())
    assert turn_high <= turn_low + 1e-6

    # Default auto-signals (signal_keys=None) inside WalkForwardEngine
    pipe = StrategyPipeline(
        allocator=GarleanuPedersenAllocator(rebalance_dt_days=21.0, lookback=80)
    )
    bt = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=80),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(data)
    assert not bt.returns.empty
