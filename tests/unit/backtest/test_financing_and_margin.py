"""Unit tests for Phase 3b ScheduleFinancingModel and MarginDeleveragingHook."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import (
    FlatBpsCostModel,
    MarginDeleveragingHook,
    PerformanceAttributor,
    RollingWindowSplitter,
    ScheduleFinancingModel,
    WalkForwardEngine,
)
from pyalloq_core import (
    BaseAllocator,
    CovariateKey,
    MarketData,
    OptimizationResult,
    StrategyPipeline,
)


class _FixedWeightsAllocator(BaseAllocator):
    requires_cov = False
    requires_returns = False

    def __init__(self, weights_dict: dict[str, float]) -> None:
        super().__init__(list(weights_dict.keys()))
        self._weights_dict = weights_dict

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        return OptimizationResult(
            weights=pd.Series(self._weights_dict),
            status="OPTIMAL",
            name="FixedWeights",
        )


def test_schedule_financing_model_modes_features_and_validation() -> None:
    with pytest.raises(ValueError, match="borrow_rates"):
        ScheduleFinancingModel(borrow_rates={"HTB": -0.05})
    with pytest.raises(ValueError, match="short_proceeds_fraction"):
        ScheduleFinancingModel(short_proceeds_fraction=1.5)
    with pytest.raises(ValueError, match="margin_mode"):
        ScheduleFinancingModel(margin_mode="invalid")  # type: ignore[arg-type]

    # Segregated 140/40 portfolio: long_exp=1.4, short_exp=0.4, net=1.0, gross=1.8
    w = pd.Series({"L1": 0.90, "L2": 0.50, "HTB": -0.25, "GC": -0.15})

    model_gross_long = ScheduleFinancingModel(
        borrow_rates={"HTB": 0.12},
        default_borrow_rate=0.004,
        short_rebate_haircut=0.005,
        margin_spread=0.015,
        margin_mode="gross_long",
    )
    bd = model_gross_long.calculate_daily_financing(w, risk_free_rate=0.04)
    expected_borrow = (0.25 * 0.12 + 0.15 * 0.004) / 252.0
    expected_rebate = (0.40 * (0.04 - 0.005)) / 252.0
    expected_margin = (0.40 * (0.04 + 0.015)) / 252.0
    assert bd.borrow_cost == pytest.approx(expected_borrow)
    assert bd.short_rebate == pytest.approx(expected_rebate)
    assert bd.margin_interest == pytest.approx(expected_margin)
    # Arbitrage-free carry check: 140/40 margin - rebate equals spread + haircut
    assert (bd.margin_interest - bd.short_rebate) == pytest.approx(
        0.40 * (0.015 + 0.005) / 252.0
    )

    # net_debit mode pays zero margin on dollar-matched 140/40
    model_net = ScheduleFinancingModel(
        margin_mode="net_debit",
        short_proceeds_fraction=0.0,
    )
    bd_net = model_net.calculate_daily_financing(w, risk_free_rate=0.04)
    assert bd_net.margin_interest == pytest.approx(0.0)
    assert bd_net.short_rebate == pytest.approx(0.0)

    # excess_gross mode charges on |w|_1 - 1.0 = 0.80
    model_excess = ScheduleFinancingModel(
        margin_mode="excess_gross",
        borrow_rate_feature_key="borrow_rates",
        funding_rate_feature_key=CovariateKey.SOFR_RATE.value,
        margin_spread=0.01,
    )
    bd_excess = model_excess.calculate_daily_financing(
        w,
        risk_free_rate=0.04,
        features_slice={
            "borrow_rates": pd.Series({"HTB": 0.20, "GC": 0.01}),
            CovariateKey.SOFR_RATE.value: pd.Series({"SOFR": 0.05}),
        },
    )
    assert bd_excess.borrow_cost == pytest.approx((0.25 * 0.20 + 0.15 * 0.01) / 252.0)
    assert bd_excess.margin_interest == pytest.approx((0.80 * (0.05 + 0.01)) / 252.0)


def test_margin_deleveraging_hook_validation_and_intramonth_liquidation() -> None:
    with pytest.raises(ValueError, match="maintenance_margin"):
        MarginDeleveragingHook(maintenance_margin=0.0)
    with pytest.raises(ValueError, match="target_gross_leverage"):
        MarginDeleveragingHook(maintenance_margin=0.5, target_gross_leverage=2.5)
    with pytest.raises(ValueError, match="liquidation_cost_multiplier"):
        MarginDeleveragingHook(liquidation_cost_multiplier=0.8)
    with pytest.raises(ValueError, match="max_drawdown_trigger"):
        MarginDeleveragingHook(max_drawdown_trigger=1.0)

    # Build 70 business days (~3 months) so rebalancing occurs monthly and mid-month crashes happen between rebalances
    dates = pd.bdate_range("2024-01-02", periods=70)
    rets = np.full((70, 3), 0.001, dtype=np.float64)
    # Sharp -22% shock on day 42 (mid-February/March between monthly rebalances)
    rets[42, 0] = -0.22
    rets[42, 1] = -0.22
    rets[42, 2] = 0.25  # short AAA/BBB? No, long A, B and short C hurts!
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["AAA", "BBB", "CCC"],
    )
    data = MarketData(prices=prices, risk_free_rate=0.03)

    # Direct rebalance-day breach check
    alloc = _FixedWeightsAllocator({"AAA": 1.4, "BBB": 1.4, "CCC": -0.8})
    hook = MarginDeleveragingHook(
        maintenance_margin=0.30,  # max allowed lev = 3.333 (portfolio starts at 3.6 -> rebalance call)
        target_gross_leverage=2.5,
        liquidation_cost_multiplier=2.0,
    )
    reb_bt = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=alloc),
        splitter=RollingWindowSplitter(lookback_window=20),
        cost_model=FlatBpsCostModel(bps=10.0),
        rebalance_freq="ME",
        risk_hooks=hook,
        track_trial=False,
    ).run(data)
    assert any(e["phase"] == "rebalance" for e in reb_bt.metadata["risk_events"])
    first_reb_w = reb_bt.weights.dropna().iloc[0]
    assert float(first_reb_w.abs().sum()) == pytest.approx(2.5, abs=1e-6)

    # Now test intramonth margin call triggered between monthly rebalances by day-42 crash
    safe_start_alloc = _FixedWeightsAllocator(
        {"AAA": 1.2, "BBB": 1.2, "CCC": -0.4}
    )  # gross = 2.8 <= 3.33
    intramonth_hook = MarginDeleveragingHook(
        maintenance_margin=0.30,
        target_gross_leverage=2.0,
        liquidation_cost_multiplier=2.5,
        max_drawdown_trigger=0.08,
        drawdown_target_leverage=1.1,
    )
    pipe = StrategyPipeline(allocator=safe_start_alloc)
    fin_model = ScheduleFinancingModel(
        borrow_rates={"CCC": 0.08},
        margin_spread=0.02,
        margin_mode="gross_long",
    )
    engine = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=20),
        cost_model=FlatBpsCostModel(bps=10.0),
        rebalance_freq="ME",
        financing_model=fin_model,
        risk_hooks=[intramonth_hook],
        initial_nav=1_000_000.0,
        track_trial=False,
    )
    bt = engine.run(data)

    risk_events = bt.metadata["risk_events"]
    assert len(risk_events) >= 1
    intramonth_events = [e for e in risk_events if e["phase"] == "intramonth"]
    assert len(intramonth_events) >= 1
    ev = intramonth_events[0]
    assert ev["cost_multiplier"] == pytest.approx(2.5)
    assert ev["metadata"]["post_gross_leverage"] == pytest.approx(1.1, abs=1e-6)

    # Next trading day entering weights reflect forced deleveraging down to ~1.1 gross leverage
    call_dt = pd.Timestamp(ev["date"])
    next_days = bt.weights.loc[bt.weights.index > call_dt].dropna()
    assert not next_days.empty
    assert float(next_days.iloc[0].abs().sum()) == pytest.approx(1.1, abs=1e-4)

    # Frictional attribution waterfall still reconciles cleanly even with intramonth liquidation trades
    attributor = PerformanceAttributor()
    attr_res = attributor.attribute(bt, data)
    wf = attr_res.frictional.waterfall_summary
    reconstructed = (
        float(wf["theoretical_paper_return"])
        + float(wf["alpha_decay_and_drift_drag"])
        + float(wf["spread_and_commission_drag"])
        + float(wf["market_impact_drag"])
        + float(wf["short_borrow_drag"])
    )
    assert reconstructed == pytest.approx(float(wf["net_realized_return"]), abs=1e-10)
