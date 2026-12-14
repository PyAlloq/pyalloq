"""Unit tests for Phase 0 WalkForwardEngine PortfolioState & BaseFinancingModel plumbing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pyalloq_agents.evaluation.benchmark import run_agent_backtest
from pyalloq_backtest import (
    ArenaEntry,
    BaseFinancingModel,
    BenchmarkArena,
    FinancingBreakdown,
    FlatBorrowFinancingModel,
    FlatBpsCostModel,
    MultiStrategyComparator,
    PerformanceAttributor,
    RollingWindowSplitter,
    WalkForwardEngine,
)
from pyalloq_core import (
    BaseAllocator,
    MarketData,
    OptimizationResult,
    PortfolioState,
    StrategyPipeline,
)

from pyalloq.classical.optimizers.naive import EqualWeightAllocator


def _make_sample_data(n_days: int = 80) -> MarketData:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rets = rng.normal(0.0005, 0.01, size=(n_days, 3))
    prices_arr = 100.0 * np.cumprod(1.0 + rets, axis=0)
    prices = pd.DataFrame(prices_arr, index=dates, columns=["AAA", "BBB", "CCC"])
    return MarketData(prices=prices, risk_free_rate=0.04)


class _LongShortFixedAllocator(BaseAllocator):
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
            name="LongShortFixed",
        )


class _CarryAndMarginFinancingModel(BaseFinancingModel):
    def calculate_daily_financing(
        self,
        weights: pd.Series,
        *,
        risk_free_rate: float = 0.0,
        features_slice: Mapping[str, Any] | None = None,
        portfolio_state: PortfolioState | None = None,
    ) -> FinancingBreakdown:
        short_exp = float(np.sum(np.maximum(0.0, -weights.to_numpy(dtype=np.float64))))
        gross_exp = float(weights.abs().sum())
        excess_lev = max(0.0, gross_exp - 1.0)
        return FinancingBreakdown(
            borrow_cost=short_exp * (0.02 / 252.0),
            short_rebate=short_exp * (0.01 / 252.0),
            margin_interest=excess_lev * (0.03 / 252.0),
        )


def test_flat_borrow_financing_matches_legacy_scalar() -> None:
    data = _make_sample_data(90)
    alloc = _LongShortFixedAllocator({"AAA": 0.9, "BBB": 0.5, "CCC": -0.4})
    pipeline = StrategyPipeline(allocator=alloc)
    splitter = RollingWindowSplitter(lookback_window=20)

    legacy_engine = WalkForwardEngine(
        pipeline=pipeline,
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        short_borrow_bps=150.0,
        track_trial=False,
    )
    model_engine = WalkForwardEngine(
        pipeline=pipeline,
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        financing_model=FlatBorrowFinancingModel(short_borrow_bps=150.0),
        track_trial=False,
    )

    res_legacy = legacy_engine.run(data)
    res_model = model_engine.run(data)

    pd.testing.assert_series_equal(res_legacy.returns, res_model.returns)
    pd.testing.assert_series_equal(res_legacy.costs, res_model.costs)
    assert res_legacy.metadata["financing_breakdown"][
        "total_borrow_cost"
    ] == pytest.approx(res_model.metadata["financing_breakdown"]["total_borrow_cost"])


def test_custom_financing_model_and_attribution_waterfall() -> None:
    data = _make_sample_data(90)
    alloc = _LongShortFixedAllocator({"AAA": 0.9, "BBB": 0.5, "CCC": -0.4})
    pipeline = StrategyPipeline(allocator=alloc)

    engine = WalkForwardEngine(
        pipeline=pipeline,
        splitter=RollingWindowSplitter(lookback_window=20),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        financing_model=_CarryAndMarginFinancingModel(),
        initial_nav=1_000_000.0,
        track_trial=False,
    )
    res = engine.run(data)

    fb = res.metadata["financing_breakdown"]
    assert fb["initial_nav"] == pytest.approx(1_000_000.0)
    assert fb["terminal_nav"] > 0.0
    assert fb["total_borrow_cost"] > 0.0
    assert fb["total_short_rebate"] > 0.0
    assert fb["total_margin_interest"] > 0.0
    assert fb["total_financing_drag"] == pytest.approx(
        fb["total_borrow_cost"] + fb["total_margin_interest"] - fb["total_short_rebate"]
    )

    assert res.cost_breakdown is not None
    assert {"short_rebate", "margin_interest", "net_financing_cost"}.issubset(
        set(res.cost_breakdown.columns)
    )

    # Attribution waterfall still balances identically
    attributor = PerformanceAttributor()
    attr_res = attributor.attribute(res, data)
    wf = attr_res.frictional.waterfall_summary
    reconstructed = (
        float(wf["theoretical_paper_return"])
        + float(wf["alpha_decay_and_drift_drag"])
        + float(wf["spread_and_commission_drag"])
        + float(wf["market_impact_drag"])
        + float(wf["short_borrow_drag"])
    )
    assert reconstructed == pytest.approx(float(wf["net_realized_return"]), abs=1e-10)


def test_walk_forward_passes_observable_portfolio_state() -> None:
    data = _make_sample_data(90)
    observed: list[PortfolioState] = []

    class RecordingAllocator(BaseAllocator):
        requires_cov = False
        requires_returns = False

        def allocate(
            self,
            data: MarketData,
            cov_matrix: pd.DataFrame | None = None,
            expected_returns: pd.Series | None = None,
            portfolio_state: PortfolioState | None = None,
            **kwargs: Any,
        ) -> OptimizationResult:
            assert portfolio_state is not None
            observed.append(portfolio_state)
            return OptimizationResult(
                weights=pd.Series(1.0 / len(data.assets), index=data.assets),
                status="OPTIMAL",
                name="Recording",
            )

    engine = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=RecordingAllocator(tickers=data.assets)),
        splitter=RollingWindowSplitter(lookback_window=20),
        cost_model=FlatBpsCostModel(bps=0.0),
        rebalance_freq="ME",
        initial_nav=50_000.0,
        track_trial=False,
    )
    res = engine.run(data)

    assert len(observed) >= 2
    first_state = observed[0]
    assert first_state.nav == pytest.approx(50_000.0)
    assert first_state.cash == pytest.approx(50_000.0)
    assert first_state.gross_exposure == pytest.approx(0.0)

    later_state = observed[1]
    assert later_state.gross_exposure == pytest.approx(1.0, abs=1e-6)
    assert later_state.shares is not None
    assert float(later_state.shares.sum()) > 0.0
    assert res.metadata["financing_breakdown"]["terminal_nav"] > 0.0


def test_plumbing_through_comparator_arena_and_agent_runner() -> None:
    data = _make_sample_data(90)
    alloc = _LongShortFixedAllocator({"AAA": 0.9, "BBB": 0.5, "CCC": -0.4})
    pipeline = StrategyPipeline(allocator=alloc)
    fin = _CarryAndMarginFinancingModel()
    splitter = RollingWindowSplitter(lookback_window=20)

    comp = MultiStrategyComparator(
        pipelines={"LS": pipeline},
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=5.0),
        financing_model=fin,
        initial_nav=250_000.0,
        track_trial=False,
    )
    comp_res = comp.run(data)
    assert (
        comp_res.results["LS"].metadata["financing_breakdown"]["total_margin_interest"]
        > 0.0
    )

    arena = BenchmarkArena(
        entries=[
            ArenaEntry("LS", "classical", pipeline),
            ArenaEntry(
                "EW", "classical", StrategyPipeline(EqualWeightAllocator(data.assets))
            ),
        ],
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=5.0),
        financing_model=fin,
        initial_nav=250_000.0,
        run_cscv_pbo=False,
    )
    arena_res = arena.run(data)
    assert (
        arena_res.comparison.results["LS"].metadata["financing_breakdown"][
            "total_borrow_cost"
        ]
        > 0.0
    )

    agent_res = run_agent_backtest(
        pipeline=pipeline,
        data=data,
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=5.0),
        financing_model=fin,
        initial_nav=100_000.0,
        track_trial=False,
    )
    assert agent_res.metadata["financing_breakdown"]["total_short_rebate"] > 0.0
