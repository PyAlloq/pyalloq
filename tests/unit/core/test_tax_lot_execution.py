"""Unit tests for full TaxLotLedger execution and WalkForwardEngine after-tax attribution."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import (
    FlatBpsCostModel,
    PerformanceAttributor,
    RollingWindowSplitter,
    WalkForwardEngine,
)
from pyalloq_core import (
    BaseAllocator,
    MarketData,
    OptimizationResult,
    StrategyPipeline,
    TaxLot,
    TaxLotLedger,
    USTaxRules,
)


def _sample_three_lot_ledger(method: str) -> TaxLotLedger:
    rules = USTaxRules(
        short_term_rate=0.37,
        long_term_rate=0.20,
        long_term_holding_days=365,
        wash_sale_window_days=30,
        substantially_identical_groups={"SPY": ("IVV",)},
    )
    lots = [
        # L_old_gain: long-term gain at price 110 -> gain=30/sh * 0.20 = 6.00 tax/sh
        TaxLot("L_old_gain", "SPY", 10.0, 80.0, pd.Timestamp("2022-01-01")),
        # L_recent_high: short-term loss at price 110 -> gain=-20/sh * 0.37 = -7.40 tax/sh
        TaxLot("L_recent_high", "SPY", 10.0, 130.0, pd.Timestamp("2024-03-01")),
        # L_mid: short-term small gain at price 110 -> gain=5/sh * 0.37 = 1.85 tax/sh
        TaxLot("L_mid", "SPY", 10.0, 105.0, pd.Timestamp("2024-02-01")),
    ]
    return TaxLotLedger(lots=lots, rules=rules, lot_relief=method)  # type: ignore[arg-type]


def test_tax_lot_relief_methods_and_partial_split() -> None:
    sold_dt = pd.Timestamp("2024-06-01")

    # FIFO picks oldest first (L_old_gain, then partial L_mid)
    fifo = _sample_three_lot_ledger("fifo")
    ev_fifo = fifo.execute_sell("SPY", 15.0, 110.0, sold_dt)
    assert [e.lot_id for e in ev_fifo] == ["L_old_gain", "L_mid"]
    assert ev_fifo[0].shares_sold == pytest.approx(10.0)
    assert ev_fifo[1].shares_sold == pytest.approx(5.0)
    assert fifo.total_shares("SPY") == pytest.approx(15.0)

    # LIFO picks newest first (L_recent_high, then L_mid)
    lifo = _sample_three_lot_ledger("lifo")
    ev_lifo = lifo.execute_sell("SPY", 15.0, 110.0, sold_dt)
    assert [e.lot_id for e in ev_lifo] == ["L_recent_high", "L_mid"]

    # HIFO picks highest basis first (130 -> 105)
    hifo = _sample_three_lot_ledger("hifo")
    ev_hifo = hifo.execute_sell("SPY", 15.0, 110.0, sold_dt)
    assert [e.lot_id for e in ev_hifo] == ["L_recent_high", "L_mid"]

    # MIN_TAX picks lowest tax impact per share: L_recent_high (-7.40), then L_mid (+1.85) BEFORE L_old_gain (+6.00)
    mintax = _sample_three_lot_ledger("min_tax")
    ev_min = mintax.execute_sell("SPY", 15.0, 110.0, sold_dt)
    assert [e.lot_id for e in ev_min] == ["L_recent_high", "L_mid"]
    assert ev_min[0].tax_liability == pytest.approx(10.0 * (-20.0) * 0.37)

    # Read-only estimate_sale_tax_rate does not mutate open lots
    rate_per_dollar, harvestable = mintax.estimate_sale_tax_rate("SPY", 110.0, sold_dt)
    assert mintax.total_shares("SPY") == pytest.approx(15.0)
    assert harvestable == pytest.approx(0.0)
    assert rate_per_dollar == pytest.approx(((110.0 - 105.0) / 110.0) * 0.37)


def test_wash_sale_lookback_and_lookforward_including_identical_groups() -> None:
    rules = USTaxRules(substantially_identical_groups={"SPY": ("IVV",)})

    # 1. Lookback wash sale: recent sibling lot acquired 10 days before loss sale
    lb_ledger = TaxLotLedger(
        lots=[
            TaxLot("OLD_SPY", "SPY", 10.0, 120.0, pd.Timestamp("2023-01-01")),
            TaxLot("NEW_IVV", "IVV", 10.0, 100.0, pd.Timestamp("2024-05-15")),
        ],
        rules=rules,
    )
    evs = lb_ledger.execute_sell("SPY", 10.0, 100.0, pd.Timestamp("2024-05-25"))
    assert len(evs) == 1
    assert evs[0].wash_sale_disallowed is True
    assert evs[0].tax_liability == pytest.approx(0.0)
    ivv_lot = lb_ledger.lots_for_ticker("IVV")[0]
    # Disallowed $200 loss added onto $100 basis across 10 shares -> $120/share basis
    assert ivv_lot.cost_basis == pytest.approx(120.0)

    # 2. Lookforward wash sale: sell SPY at a loss cleanly, then buy IVV 12 days later
    lf_ledger = TaxLotLedger(
        lots=[TaxLot("L1", "SPY", 10.0, 120.0, pd.Timestamp("2023-01-01"))],
        rules=rules,
    )
    sell_sum = lf_ledger.execute_rebalance(
        {"SPY": 0.0}, {"SPY": 100.0}, pd.Timestamp("2024-05-01")
    )
    assert sell_sum.total_realized_gain == pytest.approx(-200.0)
    assert sell_sum.net_tax_impact < 0.0

    # enforce_wash_sale_lock=True blocks buying IVV within 30 days
    blocked_sum = lf_ledger.execute_rebalance(
        {"IVV": 10.0},
        {"IVV": 100.0},
        pd.Timestamp("2024-05-10"),
        enforce_wash_sale_lock=True,
    )
    assert lf_ledger.total_shares("IVV") == pytest.approx(0.0)
    assert blocked_sum.wash_sale_disallowed_loss == pytest.approx(0.0)

    # Without lock enforcement, buying IVV triggers lookforward deferral & basis bump
    buy_sum = lf_ledger.execute_rebalance(
        {"IVV": 10.0},
        {"IVV": 100.0},
        pd.Timestamp("2024-05-13"),
        enforce_wash_sale_lock=False,
    )
    assert buy_sum.wash_sale_disallowed_loss == pytest.approx(200.0)
    assert buy_sum.net_tax_impact > 0.0  # reverses the earlier loss tax credit
    assert lf_ledger.lots_for_ticker("IVV")[0].cost_basis == pytest.approx(120.0)


class _SwitchingAllocator(BaseAllocator):
    requires_cov = False
    requires_returns = False

    def __init__(self) -> None:
        super().__init__(["WIN", "LOSE"])

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        # Alternate dominant weights each rebalance to realize gains/losses
        step = len(data.prices) % 2
        w = {"WIN": 0.8, "LOSE": 0.2} if step == 0 else {"WIN": 0.2, "LOSE": 0.8}
        return OptimizationResult(weights=pd.Series(w), status="OPTIMAL", name="Switch")


def test_walk_forward_tax_ledger_idempotency_and_attribution_waterfall() -> None:
    dates = pd.bdate_range("2024-01-01", periods=80)
    prices = pd.DataFrame(
        {
            "WIN": np.linspace(100.0, 140.0, len(dates)),
            "LOSE": np.linspace(100.0, 80.0, len(dates)),
        },
        index=dates,
    )
    data = MarketData(prices=prices, risk_free_rate=0.02)

    base_ledger = TaxLotLedger(
        rules=USTaxRules(short_term_rate=0.35), lot_relief="hifo"
    )
    pipe = StrategyPipeline(allocator=_SwitchingAllocator())
    splitter = RollingWindowSplitter(lookback_window=20)

    eng_credit = WalkForwardEngine(
        pipeline=pipe,
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        tax_ledger=base_ledger,
        initial_nav=100_000.0,
        allow_tax_loss_credit=True,
        track_trial=False,
    )
    bt1 = eng_credit.run(data)
    bt2 = eng_credit.run(data)

    # Cloning preserves exact idempotency across repeated runs
    assert len(base_ledger.lots) == 0
    pd.testing.assert_series_equal(bt1.returns, bt2.returns)
    assert "tax_summary" in bt1.metadata
    assert bt1.cost_breakdown is not None
    assert "tax_cost" in bt1.cost_breakdown.columns
    assert bt1.metadata["tax_summary"]["terminal_lots_count"] > 0

    # PerformanceAttributor includes tax_drag and keeps exact identity to machine precision
    attributor = PerformanceAttributor()
    attr = attributor.attribute(bt1, data)
    wf = attr.frictional.waterfall_summary
    reconstructed = (
        float(wf["theoretical_paper_return"])
        + float(wf["alpha_decay_and_drift_drag"])
        + float(wf["spread_and_commission_drag"])
        + float(wf["market_impact_drag"])
        + float(wf["short_borrow_drag"])
        + float(wf["tax_drag"])
    )
    assert reconstructed == pytest.approx(float(wf["net_realized_return"]), abs=1e-10)

    # Non-credit carryforward mode never charges negative tax drag (< 0 cost)
    eng_carry = WalkForwardEngine(
        pipeline=pipe,
        splitter=splitter,
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        tax_ledger=base_ledger,
        initial_nav=100_000.0,
        allow_tax_loss_credit=False,
        track_trial=False,
    )
    bt_carry = eng_carry.run(data)
    assert bt_carry.cost_breakdown is not None
    assert bool((bt_carry.cost_breakdown["tax_cost"] >= -1e-12).all())
