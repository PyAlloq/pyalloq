"""Unit tests for Phase 0 core contracts: PortfolioState, TaxLotLedger, and BaseFinancingModel."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pyalloq_core import (
    BaseAllocator,
    FinancingBreakdown,
    FlatBorrowFinancingModel,
    MarketData,
    OptimizationResult,
    PortfolioState,
    StrategyPipeline,
    TaxLot,
    TaxLotLedger,
    USTaxRules,
)


def _sample_market_data() -> MarketData:
    dates = pd.bdate_range("2024-01-01", periods=10)
    prices = pd.DataFrame(
        {
            "AAA": np.linspace(100.0, 109.0, len(dates)),
            "BBB": np.linspace(50.0, 54.5, len(dates)),
        },
        index=dates,
    )
    return MarketData(prices=prices)


class TestPortfolioState:
    def test_properties_and_defensive_copy(self) -> None:
        weights = pd.Series({"AAA": 1.2, "BBB": -0.4})
        shares = pd.Series({"AAA": 120.0, "BBB": -80.0})
        lot = TaxLot(
            lot_id="lot-1",
            ticker="AAA",
            shares=120.0,
            cost_basis=95.0,
            acquired_at=pd.Timestamp("2023-01-01"),
        )
        state = PortfolioState(
            as_of=pd.Timestamp("2024-06-01"),
            nav=100_000.0,
            cash=20_000.0,
            weights=weights,
            shares=shares,
            lots=(lot,),
        )

        # Mutating original series must not mutate state
        weights.iloc[0] = 0.0
        shares.iloc[0] = 0.0
        assert state.weights["AAA"] == pytest.approx(1.2)
        assert state.shares is not None
        assert state.shares["AAA"] == pytest.approx(120.0)

        assert state.gross_exposure == pytest.approx(1.6)
        assert state.net_exposure == pytest.approx(0.8)
        assert state.short_exposure == pytest.approx(0.4)
        assert state.cash_weight == pytest.approx(0.2)
        assert state.lots == (lot,)

        with pytest.raises(FrozenInstanceError):
            state.nav = 50_000.0  # type: ignore[misc]

    @pytest.mark.parametrize("bad_nav", [0.0, -10.0, float("nan"), float("inf")])
    def test_invalid_nav_raises(self, bad_nav: float) -> None:
        with pytest.raises(ValueError, match="nav"):
            PortfolioState(
                as_of=pd.Timestamp("2024-01-01"),
                nav=bad_nav,
                cash=0.0,
                weights=pd.Series({"AAA": 1.0}),
            )


class TestTaxRulesAndLedger:
    def test_us_tax_rules_holding_period_and_accounts(self) -> None:
        rules = USTaxRules(
            short_term_rate=0.37,
            long_term_rate=0.20,
            long_term_holding_days=365,
            wash_sale_window_days=30,
            substantially_identical_groups={"SPY": ("IVV", "VOO")},
        )
        acq = pd.Timestamp("2023-01-01")
        assert not rules.is_long_term(acq, acq + pd.Timedelta(days=365))
        assert rules.is_long_term(acq, acq + pd.Timedelta(days=366))

        taxable_lot = TaxLot("L1", "SPY", 10.0, 400.0, acq, account_type="taxable")
        ira_lot = TaxLot("L2", "SPY", 10.0, 400.0, acq, account_type="tax_deferred")
        roth_lot = TaxLot("L3", "SPY", 10.0, 400.0, acq, account_type="tax_exempt")

        assert rules.tax_rate_for_lot(taxable_lot, acq + pd.Timedelta(days=100)) == 0.37
        assert rules.tax_rate_for_lot(taxable_lot, acq + pd.Timedelta(days=400)) == 0.20
        assert rules.tax_rate_for_lot(ira_lot, acq + pd.Timedelta(days=10)) == 0.0
        assert rules.tax_rate_for_lot(roth_lot, acq + pd.Timedelta(days=10)) == 0.0
        assert rules.related_tickers("SPY") == ("SPY", "IVV", "VOO")
        assert rules.related_tickers("AAPL") == ("AAPL",)

    def test_ledger_pnl_wash_sale_and_clone(self) -> None:
        rules = USTaxRules(substantially_identical_groups={"SPY": ("IVV",)})
        ledger = TaxLotLedger(rules=rules, lot_relief="hifo")
        ledger.add_lot(TaxLot("L1", "SPY", 10.0, 400.0, pd.Timestamp("2024-01-01")))
        ledger.add_lot(TaxLot("L2", "SPY", 5.0, 420.0, pd.Timestamp("2024-02-01")))
        ledger.add_lot(TaxLot("L3", "QQQ", 4.0, 350.0, pd.Timestamp("2024-02-01")))

        assert ledger.total_shares("SPY") == pytest.approx(15.0)
        assert len(ledger.lots_for_ticker("SPY")) == 2
        pnl = ledger.unrealized_pnl(pd.Series({"SPY": 410.0, "QQQ": 340.0}))
        # 10*(410-400) + 5*(410-420) = 100 - 50 = 50
        assert pnl["SPY"] == pytest.approx(50.0)
        assert pnl["QQQ"] == pytest.approx(-40.0)

        sale_dt = pd.Timestamp("2024-03-01")
        ledger.record_loss_sale("SPY", sale_dt)
        assert ledger.is_wash_sale_locked("SPY", sale_dt + pd.Timedelta(days=15))
        assert ledger.is_wash_sale_locked("IVV", sale_dt + pd.Timedelta(days=30))
        assert not ledger.is_wash_sale_locked("SPY", sale_dt + pd.Timedelta(days=31))
        assert not ledger.is_wash_sale_locked("QQQ", sale_dt + pd.Timedelta(days=5))

        cloned = ledger.clone()
        cloned.add_lot(TaxLot("L4", "MSFT", 2.0, 400.0, pd.Timestamp("2024-03-05")))
        assert len(ledger.snapshot()) == 3
        assert len(cloned.snapshot()) == 4


class TestFinancingContracts:
    def test_financing_breakdown_net_drag(self) -> None:
        bd = FinancingBreakdown(
            borrow_cost=0.0004,
            short_rebate=0.0001,
            margin_interest=0.0002,
        )
        assert bd.net_drag == pytest.approx(0.0005)

        with pytest.raises(ValueError):
            FinancingBreakdown(borrow_cost=-0.01)

    def test_flat_borrow_financing_model(self) -> None:
        model = FlatBorrowFinancingModel(
            short_borrow_bps=252.0, annualization_days=252.0
        )
        weights = pd.Series({"AAA": 1.3, "BBB": -0.3})
        bd = model.calculate_daily_financing(weights)
        # 0.3 short exposure * (252 / 10000) / 252 = 0.3 * 0.0001 = 0.00003
        assert bd.borrow_cost == pytest.approx(0.00003)
        assert bd.short_rebate == 0.0
        assert bd.margin_interest == 0.0
        assert bd.net_drag == pytest.approx(0.00003)


class TestStrategyPipelinePortfolioStatePassThrough:
    def test_passes_state_when_accepted_and_skips_when_rigid(self) -> None:
        data = _sample_market_data()
        state = PortfolioState(
            as_of=data.prices.index[-1],
            nav=125_000.0,
            cash=25_000.0,
            weights=pd.Series({"AAA": 0.5, "BBB": 0.3}),
        )

        seen_states: list[PortfolioState | None] = []

        class ExplicitStateAllocator(BaseAllocator):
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
                seen_states.append(portfolio_state)
                return OptimizationResult(
                    weights=pd.Series(0.5, index=data.assets),
                    status="OPTIMAL",
                    name="Explicit",
                )

        class RigidMockAllocator(BaseAllocator):
            requires_cov = False
            requires_returns = False

            def allocate(
                self,
                data: MarketData,
                cov_matrix: pd.DataFrame | None = None,
                expected_returns: pd.Series | None = None,
            ) -> OptimizationResult:
                return OptimizationResult(
                    weights=pd.Series(0.5, index=data.assets),
                    status="OPTIMAL",
                    name="Rigid",
                )

        p1 = StrategyPipeline(allocator=ExplicitStateAllocator(tickers=data.assets))
        w1 = p1.generate_weights(data, portfolio_state=state)
        assert w1.sum() == pytest.approx(1.0)
        assert seen_states == [state]

        p2 = StrategyPipeline(allocator=RigidMockAllocator(tickers=data.assets))
        w2 = p2.generate_weights(data, portfolio_state=state)
        assert w2.sum() == pytest.approx(1.0)
