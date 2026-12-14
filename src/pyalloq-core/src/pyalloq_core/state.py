"""Immutable observable portfolio state and tax-lot accounting contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

AccountType = Literal["taxable", "tax_deferred", "tax_exempt"]
LotReliefMethod = Literal["fifo", "lifo", "hifo", "min_tax"]


def _normalize_timestamp(ts: pd.Timestamp | str) -> pd.Timestamp:
    """Normalize a date/timestamp input into a timezone-naive or UTC-comparable Timestamp."""
    parsed = pd.Timestamp(ts)
    if pd.isna(parsed):
        raise ValueError(f"Invalid timestamp: {ts!r}")
    return parsed


def _days_between(start: pd.Timestamp, end: pd.Timestamp) -> int:
    """Compute whole calendar days between two timestamps safely across tz-aware/naive mixes."""
    s_norm = start.tz_convert("UTC") if start.tzinfo is not None else start
    e_norm = end.tz_convert("UTC") if end.tzinfo is not None else end
    if (s_norm.tzinfo is None) != (e_norm.tzinfo is None):
        s_norm = s_norm.tz_localize(None) if s_norm.tzinfo is not None else s_norm
        e_norm = e_norm.tz_localize(None) if e_norm.tzinfo is not None else e_norm
    return int((e_norm.normalize() - s_norm.normalize()).days)


@dataclass(frozen=True, slots=True)
class TaxLot:
    """Immutable single tax-lot record for cost-basis and holding-period accounting."""

    lot_id: str
    ticker: str
    shares: float
    cost_basis: float
    acquired_at: pd.Timestamp
    account_type: AccountType = "taxable"

    def __post_init__(self) -> None:
        if not self.lot_id:
            raise ValueError("TaxLot.lot_id must be non-empty.")
        if not self.ticker:
            raise ValueError("TaxLot.ticker must be non-empty.")
        if float(self.shares) == 0.0:
            raise ValueError("TaxLot.shares must be non-zero.")
        if float(self.cost_basis) < 0.0:
            raise ValueError("TaxLot.cost_basis must be non-negative.")
        object.__setattr__(self, "shares", float(self.shares))
        object.__setattr__(self, "cost_basis", float(self.cost_basis))
        object.__setattr__(self, "acquired_at", _normalize_timestamp(self.acquired_at))


class BaseTaxRules(ABC):
    """Jurisdiction-pluggable tax rate, holding-period, and wash-sale rules."""

    wash_sale_window_days: int

    @abstractmethod
    def is_long_term(self, acquired_at: pd.Timestamp, sold_at: pd.Timestamp) -> bool:
        """Return True if a lot qualifies for long-term capital gains treatment."""
        ...

    @abstractmethod
    def tax_rate_for_lot(self, lot: TaxLot, sold_at: pd.Timestamp) -> float:
        """Return marginal capital gains tax rate in [0, 1] for selling ``lot`` on ``sold_at``."""
        ...

    @abstractmethod
    def related_tickers(self, ticker: str) -> tuple[str, ...]:
        """Return ``ticker`` plus any substantially identical securities for wash-sale checks."""
        ...


@dataclass(frozen=True)
class USTaxRules(BaseTaxRules):
    """Default US federal capital-gains and 30-day IRS wash-sale rules."""

    short_term_rate: float = 0.37
    long_term_rate: float = 0.20
    long_term_holding_days: int = 365
    wash_sale_window_days: int = 30
    substantially_identical_groups: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not (0.0 <= self.short_term_rate <= 1.0):
            raise ValueError("short_term_rate must lie in [0, 1].")
        if not (0.0 <= self.long_term_rate <= 1.0):
            raise ValueError("long_term_rate must lie in [0, 1].")
        if self.long_term_holding_days < 1:
            raise ValueError("long_term_holding_days must be >= 1.")
        if self.wash_sale_window_days < 0:
            raise ValueError("wash_sale_window_days must be >= 0.")

    def is_long_term(self, acquired_at: pd.Timestamp, sold_at: pd.Timestamp) -> bool:
        """US rule: strictly greater than 365 days (> 1 year) qualifies as long-term."""
        return (
            _days_between(
                _normalize_timestamp(acquired_at), _normalize_timestamp(sold_at)
            )
            > self.long_term_holding_days
        )

    def tax_rate_for_lot(self, lot: TaxLot, sold_at: pd.Timestamp) -> float:
        """Tax-deferred and tax-exempt accounts face zero immediate capital gains tax."""
        if lot.account_type in ("tax_deferred", "tax_exempt"):
            return 0.0
        if self.is_long_term(lot.acquired_at, sold_at):
            return float(self.long_term_rate)
        return float(self.short_term_rate)

    def related_tickers(self, ticker: str) -> tuple[str, ...]:
        """Return ``ticker`` plus any substantially identical group tickers symmetrically."""
        ordered: list[str] = [ticker]
        for peer in self.substantially_identical_groups.get(ticker, ()):
            if peer not in ordered:
                ordered.append(peer)
        for lead, peers in self.substantially_identical_groups.items():
            if ticker == lead or ticker in peers:
                for member in (lead, *peers):
                    if member not in ordered:
                        ordered.append(member)
        return tuple(ordered)


class TaxLotLedger:
    """Accounting ledger tracking tax lots, unrealized PnL, and wash-sale lockouts."""

    def __init__(
        self,
        lots: list[TaxLot] | tuple[TaxLot, ...] | None = None,
        *,
        rules: BaseTaxRules | None = None,
        lot_relief: LotReliefMethod = "hifo",
        loss_sale_history: list[tuple[pd.Timestamp, str]] | None = None,
    ) -> None:
        self.lots: list[TaxLot] = list(lots) if lots is not None else []
        self.rules: BaseTaxRules = rules if rules is not None else USTaxRules()
        self.lot_relief: LotReliefMethod = lot_relief
        self.loss_sale_history: list[tuple[pd.Timestamp, str]] = [
            (_normalize_timestamp(ts), str(tkr))
            for ts, tkr in (loss_sale_history or [])
        ]

    def add_lot(self, lot: TaxLot) -> None:
        """Append a new tax lot to the ledger."""
        self.lots.append(lot)

    def record_loss_sale(self, ticker: str, sold_at: pd.Timestamp | str) -> None:
        """Record a loss-realizing sale for wash-sale window enforcement."""
        self.loss_sale_history.append((_normalize_timestamp(sold_at), str(ticker)))

    def snapshot(self) -> tuple[TaxLot, ...]:
        """Return an immutable tuple snapshot of current lots for ``PortfolioState``."""
        return tuple(self.lots)

    def lots_for_ticker(self, ticker: str) -> tuple[TaxLot, ...]:
        """Return all open lots matching ``ticker``."""
        return tuple(lot for lot in self.lots if lot.ticker == ticker)

    def total_shares(self, ticker: str) -> float:
        """Return net open share count for ``ticker``."""
        return float(sum(lot.shares for lot in self.lots if lot.ticker == ticker))

    def unrealized_pnl(self, prices: Mapping[str, float] | pd.Series) -> pd.Series:
        """Compute unrealized gain/loss per ticker given current market prices."""
        pnl_by_ticker: dict[str, float] = {}
        for lot in self.lots:
            if lot.ticker not in prices:
                continue
            px = float(prices[lot.ticker])
            lot_pnl = lot.shares * (px - lot.cost_basis)
            pnl_by_ticker[lot.ticker] = pnl_by_ticker.get(lot.ticker, 0.0) + lot_pnl
        return pd.Series(pnl_by_ticker, dtype=np.float64)

    def is_wash_sale_locked(self, ticker: str, as_of: pd.Timestamp | str) -> bool:
        """Return True if ``ticker`` (or a substantially identical peer) had a loss sale within the wash-sale window."""
        as_of_ts = _normalize_timestamp(as_of)
        related = set(self.rules.related_tickers(ticker))
        window = int(self.rules.wash_sale_window_days)
        for sale_ts, sale_ticker in self.loss_sale_history:
            if sale_ticker not in related:
                continue
            delta_days = abs(_days_between(sale_ts, as_of_ts))
            if delta_days <= window:
                return True
        return False

    def clone(self) -> TaxLotLedger:
        """Return an isolated copy of the ledger for independent backtest runs."""
        return TaxLotLedger(
            lots=list(self.lots),
            rules=self.rules,
            lot_relief=self.lot_relief,
            loss_sale_history=list(self.loss_sale_history),
        )


@dataclass(frozen=True)
class PortfolioState:
    """Immutable observable accounting snapshot passed to allocators at decision time.

    Strictly contains observable portfolio state (timestamp, NAV, cash, weights,
    optional share counts, and immutable tax-lot snapshot) and never stores
    mutable per-allocator state, preserving fold independence under CPCV.
    """

    as_of: pd.Timestamp
    nav: float
    cash: float
    weights: pd.Series
    shares: pd.Series | None = None
    lots: tuple[TaxLot, ...] = ()

    def __post_init__(self) -> None:
        nav_val = float(self.nav)
        if not np.isfinite(nav_val) or nav_val <= 0.0:
            raise ValueError("PortfolioState.nav must be finite and strictly positive.")
        cash_val = float(self.cash)
        if not np.isfinite(cash_val):
            raise ValueError("PortfolioState.cash must be finite.")
        object.__setattr__(self, "as_of", _normalize_timestamp(self.as_of))
        object.__setattr__(self, "nav", nav_val)
        object.__setattr__(self, "cash", cash_val)
        object.__setattr__(self, "weights", self.weights.copy())
        if self.shares is not None:
            object.__setattr__(self, "shares", self.shares.copy())
        object.__setattr__(self, "lots", tuple(self.lots))

    @property
    def gross_exposure(self) -> float:
        """Sum of absolute portfolio weights."""
        return float(self.weights.abs().sum())

    @property
    def net_exposure(self) -> float:
        """Signed sum of portfolio weights."""
        return float(self.weights.sum())

    @property
    def short_exposure(self) -> float:
        """Aggregate absolute weight in short positions."""
        vals = self.weights.to_numpy(dtype=np.float64)
        return float(np.sum(np.maximum(0.0, -vals)))

    @property
    def cash_weight(self) -> float:
        """Cash balance expressed as a fraction of NAV."""
        return float(self.cash / self.nav)


__all__ = [
    "AccountType",
    "BaseTaxRules",
    "LotReliefMethod",
    "PortfolioState",
    "TaxLot",
    "TaxLotLedger",
    "USTaxRules",
]
