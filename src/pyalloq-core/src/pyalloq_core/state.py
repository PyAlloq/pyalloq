"""Immutable observable portfolio state and tax-lot accounting contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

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


@dataclass(frozen=True, slots=True)
class RealizedTaxEvent:
    """Single lot relief / tax realization event produced by `TaxLotLedger`."""

    sold_at: pd.Timestamp
    lot_id: str
    ticker: str
    shares_sold: float
    cost_basis: float
    sale_price: float
    realized_gain: float
    is_long_term: bool
    tax_rate: float
    tax_liability: float
    wash_sale_disallowed: bool = False
    account_type: AccountType = "taxable"


@dataclass(frozen=True)
class TaxExecutionSummary:
    """Aggregated tax execution summary across a portfolio rebalance."""

    as_of: pd.Timestamp
    events: tuple[RealizedTaxEvent, ...]
    realized_short_term_gain: float
    realized_long_term_gain: float
    total_realized_gain: float
    wash_sale_disallowed_loss: float
    net_tax_impact: float


class TaxLotLedger:
    """Accounting ledger tracking tax lots, lot-level execution, unrealized PnL, and wash-sale lockouts."""

    def __init__(
        self,
        lots: list[TaxLot] | tuple[TaxLot, ...] | None = None,
        *,
        rules: BaseTaxRules | None = None,
        lot_relief: LotReliefMethod = "hifo",
        loss_sale_history: list[tuple[pd.Timestamp, str]] | None = None,
        realized_events: list[RealizedTaxEvent]
        | tuple[RealizedTaxEvent, ...]
        | None = None,
        recent_loss_sales: list[dict[str, Any]] | None = None,
        lot_seq: int = 0,
    ) -> None:
        self.lots: list[TaxLot] = list(lots) if lots is not None else []
        self.rules: BaseTaxRules = rules if rules is not None else USTaxRules()
        self.lot_relief: LotReliefMethod = lot_relief
        self.loss_sale_history: list[tuple[pd.Timestamp, str]] = [
            (_normalize_timestamp(ts), str(tkr))
            for ts, tkr in (loss_sale_history or [])
        ]
        self.realized_events: list[RealizedTaxEvent] = (
            list(realized_events) if realized_events is not None else []
        )
        self._recent_loss_sales: list[dict[str, Any]] = [
            dict(rec) for rec in (recent_loss_sales or [])
        ]
        self._lot_seq = int(lot_seq)

    def _next_lot_id(self, ticker: str, ts: pd.Timestamp) -> str:
        self._lot_seq += 1
        return f"{ticker}-{ts.strftime('%Y%m%d')}-{self._lot_seq}"

    def add_lot(self, lot: TaxLot) -> None:
        """Append a new tax lot to the ledger."""
        self.lots.append(lot)

    def record_loss_sale(self, ticker: str, sold_at: pd.Timestamp | str) -> None:
        """Record a loss-realizing sale for wash-sale window enforcement."""
        self.loss_sale_history.append((_normalize_timestamp(sold_at), str(ticker)))

    def snapshot(self) -> tuple[TaxLot, ...]:
        """Return an immutable tuple snapshot of current lots for ``PortfolioState``."""
        return tuple(self.lots)

    def lots_for_ticker(
        self,
        ticker: str,
        *,
        account_type: AccountType | None = None,
    ) -> tuple[TaxLot, ...]:
        """Return all open lots matching ``ticker`` (optionally filtered by ``account_type``)."""
        return tuple(
            lot
            for lot in self.lots
            if lot.ticker == ticker
            and (account_type is None or lot.account_type == account_type)
        )

    def total_shares(
        self,
        ticker: str,
        *,
        account_type: AccountType | None = None,
    ) -> float:
        """Return net open share count for ``ticker`` (optionally filtered by ``account_type``)."""
        return float(
            sum(
                lot.shares
                for lot in self.lots
                if lot.ticker == ticker
                and (account_type is None or lot.account_type == account_type)
            )
        )

    def _order_lot_indices(
        self,
        ticker: str,
        price: float,
        sold_at: pd.Timestamp,
        *,
        account_type: AccountType,
        method: LotReliefMethod,
    ) -> list[int]:
        candidates = [
            (idx, lot)
            for idx, lot in enumerate(self.lots)
            if lot.ticker == ticker
            and lot.account_type == account_type
            and lot.shares > 1e-12
        ]

        def _sort_key(item: tuple[int, TaxLot]) -> tuple[Any, ...]:
            idx, lot = item
            if method == "fifo":
                return (lot.acquired_at, idx)
            if method == "lifo":
                return (-lot.acquired_at.value, idx)
            if method == "hifo":
                return (-lot.cost_basis, lot.acquired_at, idx)
            # "min_tax": lowest tax impact per share sold first
            rate = self.rules.tax_rate_for_lot(lot, sold_at)
            tax_per_share = (price - lot.cost_basis) * rate
            return (tax_per_share, lot.acquired_at, idx)

        candidates.sort(key=_sort_key)
        return [idx for idx, _ in candidates]

    def _execute_buy_internal(
        self,
        ticker: str,
        shares: float,
        price: float,
        bought_at: pd.Timestamp | str,
        *,
        account_type: AccountType = "taxable",
        lot_id: str | None = None,
    ) -> tuple[TaxLot, float, float]:
        qty = float(shares)
        px = float(price)
        if not np.isfinite(qty) or qty <= 0.0:
            raise ValueError("execute_buy `shares` must be finite and > 0.")
        if not np.isfinite(px) or px < 0.0:
            raise ValueError("execute_buy `price` must be finite and >= 0.")

        buy_ts = _normalize_timestamp(bought_at)
        adjusted_basis = px
        disallowed_loss = 0.0
        tax_reversal = 0.0

        if account_type == "taxable":
            related = set(self.rules.related_tickers(ticker))
            window = int(self.rules.wash_sale_window_days)
            shares_needed = qty
            for rec in self._recent_loss_sales:
                if shares_needed <= 1e-12:
                    break
                if rec["remaining_shares"] <= 1e-12:
                    continue
                if rec["ticker"] not in related:
                    continue
                days = _days_between(rec["sold_at"], buy_ts)
                if 0 <= days <= window:
                    matched = min(shares_needed, float(rec["remaining_shares"]))
                    rec["remaining_shares"] = float(rec["remaining_shares"]) - matched
                    loss_dollars = matched * float(rec["loss_per_share"])
                    disallowed_loss += loss_dollars
                    tax_reversal += loss_dollars * float(rec["tax_rate"])
                    shares_needed -= matched
            if disallowed_loss > 0.0:
                adjusted_basis = px + (disallowed_loss / qty)

        new_lot = TaxLot(
            lot_id=lot_id or self._next_lot_id(ticker, buy_ts),
            ticker=ticker,
            shares=qty,
            cost_basis=adjusted_basis,
            acquired_at=buy_ts,
            account_type=account_type,
        )
        self.lots.append(new_lot)
        return new_lot, disallowed_loss, tax_reversal

    def execute_buy(
        self,
        ticker: str,
        shares: float,
        price: float,
        bought_at: pd.Timestamp | str,
        *,
        account_type: AccountType = "taxable",
        lot_id: str | None = None,
    ) -> tuple[TaxLot, float]:
        """Acquire a new lot and defer any lookforward wash-sale loss into its cost basis."""
        lot, disallowed_loss, _ = self._execute_buy_internal(
            ticker=ticker,
            shares=shares,
            price=price,
            bought_at=bought_at,
            account_type=account_type,
            lot_id=lot_id,
        )
        return lot, disallowed_loss

    def execute_sell(
        self,
        ticker: str,
        shares: float,
        price: float,
        sold_at: pd.Timestamp | str,
        *,
        account_type: AccountType = "taxable",
        lot_relief: LotReliefMethod | None = None,
    ) -> list[RealizedTaxEvent]:
        """Relieve open lots in ``lot_relief`` order and record ``RealizedTaxEvent`` objects."""
        qty = float(shares)
        px = float(price)
        if not np.isfinite(qty) or qty <= 0.0:
            raise ValueError("execute_sell `shares` must be finite and > 0.")
        if not np.isfinite(px) or px < 0.0:
            raise ValueError("execute_sell `price` must be finite and >= 0.")

        sold_ts = _normalize_timestamp(sold_at)
        method: LotReliefMethod = (
            lot_relief if lot_relief is not None else self.lot_relief
        )
        ordered_indices = self._order_lot_indices(
            ticker, px, sold_ts, account_type=account_type, method=method
        )

        # Relieve selected lot slices first so remaining open lots reflect post-sale holdings
        relieved_slices: list[tuple[TaxLot, float]] = []
        remaining_to_sell = qty
        to_delete: set[int] = set()

        for idx in ordered_indices:
            if remaining_to_sell <= 1e-12:
                break
            lot = self.lots[idx]
            sell_qty = min(lot.shares, remaining_to_sell)
            if sell_qty <= 1e-12:
                continue
            relieved_slices.append((lot, sell_qty))
            rem_shares = lot.shares - sell_qty
            if rem_shares <= 1e-12:
                to_delete.add(idx)
            else:
                self.lots[idx] = TaxLot(
                    lot_id=lot.lot_id,
                    ticker=lot.ticker,
                    shares=rem_shares,
                    cost_basis=lot.cost_basis,
                    acquired_at=lot.acquired_at,
                    account_type=lot.account_type,
                )
            remaining_to_sell -= sell_qty

        if to_delete:
            self.lots = [lot for i, lot in enumerate(self.lots) if i not in to_delete]

        events: list[RealizedTaxEvent] = []
        related = set(self.rules.related_tickers(ticker))
        window = int(self.rules.wash_sale_window_days)

        for lot, sell_qty in relieved_slices:
            gain = sell_qty * (px - lot.cost_basis)
            is_lt = self.rules.is_long_term(lot.acquired_at, sold_ts)
            rate = self.rules.tax_rate_for_lot(lot, sold_ts)

            wash_disallowed = False
            tax_liab = gain * rate

            if gain < 0.0 and account_type == "taxable":
                # 30-day lookback wash-sale check against remaining open taxable lots
                rep_idx: int | None = None
                for cand_idx, cand_lot in enumerate(self.lots):
                    if cand_lot.account_type != "taxable" or cand_lot.shares <= 1e-12:
                        continue
                    if cand_lot.ticker not in related:
                        continue
                    days_back = _days_between(cand_lot.acquired_at, sold_ts)
                    if 0 <= days_back <= window:
                        rep_idx = cand_idx
                        break

                if rep_idx is not None:
                    rep_lot = self.lots[rep_idx]
                    loss_dollars = -gain
                    self.lots[rep_idx] = TaxLot(
                        lot_id=rep_lot.lot_id,
                        ticker=rep_lot.ticker,
                        shares=rep_lot.shares,
                        cost_basis=rep_lot.cost_basis + (loss_dollars / rep_lot.shares),
                        acquired_at=rep_lot.acquired_at,
                        account_type=rep_lot.account_type,
                    )
                    wash_disallowed = True
                    tax_liab = 0.0
                else:
                    self.record_loss_sale(ticker, sold_ts)
                    self._recent_loss_sales.append(
                        {
                            "sold_at": sold_ts,
                            "ticker": ticker,
                            "remaining_shares": sell_qty,
                            "loss_per_share": (-gain) / sell_qty,
                            "tax_rate": rate,
                        }
                    )

            ev = RealizedTaxEvent(
                sold_at=sold_ts,
                lot_id=lot.lot_id,
                ticker=lot.ticker,
                shares_sold=sell_qty,
                cost_basis=lot.cost_basis,
                sale_price=px,
                realized_gain=gain,
                is_long_term=is_lt,
                tax_rate=rate,
                tax_liability=tax_liab,
                wash_sale_disallowed=wash_disallowed,
                account_type=account_type,
            )
            self.realized_events.append(ev)
            events.append(ev)

        return events

    def execute_rebalance(
        self,
        target_shares: Mapping[str, float] | pd.Series,
        prices: Mapping[str, float] | pd.Series,
        as_of: pd.Timestamp | str,
        *,
        account_type: AccountType = "taxable",
        enforce_wash_sale_lock: bool = False,
    ) -> TaxExecutionSummary:
        """Execute sells then buys to transition open lots toward ``target_shares``."""
        ts = _normalize_timestamp(as_of)
        all_tickers = sorted(
            {str(t) for t in target_shares}
            | {lot.ticker for lot in self.lots if lot.account_type == account_type}
        )

        # Collect trades: sells before buys so cash/loss tracking matches settlement order
        sells: list[tuple[str, float, float]] = []
        buys: list[tuple[str, float, float]] = []
        for ticker in all_tickers:
            if ticker not in prices:
                continue
            px = float(prices[ticker])
            if not np.isfinite(px) or px <= 0.0:
                continue
            cur_sh = self.total_shares(ticker, account_type=account_type)
            tgt_sh = max(0.0, float(target_shares.get(ticker, 0.0)))
            delta = tgt_sh - cur_sh
            if delta < -1e-9:
                sells.append((ticker, -delta, px))
            elif delta > 1e-9:
                buys.append((ticker, delta, px))

        step_events: list[RealizedTaxEvent] = []
        for ticker, sell_qty, px in sells:
            step_events.extend(
                self.execute_sell(ticker, sell_qty, px, ts, account_type=account_type)
            )

        lookforward_disallowed = 0.0
        lookforward_tax_reversal = 0.0
        for ticker, buy_qty, px in buys:
            if enforce_wash_sale_lock and self.is_wash_sale_locked(ticker, ts):
                continue
            _, dis_loss, tax_rev = self._execute_buy_internal(
                ticker, buy_qty, px, ts, account_type=account_type
            )
            lookforward_disallowed += dis_loss
            lookforward_tax_reversal += tax_rev

        st_gain = sum(
            ev.realized_gain
            for ev in step_events
            if not ev.is_long_term and not ev.wash_sale_disallowed
        )
        lt_gain = sum(
            ev.realized_gain
            for ev in step_events
            if ev.is_long_term and not ev.wash_sale_disallowed
        )
        total_gain = st_gain + lt_gain
        lookback_disallowed = sum(
            max(0.0, -ev.realized_gain) for ev in step_events if ev.wash_sale_disallowed
        )
        net_tax = sum(ev.tax_liability for ev in step_events) + lookforward_tax_reversal

        return TaxExecutionSummary(
            as_of=ts,
            events=tuple(step_events),
            realized_short_term_gain=float(st_gain),
            realized_long_term_gain=float(lt_gain),
            total_realized_gain=float(total_gain),
            wash_sale_disallowed_loss=float(
                lookback_disallowed + lookforward_disallowed
            ),
            net_tax_impact=float(net_tax),
        )

    def estimate_sale_tax_rate(
        self,
        ticker: str,
        price: float,
        as_of: pd.Timestamp | str,
        *,
        account_type: AccountType = "taxable",
    ) -> tuple[float, float]:
        """Return read-only ``(marginal_tax_per_dollar_sold, total_harvestable_loss_dollars)``."""
        px = float(price)
        if not np.isfinite(px) or px <= 0.0:
            return 0.0, 0.0
        ts = _normalize_timestamp(as_of)
        ordered = self._order_lot_indices(
            ticker, px, ts, account_type=account_type, method=self.lot_relief
        )
        if not ordered:
            return 0.0, 0.0

        first_lot = self.lots[ordered[0]]
        first_rate = self.rules.tax_rate_for_lot(first_lot, ts)
        marginal_tax_per_dollar = ((px - first_lot.cost_basis) / px) * first_rate

        harvestable = 0.0
        for idx in ordered:
            lot = self.lots[idx]
            rate = self.rules.tax_rate_for_lot(lot, ts)
            if rate > 0.0 and px < lot.cost_basis:
                harvestable += (lot.cost_basis - px) * lot.shares
        return float(marginal_tax_per_dollar), float(harvestable)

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
            realized_events=list(self.realized_events),
            recent_loss_sales=self._recent_loss_sales,
            lot_seq=self._lot_seq,
        )


@dataclass(frozen=True)
class PortfolioState:
    """Immutable observable accounting snapshot passed to allocators at decision time.

    Strictly contains observable portfolio state (timestamp, NAV, cash, weights,
    optional share counts, immutable tax-lot snapshot, and wash-sale lockouts) and
    never stores mutable per-allocator state, preserving fold independence under CPCV.
    """

    as_of: pd.Timestamp
    nav: float
    cash: float
    weights: pd.Series
    shares: pd.Series | None = None
    lots: tuple[TaxLot, ...] = ()
    wash_sale_locked: frozenset[str] = frozenset()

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
        object.__setattr__(
            self, "wash_sale_locked", frozenset(str(t) for t in self.wash_sale_locked)
        )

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
    "RealizedTaxEvent",
    "TaxExecutionSummary",
    "TaxLot",
    "TaxLotLedger",
    "USTaxRules",
]
