"""Financing, short-borrow, rebate, and margin-interest contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

MarginMode = Literal["gross_long", "net_debit", "excess_gross"]

if TYPE_CHECKING:
    from .state import PortfolioState


@dataclass(frozen=True, slots=True)
class FinancingBreakdown:
    """Daily fractional financing components (positive values represent magnitudes).

    ``net_drag`` equals ``borrow_cost + margin_interest - short_rebate``, so a
    positive ``net_drag`` reduces realized portfolio return and a negative
    ``net_drag`` (when short proceeds rebate exceeds borrow/margin fees) adds to return.
    """

    borrow_cost: float = 0.0
    short_rebate: float = 0.0
    margin_interest: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("borrow_cost", "short_rebate", "margin_interest"):
            val = float(getattr(self, field_name))
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"FinancingBreakdown.{field_name} must be finite and >= 0."
                )
            object.__setattr__(self, field_name, val)

    @property
    def net_drag(self) -> float:
        """Net daily financing cost subtracted from gross portfolio return."""
        return float(self.borrow_cost + self.margin_interest - self.short_rebate)


class BaseFinancingModel(ABC):
    """Abstract base class for daily portfolio financing costs and short rebates.

    Models only daily financing/carry drag (borrow fees, short-sale proceeds
    rebate, margin debit interest). Forced deleveraging or risk overrides are
    handled separately by risk hooks rather than inside financing cost models.
    """

    @abstractmethod
    def calculate_daily_financing(
        self,
        weights: pd.Series,
        *,
        risk_free_rate: float = 0.0,
        features_slice: Mapping[str, Any] | None = None,
        portfolio_state: PortfolioState | None = None,
    ) -> FinancingBreakdown:
        """Compute daily fractional financing breakdown for ``weights``."""
        ...


class FlatBorrowFinancingModel(BaseFinancingModel):
    """Uniform annualized short-borrow fee model matching scalar ``short_borrow_bps``."""

    def __init__(
        self,
        short_borrow_bps: float = 0.0,
        *,
        annualization_days: float = 252.0,
    ) -> None:
        if short_borrow_bps < 0.0:
            raise ValueError("short_borrow_bps must be >= 0.")
        if annualization_days <= 0.0:
            raise ValueError("annualization_days must be > 0.")
        self.short_borrow_bps = float(short_borrow_bps)
        self.annualization_days = float(annualization_days)
        self._daily_borrow_rate = (
            self.short_borrow_bps / 10000.0
        ) / self.annualization_days

    def calculate_daily_financing(
        self,
        weights: pd.Series,
        *,
        risk_free_rate: float = 0.0,
        features_slice: Mapping[str, Any] | None = None,
        portfolio_state: PortfolioState | None = None,
    ) -> FinancingBreakdown:
        short_exposure = float(
            np.sum(np.maximum(0.0, -weights.to_numpy(dtype=np.float64)))
        )
        borrow_cost = short_exposure * self._daily_borrow_rate
        return FinancingBreakdown(
            borrow_cost=borrow_cost,
            short_rebate=0.0,
            margin_interest=0.0,
        )


def _extract_scalar_rate(raw_val: Any) -> float | None:
    """Extract a single finite rate from a scalar, Series, DataFrame, or array."""
    if raw_val is None:
        return None
    if isinstance(raw_val, (int, float, np.number)):
        val = float(raw_val)
        return val if np.isfinite(val) else None
    arr = np.asarray(raw_val, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return None
    return float(np.mean(finite))


class ScheduleFinancingModel(BaseFinancingModel):
    """Costs-only prime-brokerage financing schedule model.

    Models per-asset hard-to-borrow (HTB) / general-collateral (GC) borrow fees,
    short-sale proceeds rebates (with broker haircut and eligible proceeds fraction),
    and margin debit interest linked to risk-free / SOFR funding rates. Never mutates
    portfolio weights or triggers forced liquidations.
    """

    def __init__(
        self,
        borrow_rates: Mapping[str, float] | pd.Series | None = None,
        *,
        default_borrow_rate: float = 0.004,
        borrow_rate_feature_key: str | None = None,
        short_rebate_haircut: float = 0.005,
        short_rebate_rate: float | None = None,
        short_proceeds_fraction: float = 1.0,
        margin_spread: float = 0.015,
        margin_mode: MarginMode = "gross_long",
        funding_rate_feature_key: str | None = None,
        annualization_days: float = 252.0,
    ) -> None:
        self.borrow_rates: dict[str, float] = {}
        if borrow_rates is not None:
            items = (
                borrow_rates.items()
                if isinstance(borrow_rates, Mapping)
                else borrow_rates.to_dict().items()
            )
            for asset, rate in items:
                r_val = float(rate)
                if not np.isfinite(r_val) or r_val < 0.0:
                    raise ValueError(
                        f"borrow_rates[{asset!r}] must be finite and >= 0."
                    )
                self.borrow_rates[str(asset)] = r_val

        def _check_nonneg(val: float, name: str) -> float:
            fval = float(val)
            if not np.isfinite(fval) or fval < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.")
            return fval

        self.default_borrow_rate = _check_nonneg(
            default_borrow_rate, "default_borrow_rate"
        )
        self.borrow_rate_feature_key = borrow_rate_feature_key
        self.short_rebate_haircut = _check_nonneg(
            short_rebate_haircut, "short_rebate_haircut"
        )
        self.short_rebate_rate = (
            _check_nonneg(short_rebate_rate, "short_rebate_rate")
            if short_rebate_rate is not None
            else None
        )
        spf = float(short_proceeds_fraction)
        if not np.isfinite(spf) or not (0.0 <= spf <= 1.0):
            raise ValueError("short_proceeds_fraction must lie in [0, 1].")
        self.short_proceeds_fraction = spf
        self.margin_spread = _check_nonneg(margin_spread, "margin_spread")
        if margin_mode not in ("gross_long", "net_debit", "excess_gross"):
            raise ValueError(
                "margin_mode must be 'gross_long', 'net_debit', or 'excess_gross'."
            )
        self.margin_mode: MarginMode = margin_mode
        self.funding_rate_feature_key = funding_rate_feature_key
        ann = float(annualization_days)
        if not np.isfinite(ann) or ann <= 0.0:
            raise ValueError("annualization_days must be finite and > 0.")
        self.annualization_days = ann

    def _resolve_borrow_vector(
        self,
        assets: pd.Index,
        features_slice: Mapping[str, Any] | None,
    ) -> np.ndarray:
        rates = np.array(
            [self.borrow_rates.get(str(a), self.default_borrow_rate) for a in assets],
            dtype=np.float64,
        )
        if (
            self.borrow_rate_feature_key is not None
            and features_slice is not None
            and self.borrow_rate_feature_key in features_slice
        ):
            feat = features_slice[self.borrow_rate_feature_key]
            if isinstance(feat, (int, float, np.number)):
                fval = float(feat)
                if np.isfinite(fval) and fval >= 0.0:
                    rates.fill(fval)
            elif isinstance(feat, pd.Series):
                aligned = feat.reindex(assets).to_numpy(dtype=np.float64)
                valid = np.isfinite(aligned) & (aligned >= 0.0)
                rates = np.where(valid, aligned, rates)
            elif isinstance(feat, Mapping):
                for idx, asset in enumerate(assets):
                    if str(asset) in feat:
                        fval = float(feat[str(asset)])
                        if np.isfinite(fval) and fval >= 0.0:
                            rates[idx] = fval
        return rates

    def calculate_daily_financing(
        self,
        weights: pd.Series,
        *,
        risk_free_rate: float = 0.0,
        features_slice: Mapping[str, Any] | None = None,
        portfolio_state: PortfolioState | None = None,
    ) -> FinancingBreakdown:
        base_rate = float(risk_free_rate)
        if not np.isfinite(base_rate):
            base_rate = 0.0
        if (
            self.funding_rate_feature_key is not None
            and features_slice is not None
            and self.funding_rate_feature_key in features_slice
        ):
            feat_rate = _extract_scalar_rate(
                features_slice[self.funding_rate_feature_key]
            )
            if feat_rate is not None:
                base_rate = feat_rate

        w_arr = weights.to_numpy(dtype=np.float64)
        short_arr = np.maximum(0.0, -w_arr)
        long_exposure = float(np.sum(np.maximum(0.0, w_arr)))
        short_exposure = float(np.sum(short_arr))
        net_exposure = float(np.sum(w_arr))
        gross_exposure = float(np.sum(np.abs(w_arr)))

        rate_arr = self._resolve_borrow_vector(weights.index, features_slice)
        borrow_cost = float(np.dot(short_arr, rate_arr)) / self.annualization_days

        rebate_ann = (
            float(self.short_rebate_rate)
            if self.short_rebate_rate is not None
            else max(0.0, base_rate - self.short_rebate_haircut)
        )
        short_rebate = (
            short_exposure * self.short_proceeds_fraction * rebate_ann
        ) / self.annualization_days

        if self.margin_mode == "gross_long":
            debit_exposure = max(0.0, long_exposure - 1.0)
        elif self.margin_mode == "net_debit":
            debit_exposure = max(0.0, net_exposure - 1.0)
        else:
            debit_exposure = max(0.0, gross_exposure - 1.0)

        margin_ann = max(0.0, base_rate + self.margin_spread)
        margin_interest = (debit_exposure * margin_ann) / self.annualization_days
        return FinancingBreakdown(
            borrow_cost=borrow_cost,
            short_rebate=short_rebate,
            margin_interest=margin_interest,
        )


__all__ = [
    "BaseFinancingModel",
    "FinancingBreakdown",
    "FlatBorrowFinancingModel",
    "MarginMode",
    "ScheduleFinancingModel",
]
