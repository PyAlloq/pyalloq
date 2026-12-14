"""Financing, short-borrow, rebate, and margin-interest contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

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


__all__ = [
    "BaseFinancingModel",
    "FinancingBreakdown",
    "FlatBorrowFinancingModel",
]
