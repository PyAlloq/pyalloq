"""Risk overlay hooks for margin deleveraging and drawdown governance."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.state import PortfolioState


@dataclass(frozen=True)
class RiskHookAction:
    """Outcome returned by evaluating a `BaseRiskHook` on a portfolio state."""

    triggered: bool
    adjusted_weights: pd.Series
    reason: str = ""
    cost_multiplier: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mult = float(self.cost_multiplier)
        if not np.isfinite(mult) or mult < 1.0:
            raise ValueError(
                "RiskHookAction.cost_multiplier must be finite and >= 1.0."
            )
        object.__setattr__(self, "cost_multiplier", mult)


class BaseRiskHook(ABC):
    """Abstract interface for pre-trade / daily portfolio risk-overlay hooks."""

    @abstractmethod
    def evaluate(
        self,
        weights: pd.Series,
        *,
        portfolio_state: PortfolioState,
        peak_nav: float,
        features_slice: Mapping[str, Any] | None = None,
    ) -> RiskHookAction:
        """Inspect ``weights`` and ``portfolio_state`` and optionally enforce deleveraging."""
        ...


class MarginDeleveragingHook(BaseRiskHook):
    """Margin-call and drawdown-triggered forced deleveraging risk overlay.

    Keeps forced liquidation mechanics cleanly decoupled from `BaseFinancingModel`.
    Triggers whenever gross leverage exceeds ``1.0 / maintenance_margin`` or when
    peak-to-trough NAV drawdown meets or exceeds ``max_drawdown_trigger``.
    """

    def __init__(
        self,
        maintenance_margin: float = 0.25,
        *,
        target_gross_leverage: float | None = None,
        liquidation_cost_multiplier: float = 1.0,
        max_drawdown_trigger: float | None = None,
        drawdown_target_leverage: float = 1.0,
    ) -> None:
        mm = float(maintenance_margin)
        if not np.isfinite(mm) or not (0.0 < mm <= 1.0):
            raise ValueError("maintenance_margin must lie in (0, 1].")
        max_allowed = 1.0 / mm

        if target_gross_leverage is None:
            target_lev = 0.90 * max_allowed
        else:
            target_lev = float(target_gross_leverage)
            if not np.isfinite(target_lev) or target_lev < 0.0:
                raise ValueError("target_gross_leverage must be finite and >= 0.")
            if target_lev > max_allowed + 1e-12:
                raise ValueError(
                    "target_gross_leverage cannot exceed 1.0 / maintenance_margin."
                )

        cost_mult = float(liquidation_cost_multiplier)
        if not np.isfinite(cost_mult) or cost_mult < 1.0:
            raise ValueError("liquidation_cost_multiplier must be finite and >= 1.0.")

        dd_trig: float | None = None
        if max_drawdown_trigger is not None:
            dd_trig = float(max_drawdown_trigger)
            if not np.isfinite(dd_trig) or not (0.0 < dd_trig < 1.0):
                raise ValueError("max_drawdown_trigger must lie strictly in (0, 1).")

        dd_target = float(drawdown_target_leverage)
        if not np.isfinite(dd_target) or dd_target < 0.0:
            raise ValueError("drawdown_target_leverage must be finite and >= 0.")

        self.maintenance_margin = mm
        self.max_allowed_leverage = max_allowed
        self.target_gross_leverage = target_lev
        self.liquidation_cost_multiplier = cost_mult
        self.max_drawdown_trigger = dd_trig
        self.drawdown_target_leverage = dd_target

    def evaluate(
        self,
        weights: pd.Series,
        *,
        portfolio_state: PortfolioState,
        peak_nav: float,
        features_slice: Mapping[str, Any] | None = None,
    ) -> RiskHookAction:
        gross_lev = float(weights.abs().sum())
        drawdown = (
            max(0.0, 1.0 - float(portfolio_state.nav) / float(peak_nav))
            if peak_nav > 1e-12
            else 0.0
        )

        margin_breach = gross_lev > self.max_allowed_leverage + 1e-12
        dd_breach = (
            self.max_drawdown_trigger is not None
            and drawdown >= self.max_drawdown_trigger
        )

        if not margin_breach and not dd_breach:
            return RiskHookAction(
                triggered=False,
                adjusted_weights=weights.copy(),
            )

        targets: list[float] = []
        reasons: list[str] = []
        if margin_breach:
            targets.append(self.target_gross_leverage)
            reasons.append(
                f"margin_breach(gross={gross_lev:.4f}>{self.max_allowed_leverage:.4f})"
            )
        if dd_breach:
            targets.append(self.drawdown_target_leverage)
            reasons.append(
                f"drawdown_breach(dd={drawdown:.4f}>={self.max_drawdown_trigger:.4f})"
            )

        desired_lev = min(targets)
        if desired_lev >= gross_lev - 1e-12:
            return RiskHookAction(
                triggered=False,
                adjusted_weights=weights.copy(),
            )

        if gross_lev <= 1e-12 or desired_lev <= 0.0:
            adjusted = weights * 0.0
        else:
            adjusted = weights * (desired_lev / gross_lev)

        return RiskHookAction(
            triggered=True,
            adjusted_weights=adjusted,
            reason="; ".join(reasons),
            cost_multiplier=self.liquidation_cost_multiplier,
            metadata={
                "pre_gross_leverage": gross_lev,
                "post_gross_leverage": float(adjusted.abs().sum()),
                "max_allowed_leverage": self.max_allowed_leverage,
                "drawdown": drawdown,
                "nav": float(portfolio_state.nav),
                "peak_nav": float(peak_nav),
            },
        )


__all__ = [
    "BaseRiskHook",
    "MarginDeleveragingHook",
    "RiskHookAction",
]
