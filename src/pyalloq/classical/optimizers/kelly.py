"""Exact empirical & drawdown-constrained Fractional Kelly log-growth optimizer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    resolve_weight_bounds,
    solve_cvxpy_problem,
)


def _compute_max_drawdown(port_rets: np.ndarray) -> float:
    if len(port_rets) == 0:
        return 0.0
    wealth = np.cumprod(1.0 + np.clip(port_rets, -0.99, None))
    peaks = np.maximum.accumulate(np.maximum(1.0, wealth))
    dd = (peaks - wealth) / np.maximum(peaks, 1e-12)
    return float(np.max(dd))


class FractionalKellyAllocator(BaseAllocator):
    """Exact empirical concave log-growth (Kelly) and drawdown-constrained optimizer.

    Solves the exact exponential-cone log-growth problem over historical returns:

        max_w  (1 / T) * sum_t log(1 + r_t^T w + (1 - 1^T w) r_f,t) - l2_gamma * ||w||_2^2

    scaled by ``kelly_fraction``, with optional Chekhlov–Uryasev drawdown
    (``max_drawdown``) or Conditional Drawdown-at-Risk (``max_cdar``) caps.
    Serves as the empirical non-robust baseline alongside
    ``WassersteinDROAllocator(objective=ObjectiveFunction.WASSERSTEIN_KELLY)``
    and ``ConformalKellyOverlay``.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        kelly_fraction: float = 0.5,
        lookback: int | None = 252,
        fully_invested: bool = False,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        max_leverage: float | None = None,
        max_turnover: float | None = None,
        l2_gamma: float = 1e-4,
        max_drawdown: float | None = None,
        max_cdar: float | None = None,
        cdar_alpha: float = 0.95,
        solvency_floor: float = 0.05,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        if not (0.0 < kelly_fraction <= 2.0):
            raise ValueError("`kelly_fraction` must lie in (0, 2].")
        if lookback is not None and int(lookback) < 5:
            raise ValueError("`lookback` must be >= 5 when specified.")
        if l2_gamma < 0.0:
            raise ValueError("`l2_gamma` must be >= 0.")
        if max_drawdown is not None and not (0.0 < max_drawdown < 1.0):
            raise ValueError("`max_drawdown` must lie in (0, 1).")
        if max_cdar is not None and not (0.0 < max_cdar < 1.0):
            raise ValueError("`max_cdar` must lie in (0, 1).")
        if not (0.0 < cdar_alpha < 1.0):
            raise ValueError("`cdar_alpha` must lie in (0, 1).")
        if not (0.0 < solvency_floor < 1.0):
            raise ValueError("`solvency_floor` must lie in (0, 1).")

        super().__init__(tickers or [])
        self.kelly_fraction = float(kelly_fraction)
        self.lookback = int(lookback) if lookback is not None else None
        self.fully_invested = bool(fully_invested)
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.l2_gamma = float(l2_gamma)
        self.max_drawdown = float(max_drawdown) if max_drawdown is not None else None
        self.max_cdar = float(max_cdar) if max_cdar is not None else None
        self.cdar_alpha = float(cdar_alpha)
        self.solvency_floor = float(solvency_floor)
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        assets = list(data.prices.columns)
        n = len(assets)
        current_weights: pd.Series | None = kwargs.get("current_weights")

        prices_df = data.prices.iloc[-self.lookback :] if self.lookback else data.prices
        rets_df = prices_df.pct_change().dropna()
        if rets_df.empty:
            w_eq = np.full(n, 1.0 / max(1, n), dtype=np.float64)
            return OptimizationResult(
                name="FractionalKelly",
                weights=pd.Series(w_eq, index=assets),
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={"kelly_fraction": self.kelly_fraction},
            )

        R = rets_df.to_numpy(dtype=np.float64)
        t_len = R.shape[0]
        if isinstance(data.risk_free_rate, pd.Series):
            rf_annual = float(
                data.risk_free_rate.reindex(rets_df.index).ffill().fillna(0.0).iloc[-1]
            )
        else:
            rf_annual = float(data.risk_free_rate)
        rf_daily = rf_annual / 252.0

        w = cp.Variable(n)
        constraints = build_cvxpy_constraints(
            w,
            assets,
            data,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
            fully_invested=self.fully_invested,
            max_leverage=self.max_leverage,
            max_turnover=self.max_turnover,
            current_weights=current_weights,
            sector_mapper=self.sector_mapper,
            sector_lower=self.sector_lower,
            sector_upper=self.sector_upper,
        )
        if (
            not self.fully_invested
            and not self.market_neutral
            and self.max_leverage is None
        ):
            constraints.append(cp.sum(w) <= 1.0)

        port_r = R @ w + (1.0 - cp.sum(w)) * rf_daily
        constraints.append(1.0 + port_r >= self.solvency_floor)

        if self.max_drawdown is not None or self.max_cdar is not None:
            y = cp.cumsum(port_r)
            u = cp.Variable(t_len)
            constraints.append(u[0] >= y[0])
            constraints.append(u[0] >= 0.0)
            if t_len > 1:
                constraints.append(u[1:] >= u[:-1])
                constraints.append(u[1:] >= y[1:])
            dd = u - y
            if self.max_drawdown is not None:
                constraints.append(dd <= self.max_drawdown)
            if self.max_cdar is not None:
                zeta = cp.Variable()
                z = cp.Variable(t_len, nonneg=True)
                constraints.append(z >= dd - zeta)
                constraints.append(
                    zeta + cp.sum(z) / ((1.0 - self.cdar_alpha) * float(t_len))
                    <= self.max_cdar
                )

        obj_expr: Any = cp.sum(cp.log(1.0 + port_r)) / float(t_len)
        if self.l2_gamma > 0.0:
            obj_expr = obj_expr - self.l2_gamma * cp.sum_squares(w)

        prob = cp.Problem(cp.Maximize(obj_expr), constraints)
        status = solve_cvxpy_problem(prob, preferred_solvers=("CLARABEL", "SCS"))

        if w.value is None or status not in ("OPTIMAL", "OPTIMAL_INACCURATE"):
            w_fallback = (
                np.zeros(n, dtype=np.float64)
                if not self.fully_invested
                else np.full(n, 1.0 / max(1, n), dtype=np.float64)
            )
            return OptimizationResult(
                name="FractionalKelly",
                weights=pd.Series(w_fallback, index=assets),
                status=status,
                metadata={"kelly_fraction": self.kelly_fraction},
            )

        w_full = np.asarray(w.value, dtype=np.float64)
        lb, ub = resolve_weight_bounds(
            assets, weight_bounds=self.weight_bounds, market_neutral=self.market_neutral
        )
        if not self.fully_invested and not self.market_neutral:
            w_out = np.clip(self.kelly_fraction * w_full, lb, ub)
            if self.max_leverage is not None:
                gross = float(np.sum(np.abs(w_out)))
                if gross > float(self.max_leverage) and gross > 1e-12:
                    w_out = w_out * (float(self.max_leverage) / gross)
        elif self.fully_invested and self.kelly_fraction <= 1.0:
            eq_w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
            w_out = np.clip(
                self.kelly_fraction * w_full + (1.0 - self.kelly_fraction) * eq_w,
                lb,
                ub,
            )
        else:
            w_out = np.clip(w_full, lb, ub)

        realized_r = R @ w_out + (1.0 - float(np.sum(w_out))) * rf_daily
        daily_log_growth = float(np.mean(np.log(np.clip(1.0 + realized_r, 1e-8, None))))
        max_dd_insample = _compute_max_drawdown(realized_r)

        return OptimizationResult(
            name="FractionalKelly",
            weights=pd.Series(w_out, index=assets),
            status=status,
            expected_return=float(daily_log_growth * 252.0),
            metadata={
                "kelly_fraction": self.kelly_fraction,
                "expected_log_growth_daily": daily_log_growth,
                "annualized_log_growth": float(daily_log_growth * 252.0),
                "gross_exposure": float(np.sum(np.abs(w_out))),
                "cash_weight": float(1.0 - np.sum(w_out)),
                "in_sample_max_drawdown": max_dd_insample,
            },
        )


__all__ = ["FractionalKellyAllocator"]
