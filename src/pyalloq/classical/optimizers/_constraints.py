"""Shared institutional constraint builders and CVXPY solver helpers."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData

_logger = logging.getLogger(__name__)
DEFAULT_SOLVER_ORDER: tuple[str, ...] = ("CLARABEL", "SCS", "HIGHS", "OSQP", "SCIPY")


def resolve_weight_bounds(
    assets: Sequence[str],
    weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (0.0, 1.0),
    market_neutral: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve per-asset lower and upper bounds."""
    n = len(assets)
    if isinstance(weight_bounds, tuple):
        low, high = float(weight_bounds[0]), float(weight_bounds[1])
        if market_neutral and low >= 0.0:
            low = -high
        return np.full(n, low, dtype=np.float64), np.full(n, high, dtype=np.float64)

    lb = np.zeros(n, dtype=np.float64)
    ub = np.ones(n, dtype=np.float64)
    default_low = -1.0 if market_neutral else 0.0
    for idx, asset in enumerate(assets):
        b = weight_bounds.get(str(asset), (default_low, 1.0))
        lb[idx] = float(b[0])
        ub[idx] = float(b[1])
    return lb, ub


def _resolve_sector_mapper(
    assets: Sequence[str],
    data: MarketData | None,
    sector_mapper: Mapping[str, str] | pd.Series | None,
) -> pd.Series | None:
    if isinstance(sector_mapper, pd.Series):
        return sector_mapper.reindex(list(assets))
    if isinstance(sector_mapper, Mapping):
        return pd.Series(dict(sector_mapper)).reindex(list(assets))
    if (
        data is not None
        and data.cross_sectional is not None
        and "sector" in data.cross_sectional.columns
    ):
        return data.cross_sectional["sector"].reindex(list(assets))
    return None


def resolve_sector_constraints(
    w_var: Any,
    assets: Sequence[str],
    data: MarketData | None,
    sector_mapper: Mapping[str, str] | pd.Series | None = None,
    sector_lower: Mapping[str, float] | None = None,
    sector_upper: Mapping[str, float] | None = None,
    scale_var: Any | None = None,
) -> list[Any]:
    """Build CVXPY sector lower/upper exposure constraints."""
    if not sector_lower and not sector_upper:
        return []
    mapper = _resolve_sector_mapper(assets, data, sector_mapper)
    if mapper is None:
        return []

    constraints: list[Any] = []
    rhs_scale = 1.0 if scale_var is None else scale_var

    if sector_lower:
        for sector, min_w in sector_lower.items():
            mask = (mapper == sector).to_numpy(dtype=bool)
            if np.any(mask):
                constraints.append(cp.sum(w_var[mask]) >= float(min_w) * rhs_scale)

    if sector_upper:
        for sector, max_w in sector_upper.items():
            mask = (mapper == sector).to_numpy(dtype=bool)
            if np.any(mask):
                constraints.append(cp.sum(w_var[mask]) <= float(max_w) * rhs_scale)

    return constraints


def build_cvxpy_constraints(
    w_var: Any,
    assets: Sequence[str],
    data: MarketData | None,
    *,
    weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (0.0, 1.0),
    market_neutral: bool = False,
    fully_invested: bool = True,
    max_leverage: float | None = None,
    max_turnover: float | None = None,
    current_weights: pd.Series | None = None,
    sector_mapper: Mapping[str, str] | pd.Series | None = None,
    sector_lower: Mapping[str, float] | None = None,
    sector_upper: Mapping[str, float] | None = None,
    scale_var: Any | None = None,
) -> list[Any]:
    """Build standard PyAlloq institutional CVXPY constraints (with optional homogenization scale)."""
    lb, ub = resolve_weight_bounds(
        assets, weight_bounds=weight_bounds, market_neutral=market_neutral
    )
    rhs_scale = 1.0 if scale_var is None else scale_var

    constraints: list[Any] = [
        w_var >= lb * rhs_scale,
        w_var <= ub * rhs_scale,
    ]

    if market_neutral:
        constraints.append(cp.sum(w_var) == 0.0)
        lev = max_leverage if max_leverage is not None else 1.0
        constraints.append(cp.norm1(w_var) <= float(lev) * rhs_scale)
    else:
        if fully_invested:
            constraints.append(cp.sum(w_var) == 1.0 * rhs_scale)
        if max_leverage is not None:
            constraints.append(cp.norm1(w_var) <= float(max_leverage) * rhs_scale)

    if max_turnover is not None and current_weights is not None:
        w_prev = (
            current_weights.reindex(list(assets)).fillna(0.0).to_numpy(dtype=np.float64)
        )
        constraints.append(
            cp.norm1(w_var - w_prev * rhs_scale) <= float(max_turnover) * rhs_scale
        )

    constraints.extend(
        resolve_sector_constraints(
            w_var,
            assets,
            data,
            sector_mapper=sector_mapper,
            sector_lower=sector_lower,
            sector_upper=sector_upper,
            scale_var=scale_var,
        )
    )
    return constraints


def solve_cvxpy_problem(
    prob: cp.Problem,
    preferred_solvers: tuple[str, ...] = DEFAULT_SOLVER_ORDER,
) -> str:
    """Solve a CVXPY problem trying available installed solvers cleanly."""
    installed = set(cp.installed_solvers())
    candidates = [s for s in preferred_solvers if s in installed]
    if not candidates:
        candidates = list(installed)

    last_status = "SOLVER_ERROR"
    for solver_name in candidates:
        try:
            prob.solve(solver=solver_name)
            status = str(prob.status) if prob.status is not None else "UNKNOWN"
            last_status = status
            if status in ("optimal", "optimal_inaccurate"):
                return status.upper()
        except (cp.SolverError, ValueError, ArithmeticError, RuntimeError) as exc:
            _logger.debug("CVXPY solver %s failed: %s", solver_name, exc)
            continue

    try:
        prob.solve()
        status = str(prob.status) if prob.status is not None else "UNKNOWN"
        last_status = status
    except (cp.SolverError, ValueError, ArithmeticError, RuntimeError) as exc:
        _logger.debug("Default CVXPY solver failed: %s", exc)
    return last_status.upper()


def project_weights_onto_constraints(
    raw_weights: np.ndarray,
    assets: Sequence[str],
    data: MarketData | None,
    *,
    weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (0.0, 1.0),
    market_neutral: bool = False,
    fully_invested: bool = True,
    max_leverage: float | None = None,
    max_turnover: float | None = None,
    current_weights: pd.Series | None = None,
    sector_mapper: Mapping[str, str] | pd.Series | None = None,
    sector_lower: Mapping[str, float] | None = None,
    sector_upper: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, str]:
    """Euclidean projection of raw weights onto institutional portfolio constraints."""
    n = len(assets)
    w = cp.Variable(n)
    constraints = build_cvxpy_constraints(
        w,
        assets,
        data,
        weight_bounds=weight_bounds,
        market_neutral=market_neutral,
        fully_invested=fully_invested,
        max_leverage=max_leverage,
        max_turnover=max_turnover,
        current_weights=current_weights,
        sector_mapper=sector_mapper,
        sector_lower=sector_lower,
        sector_upper=sector_upper,
    )
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w - raw_weights)), constraints)
    status = solve_cvxpy_problem(prob)
    if w.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
        return np.asarray(w.value, dtype=np.float64), status

    lb, ub = resolve_weight_bounds(
        assets, weight_bounds=weight_bounds, market_neutral=market_neutral
    )
    fallback = np.clip(raw_weights, lb, ub)
    if market_neutral:
        fallback = fallback - np.mean(fallback)
    elif fully_invested and abs(float(np.sum(fallback))) > 1e-12:
        fallback = fallback / float(np.sum(fallback))
    return fallback, status
