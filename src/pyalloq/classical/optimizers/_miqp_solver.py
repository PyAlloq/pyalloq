"""Mixed-integer quadratic/conic/linear solver infrastructure for combinatorial constraints."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.constraints import CombinatorialConstraintSpec
from pyalloq_core.data import MarketData

from pyalloq.classical.optimizers._constraints import resolve_sector_constraints

_logger = logging.getLogger(__name__)

MILP_SOLVER_ORDER: tuple[str, ...] = (
    "HIGHS",
    "SCIP",
    "GUROBI",
    "MOSEK",
    "CPLEX",
    "SCIPY",
    "GLPK_MI",
)
NATIVE_MIQP_SOLVER_ORDER: tuple[str, ...] = (
    "SCIP",
    "GUROBI",
    "MOSEK",
    "CPLEX",
    "ECOS_BB",
)
CONTINUOUS_SOLVER_ORDER: tuple[str, ...] = ("CLARABEL", "OSQP", "SCS", "CVXOPT")


@dataclass
class CombinatorialSolveResult:
    """Result returned by the combinatorial MILP / MIQP / OA / Dinkelbach solvers."""

    weights: np.ndarray | None
    status: str
    objective_value: float | None = None
    solver_used: str | None = None
    backend: str = "milp"
    active_mask: np.ndarray | None = None
    iterations: int = 0
    gap: float | None = None


def has_native_miqp_solver() -> bool:
    """Return True if CVXPY reports at least one native MIQP/MISOCP solver."""
    installed = set(cp.installed_solvers())
    return any(s in installed for s in NATIVE_MIQP_SOLVER_ORDER)


def _select_solver(
    order: tuple[str, ...],
    explicit_solver: str | None = None,
) -> str | None:
    """Select the highest-priority installed solver or validate an explicit override."""
    installed = set(cp.installed_solvers())
    if explicit_solver is not None:
        normalized = explicit_solver.strip().upper()
        if normalized not in installed:
            raise ValueError(
                f"Requested MIP solver '{explicit_solver}' is not available in CVXPY "
                f"(installed: {sorted(installed)}). Install optional native MIQP support "
                "with `pip install pyalloq[mip]` or unset `mip_solver` to use the "
                "built-in HIGHS + CLARABEL solver."
            )
        return normalized
    for candidate in order:
        if candidate in installed:
            return candidate
    return None


def _solve_problem_with_fallback(
    prob: cp.Problem,
    solver_order: tuple[str, ...],
    explicit_solver: str | None = None,
) -> tuple[str, str | None]:
    """Solve a CVXPY problem against ordered solver candidates."""
    installed = set(cp.installed_solvers())
    if explicit_solver is not None:
        chosen = _select_solver(solver_order, explicit_solver=explicit_solver)
        assert chosen is not None
        candidates = [chosen]
    else:
        candidates = [s for s in solver_order if s in installed]

    last_status = "SOLVER_ERROR"
    for solver_name in candidates:
        try:
            prob.solve(solver=solver_name)
            status = str(prob.status).upper() if prob.status is not None else "UNKNOWN"
            last_status = status
            used = (
                prob.solver_stats.solver_name
                if getattr(prob, "solver_stats", None) is not None
                and prob.solver_stats is not None
                else solver_name
            )
            if status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
                return status, used
        except (cp.SolverError, ValueError, ArithmeticError, RuntimeError) as exc:
            _logger.debug(
                "Solver %s failed on combinatorial problem: %s", solver_name, exc
            )
            continue
    return last_status, None


def tighten_bounds_for_spec(
    lb: np.ndarray,
    ub: np.ndarray,
    spec: CombinatorialConstraintSpec | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply `CombinatorialConstraintSpec.max_position` tightening to box bounds."""
    lb_out = np.asarray(lb, dtype=np.float64).copy()
    ub_out = np.asarray(ub, dtype=np.float64).copy()
    if spec is None or spec.max_position is None:
        return lb_out, ub_out
    max_pos = float(spec.max_position)
    ub_out = np.minimum(ub_out, max_pos)
    lb_out = np.where(lb_out < 0.0, np.maximum(lb_out, -max_pos), lb_out)
    return lb_out, ub_out


def clean_combinatorial_weights(
    weights: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    spec: CombinatorialConstraintSpec,
    *,
    market_neutral: bool = False,
    fully_invested: bool = True,
    active_mask: np.ndarray | None = None,
    w_prev: np.ndarray | None = None,
) -> np.ndarray:
    """Clean combinatorial weights without dragging zeroed positions back to positive bounds."""
    w = np.asarray(weights, dtype=np.float64).copy()
    zero_tol = float(spec.zero_tol)

    if active_mask is not None:
        w[~np.asarray(active_mask, dtype=bool)] = 0.0
    w[np.abs(w) < zero_tol] = 0.0

    if w_prev is not None and spec.has_trade_binaries:
        no_trade = np.abs(w - w_prev) < zero_tol
        w[no_trade] = w_prev[no_trade]

    is_active = np.abs(w) >= zero_tol
    if active_mask is not None:
        is_active = is_active & np.asarray(active_mask, dtype=bool)
        w[~is_active] = 0.0

    min_pos = float(spec.min_position or 0.0)
    if np.any(is_active):
        if np.all(lb >= 0.0):
            act_lb = np.maximum(lb, min_pos)
            w[is_active] = np.clip(w[is_active], act_lb[is_active], ub[is_active])
        else:
            for idx in np.flatnonzero(is_active):
                if w[idx] > 0.0:
                    lo_i = max(float(lb[idx]), min_pos)
                    hi_i = max(float(ub[idx]), lo_i)
                    w[idx] = float(np.clip(w[idx], lo_i, hi_i))
                elif w[idx] < 0.0:
                    hi_i = min(float(ub[idx]), -min_pos)
                    lo_i = min(float(lb[idx]), hi_i)
                    w[idx] = float(np.clip(w[idx], lo_i, hi_i))

    if not market_neutral and fully_invested:
        total = float(np.sum(w))
        if abs(total - 1.0) > 1e-7 and abs(total) > 1e-12:
            if w_prev is not None and spec.has_trade_binaries:
                traded = np.abs(w - w_prev) >= zero_tol
                fixed_sum = float(np.sum(w[~traded]))
                traded_sum = float(np.sum(w[traded]))
                if abs(traded_sum) > 1e-12 and abs(1.0 - fixed_sum) > 1e-12:
                    w[traded] = w[traded] * ((1.0 - fixed_sum) / traded_sum)
                else:
                    w = w / total
            else:
                w = w / total
    return w


def build_combinatorial_portfolio_constraints(
    w_var: cp.Variable,
    assets: Sequence[str],
    data: MarketData | None,
    lb: np.ndarray,
    ub: np.ndarray,
    spec: CombinatorialConstraintSpec,
    *,
    market_neutral: bool = False,
    fully_invested: bool = True,
    max_leverage: float | None = None,
    max_turnover: float | None = None,
    current_weights: pd.Series | None = None,
    sector_mapper: Mapping[str, str] | pd.Series | None = None,
    sector_lower: Mapping[str, float] | None = None,
    sector_upper: Mapping[str, float] | None = None,
    fixed_binaries: Mapping[str, np.ndarray] | None = None,
    relax_binaries: bool = False,
) -> tuple[list[Any], dict[str, cp.Variable]]:
    """Build linear/MIP or fixed-binary continuous portfolio constraints.

    When ``fixed_binaries`` is supplied, constant numpy arrays replace all binary
    variables so CVXPY treats the resulting subproblem as purely continuous.
    """
    n = len(assets)
    constraints: list[Any] = []
    binary_vars: dict[str, cp.Variable] = {}

    def _bin_or_const(name: str) -> Any:
        if fixed_binaries is not None:
            return np.asarray(fixed_binaries[name], dtype=np.float64)
        if relax_binaries:
            var = cp.Variable(n, name=name)
            constraints.extend([var >= 0.0, var <= 1.0])
        else:
            var = cp.Variable(n, boolean=True, name=name)
        binary_vars[name] = var
        return var

    min_pos = float(spec.min_position or 0.0)

    if spec.has_active_position_binaries:
        if np.all(lb >= 0.0):
            z_active = _bin_or_const("z_active")
            act_lb = np.maximum(lb, min_pos)
            impossible = act_lb > ub + 1e-12
            if fixed_binaries is None and np.any(impossible):
                constraints.append(z_active[impossible] == 0.0)
            constraints.append(w_var >= cp.multiply(act_lb, z_active))
            constraints.append(w_var <= cp.multiply(ub, z_active))

            if fixed_binaries is None:
                if spec.max_assets is not None:
                    constraints.append(cp.sum(z_active) <= int(spec.max_assets))
                if spec.min_assets is not None:
                    constraints.append(cp.sum(z_active) >= int(spec.min_assets))

            if market_neutral:
                lev = float(max_leverage if max_leverage is not None else 1.0)
                constraints.append(cp.sum(w_var) <= lev)
            elif max_leverage is not None:
                constraints.append(cp.sum(w_var) <= float(max_leverage))
        else:
            w_pos = cp.Variable(n, nonneg=True)
            w_neg = cp.Variable(n, nonneg=True)
            constraints.append(w_var == w_pos - w_neg)

            z_pos = _bin_or_const("z_pos")
            z_neg = _bin_or_const("z_neg")
            if fixed_binaries is None:
                constraints.append(z_pos + z_neg <= 1.0)

            u_pos = np.maximum(ub, 0.0)
            l_pos = np.maximum(np.maximum(lb, 0.0), min_pos)
            imp_pos = (u_pos <= 1e-12) | (l_pos > u_pos + 1e-12)
            if fixed_binaries is None and np.any(imp_pos):
                constraints.append(z_pos[imp_pos] == 0.0)
            constraints.append(w_pos >= cp.multiply(l_pos, z_pos))
            constraints.append(w_pos <= cp.multiply(u_pos, z_pos))

            u_neg = np.maximum(-lb, 0.0)
            l_neg = np.maximum(np.maximum(-ub, 0.0), min_pos)
            imp_neg = (u_neg <= 1e-12) | (l_neg > u_neg + 1e-12)
            if fixed_binaries is None and np.any(imp_neg):
                constraints.append(z_neg[imp_neg] == 0.0)
            constraints.append(w_neg >= cp.multiply(l_neg, z_neg))
            constraints.append(w_neg <= cp.multiply(u_neg, z_neg))

            if fixed_binaries is None:
                if spec.max_assets is not None:
                    constraints.append(cp.sum(z_pos + z_neg) <= int(spec.max_assets))
                if spec.min_assets is not None:
                    constraints.append(cp.sum(z_pos + z_neg) >= int(spec.min_assets))

            if market_neutral:
                lev = float(max_leverage if max_leverage is not None else 1.0)
                constraints.append(cp.sum(w_pos + w_neg) <= lev)
            elif max_leverage is not None:
                constraints.append(cp.sum(w_pos + w_neg) <= float(max_leverage))
    else:
        constraints.extend([w_var >= lb, w_var <= ub])
        if market_neutral:
            lev = float(max_leverage if max_leverage is not None else 1.0)
            constraints.append(cp.norm1(w_var) <= lev)
        elif max_leverage is not None:
            constraints.append(cp.norm1(w_var) <= float(max_leverage))

    if market_neutral:
        constraints.append(cp.sum(w_var) == 0.0)
    elif fully_invested:
        constraints.append(cp.sum(w_var) == 1.0)

    if current_weights is not None and spec.has_trade_binaries:
        w_prev = (
            current_weights.reindex(list(assets)).fillna(0.0).to_numpy(dtype=np.float64)
        )
        d_pos = cp.Variable(n, nonneg=True)
        d_neg = cp.Variable(n, nonneg=True)
        constraints.append(w_var - w_prev == d_pos - d_neg)

        t_pos = _bin_or_const("t_pos")
        t_neg = _bin_or_const("t_neg")
        if fixed_binaries is None:
            constraints.append(t_pos + t_neg <= 1.0)

        eff_lb = np.minimum(lb, 0.0) if spec.has_active_position_binaries else lb
        eff_ub = np.maximum(ub, 0.0) if spec.has_active_position_binaries else ub
        m_pos = np.maximum(eff_ub - w_prev, 0.0)
        m_neg = np.maximum(w_prev - eff_lb, 0.0)
        delta = float(spec.min_trade or 0.0)

        if fixed_binaries is None:
            imp_t_pos = (m_pos < delta - 1e-12) | (m_pos <= 1e-12)
            imp_t_neg = (m_neg < delta - 1e-12) | (m_neg <= 1e-12)
            if np.any(imp_t_pos):
                constraints.append(t_pos[imp_t_pos] == 0.0)
            if np.any(imp_t_neg):
                constraints.append(t_neg[imp_t_neg] == 0.0)

        constraints.append(d_pos >= delta * t_pos)
        constraints.append(d_pos <= cp.multiply(m_pos, t_pos))
        constraints.append(d_neg >= delta * t_neg)
        constraints.append(d_neg <= cp.multiply(m_neg, t_neg))

        if fixed_binaries is None and spec.max_trades is not None:
            constraints.append(cp.sum(t_pos + t_neg) <= int(spec.max_trades))
        if max_turnover is not None:
            constraints.append(cp.sum(d_pos + d_neg) <= float(max_turnover))
    elif max_turnover is not None and current_weights is not None:
        w_prev = (
            current_weights.reindex(list(assets)).fillna(0.0).to_numpy(dtype=np.float64)
        )
        constraints.append(cp.norm1(w_var - w_prev) <= float(max_turnover))

    constraints.extend(
        resolve_sector_constraints(
            w_var,
            assets,
            data,
            sector_mapper=sector_mapper,
            sector_lower=sector_lower,
            sector_upper=sector_upper,
        )
    )
    return constraints, binary_vars


def _extract_active_mask(
    w_val: np.ndarray,
    binaries: Mapping[str, np.ndarray] | None,
    spec: CombinatorialConstraintSpec,
) -> np.ndarray:
    """Derive active-asset boolean mask from binary solution or solved weights."""
    if binaries is not None:
        if "z_active" in binaries:
            return np.asarray(binaries["z_active"], dtype=np.float64) > 0.5
        if "z_pos" in binaries and "z_neg" in binaries:
            return (np.asarray(binaries["z_pos"], dtype=np.float64) > 0.5) | (
                np.asarray(binaries["z_neg"], dtype=np.float64) > 0.5
            )
    return np.abs(w_val) >= float(spec.zero_tol)


def _extract_binary_dict(
    binary_vars: Mapping[str, cp.Variable],
) -> dict[str, np.ndarray]:
    """Extract rounded binary numpy arrays from solved CVXPY boolean variables."""
    out: dict[str, np.ndarray] = {}
    for name, var in binary_vars.items():
        val = (
            np.zeros(var.shape[0], dtype=np.float64)
            if var.value is None
            else np.rint(np.asarray(var.value, dtype=np.float64))
        )
        out[name] = np.clip(val, 0.0, 1.0)
    return out


def _binary_signature(b_hat: Mapping[str, np.ndarray]) -> tuple[int, ...]:
    return tuple(int(v) for key in sorted(b_hat) for v in b_hat[key])


def solve_milp_problem(
    prob: cp.Problem,
    spec: CombinatorialConstraintSpec,
) -> tuple[str, str | None]:
    """Solve a pure MILP problem using installed MILP solvers."""
    return _solve_problem_with_fallback(
        prob, MILP_SOLVER_ORDER, explicit_solver=spec.mip_solver
    )


LinearCoreBuilder = Callable[
    [cp.Variable, Mapping[str, np.ndarray] | None, bool],
    tuple[list[Any], dict[str, cp.Variable], Any],
]


def _evaluate_convex_objective(
    w_val: np.ndarray,
    extra_lin_val: float,
    *,
    quad_Q: np.ndarray | None,
    soc_L_T: np.ndarray | None,
    soc_weight: float,
    linear_c: np.ndarray | None,
) -> float:
    total = float(extra_lin_val)
    if quad_Q is not None:
        total += 0.5 * float(w_val.T @ quad_Q @ w_val)
    if soc_L_T is not None and soc_weight > 0.0:
        total += float(soc_weight) * float(np.linalg.norm(soc_L_T @ w_val))
    if linear_c is not None:
        total += float(linear_c @ w_val)
    return total


def solve_combinatorial_convex(
    n_assets: int,
    spec: CombinatorialConstraintSpec,
    build_linear_core: LinearCoreBuilder,
    *,
    quad_Q: np.ndarray | None = None,
    soc_L_T: np.ndarray | None = None,
    soc_weight: float = 0.0,
    linear_c: np.ndarray | None = None,
    quad_constraint_G: np.ndarray | None = None,
    quad_constraint_rhs: float | None = None,
    backend_prefix: str = "miqp",
) -> CombinatorialSolveResult:
    """Solve a combinatorial MIQP or MISOCP problem via native MIP or Outer Approximation."""
    sym_Q: np.ndarray | None = None
    if quad_Q is not None:
        sym_Q = 0.5 * (quad_Q + quad_Q.T)

    sym_G: np.ndarray | None = None
    if quad_constraint_G is not None:
        sym_G = 0.5 * (quad_constraint_G + quad_constraint_G.T)

    if sym_Q is None and (soc_L_T is None or soc_weight <= 0.0) and sym_G is None:
        w = cp.Variable(n_assets)
        cons, bin_vars, extra_lin = build_linear_core(w, None, False)
        obj: Any = extra_lin
        if linear_c is not None:
            obj = obj + (linear_c @ w)
        prob = cp.Problem(cp.Minimize(obj), cons)
        status, solver_used = solve_milp_problem(prob, spec)
        if status in ("OPTIMAL", "OPTIMAL_INACCURATE") and w.value is not None:
            w_val = np.asarray(w.value, dtype=np.float64)
            b_hat = _extract_binary_dict(bin_vars)
            return CombinatorialSolveResult(
                weights=w_val,
                status=status,
                objective_value=float(prob.value or 0.0),
                solver_used=solver_used,
                backend="milp_native",
                active_mask=_extract_active_mask(w_val, b_hat, spec),
            )
        return CombinatorialSolveResult(
            weights=None, status=status, solver_used=solver_used, backend="milp_native"
        )

    explicit_native = (
        spec.mip_solver is not None
        and spec.mip_solver.strip().upper() in NATIVE_MIQP_SOLVER_ORDER
    )
    use_native = False
    if spec.mip_solver is not None:
        _select_solver(NATIVE_MIQP_SOLVER_ORDER + MILP_SOLVER_ORDER, spec.mip_solver)
        use_native = explicit_native
    elif has_native_miqp_solver():
        use_native = True

    if use_native:
        w = cp.Variable(n_assets)
        cons, bin_vars, extra_lin = build_linear_core(w, None, False)
        obj = extra_lin
        if sym_Q is not None:
            obj = obj + 0.5 * cp.quad_form(w, cp.psd_wrap(sym_Q))
        if soc_L_T is not None and soc_weight > 0.0:
            obj = obj + float(soc_weight) * cp.norm2(soc_L_T @ w)
        if linear_c is not None:
            obj = obj + (linear_c @ w)
        if sym_G is not None and quad_constraint_rhs is not None:
            cons.append(
                cp.quad_form(w, cp.psd_wrap(sym_G)) <= float(quad_constraint_rhs)
            )
        prob = cp.Problem(cp.Minimize(obj), cons)
        status, solver_used = _solve_problem_with_fallback(
            prob, NATIVE_MIQP_SOLVER_ORDER, explicit_solver=spec.mip_solver
        )
        if status in ("OPTIMAL", "OPTIMAL_INACCURATE") and w.value is not None:
            w_val = np.asarray(w.value, dtype=np.float64)
            b_hat = _extract_binary_dict(bin_vars)
            return CombinatorialSolveResult(
                weights=w_val,
                status=status,
                objective_value=float(prob.value or 0.0),
                solver_used=solver_used,
                backend=f"{backend_prefix}_native",
                active_mask=_extract_active_mask(w_val, b_hat, spec),
            )
        return CombinatorialSolveResult(
            weights=None,
            status=status,
            solver_used=solver_used,
            backend=f"{backend_prefix}_native",
        )

    return _solve_outer_approximation(
        n_assets=n_assets,
        spec=spec,
        build_linear_core=build_linear_core,
        quad_Q=sym_Q,
        soc_L_T=soc_L_T,
        soc_weight=soc_weight,
        linear_c=linear_c,
        quad_constraint_G=sym_G,
        quad_constraint_rhs=quad_constraint_rhs,
        backend_prefix=backend_prefix,
    )


def _solve_outer_approximation(
    n_assets: int,
    spec: CombinatorialConstraintSpec,
    build_linear_core: LinearCoreBuilder,
    *,
    quad_Q: np.ndarray | None,
    soc_L_T: np.ndarray | None,
    soc_weight: float,
    linear_c: np.ndarray | None,
    quad_constraint_G: np.ndarray | None,
    quad_constraint_rhs: float | None,
    backend_prefix: str,
) -> CombinatorialSolveResult:
    """Duran-Grossmann Outer Approximation using HIGHS (Master MILP) + CLARABEL (NLP)."""
    has_quad_obj = quad_Q is not None
    has_soc_obj = soc_L_T is not None and soc_weight > 0.0
    soc_gram = (soc_L_T.T @ soc_L_T) if soc_L_T is not None else None

    w_master = cp.Variable(n_assets)
    master_cons, bin_vars, master_extra = build_linear_core(w_master, None, False)

    eta_quad = cp.Variable(nonneg=True) if has_quad_obj else None
    eta_soc = cp.Variable(nonneg=True) if has_soc_obj else None

    master_obj: Any = master_extra
    if eta_quad is not None:
        master_obj = master_obj + eta_quad
    if eta_soc is not None:
        master_obj = master_obj + float(soc_weight) * eta_soc
    if linear_c is not None:
        master_obj = master_obj + (linear_c @ w_master)

    cut_constraints: list[Any] = []

    def _add_cuts_at_point(w_bar: np.ndarray) -> None:
        if eta_quad is not None and quad_Q is not None:
            grad_q = quad_Q @ w_bar
            val_q = 0.5 * float(w_bar.T @ grad_q)
            cut_constraints.append(eta_quad >= grad_q @ w_master - val_q)
        if eta_soc is not None and soc_L_T is not None and soc_gram is not None:
            sigma = float(np.linalg.norm(soc_L_T @ w_bar))
            if sigma > 1e-12:
                grad_s = (soc_gram @ w_bar) / sigma
                cut_constraints.append(eta_soc >= grad_s @ w_master)
        if quad_constraint_G is not None and quad_constraint_rhs is not None:
            grad_g = 2.0 * (quad_constraint_G @ w_bar)
            val_g = float(w_bar.T @ quad_constraint_G @ w_bar)
            cut_constraints.append(
                grad_g @ w_master - val_g <= float(quad_constraint_rhs)
            )

    def _add_nogood_cut(b_hat: Mapping[str, np.ndarray]) -> None:
        terms: list[Any] = []
        for name, var in bin_vars.items():
            vals = b_hat[name]
            ones_idx = vals > 0.5
            zeros_idx = ~ones_idx
            if np.any(ones_idx):
                terms.append(cp.sum(1.0 - var[ones_idx]))
            if np.any(zeros_idx):
                terms.append(cp.sum(var[zeros_idx]))
        if terms:
            cut_constraints.append(cp.sum(terms) >= 1.0)

    # Step 0: Continuous relaxation warm-start cuts
    w_relax = cp.Variable(n_assets)
    rel_cons, _rel_bins, rel_extra = build_linear_core(w_relax, None, True)
    rel_obj: Any = rel_extra
    if quad_Q is not None:
        rel_obj = rel_obj + 0.5 * cp.quad_form(w_relax, cp.psd_wrap(quad_Q))
    if soc_L_T is not None and soc_weight > 0.0:
        rel_obj = rel_obj + float(soc_weight) * cp.norm2(soc_L_T @ w_relax)
    if linear_c is not None:
        rel_obj = rel_obj + (linear_c @ w_relax)
    if quad_constraint_G is not None and quad_constraint_rhs is not None:
        rel_cons.append(
            cp.quad_form(w_relax, cp.psd_wrap(quad_constraint_G))
            <= float(quad_constraint_rhs)
        )
    rel_prob = cp.Problem(cp.Minimize(rel_obj), rel_cons)
    rel_status, _ = _solve_problem_with_fallback(rel_prob, CONTINUOUS_SOLVER_ORDER)
    if rel_status in ("OPTIMAL", "OPTIMAL_INACCURATE") and w_relax.value is not None:
        _add_cuts_at_point(np.asarray(w_relax.value, dtype=np.float64))

    best_w: np.ndarray | None = None
    best_bins: dict[str, np.ndarray] | None = None
    ub = float("inf")
    lb = float("-inf")
    last_milp_solver: str | None = None
    last_nlp_solver: str | None = None
    last_status = "INFEASIBLE"
    seen_binaries: set[tuple[int, ...]] = set()
    iters = 0

    for k in range(int(spec.oa_max_iter)):
        iters = k + 1
        master_prob = cp.Problem(cp.Minimize(master_obj), master_cons + cut_constraints)
        m_status, m_solver = solve_milp_problem(master_prob, spec)
        if m_solver is not None:
            last_milp_solver = m_solver

        if m_status not in ("OPTIMAL", "OPTIMAL_INACCURATE") or w_master.value is None:
            if best_w is not None:
                # All remaining integer combinations were cut off or exhausted
                return CombinatorialSolveResult(
                    weights=best_w,
                    status="OPTIMAL",
                    objective_value=ub,
                    solver_used=f"{last_milp_solver or 'HIGHS'}+{last_nlp_solver or 'CLARABEL'}",
                    backend=f"{backend_prefix}_oa",
                    active_mask=_extract_active_mask(best_w, best_bins, spec),
                    iterations=iters,
                    gap=0.0,
                )
            last_status = m_status
            break

        w_mip = np.asarray(w_master.value, dtype=np.float64)
        mip_obj = float(master_prob.value) if master_prob.value is not None else lb
        lb = max(lb, mip_obj)

        if best_w is not None and np.isfinite(ub):
            rel_gap = (ub - lb) / (1.0 + abs(ub))
            if rel_gap <= float(spec.oa_tol):
                return CombinatorialSolveResult(
                    weights=best_w,
                    status="OPTIMAL",
                    objective_value=ub,
                    solver_used=f"{last_milp_solver or 'HIGHS'}+{last_nlp_solver or 'CLARABEL'}",
                    backend=f"{backend_prefix}_oa",
                    active_mask=_extract_active_mask(best_w, best_bins, spec),
                    iterations=iters,
                    gap=max(0.0, rel_gap),
                )

        b_hat = _extract_binary_dict(bin_vars)
        b_sig = _binary_signature(b_hat)
        if b_sig in seen_binaries:
            break
        seen_binaries.add(b_sig)

        # Fixed-binary continuous NLP subproblem
        w_nlp = cp.Variable(n_assets)
        nlp_cons, _, nlp_extra = build_linear_core(w_nlp, b_hat, False)
        nlp_obj: Any = nlp_extra
        if quad_Q is not None:
            nlp_obj = nlp_obj + 0.5 * cp.quad_form(w_nlp, cp.psd_wrap(quad_Q))
        if soc_L_T is not None and soc_weight > 0.0:
            nlp_obj = nlp_obj + float(soc_weight) * cp.norm2(soc_L_T @ w_nlp)
        if linear_c is not None:
            nlp_obj = nlp_obj + (linear_c @ w_nlp)
        if quad_constraint_G is not None and quad_constraint_rhs is not None:
            nlp_cons.append(
                cp.quad_form(w_nlp, cp.psd_wrap(quad_constraint_G))
                <= float(quad_constraint_rhs)
            )

        nlp_prob = cp.Problem(cp.Minimize(nlp_obj), nlp_cons)
        n_status, n_solver = _solve_problem_with_fallback(
            nlp_prob, CONTINUOUS_SOLVER_ORDER
        )
        if n_solver is not None:
            last_nlp_solver = n_solver

        if n_status in ("OPTIMAL", "OPTIMAL_INACCURATE") and w_nlp.value is not None:
            w_sub = np.asarray(w_nlp.value, dtype=np.float64)
            extra_val = (
                float(nlp_extra.value)
                if hasattr(nlp_extra, "value") and nlp_extra.value is not None
                else float(nlp_extra)
            )
            ub_k = _evaluate_convex_objective(
                w_sub,
                extra_val,
                quad_Q=quad_Q,
                soc_L_T=soc_L_T,
                soc_weight=soc_weight,
                linear_c=linear_c,
            )
            if ub_k < ub:
                ub = ub_k
                best_w = w_sub
                best_bins = b_hat
            _add_cuts_at_point(w_sub)
            if np.linalg.norm(w_mip - w_sub) > 1e-6:
                _add_cuts_at_point(w_mip)
        elif quad_constraint_G is not None and quad_constraint_rhs is not None:
            # Find minimum-variance point for fixed binaries to generate separating cut
            w_feas = cp.Variable(n_assets)
            feas_cons, _, _ = build_linear_core(w_feas, b_hat, False)
            feas_prob = cp.Problem(
                cp.Minimize(cp.quad_form(w_feas, cp.psd_wrap(quad_constraint_G))),
                feas_cons,
            )
            f_status, _ = _solve_problem_with_fallback(
                feas_prob, CONTINUOUS_SOLVER_ORDER
            )
            if (
                f_status in ("OPTIMAL", "OPTIMAL_INACCURATE")
                and w_feas.value is not None
            ):
                _add_cuts_at_point(np.asarray(w_feas.value, dtype=np.float64))
            _add_cuts_at_point(w_mip)
        else:
            _add_cuts_at_point(w_mip)

        _add_nogood_cut(b_hat)

        if best_w is not None and np.isfinite(ub):
            rel_gap = (ub - lb) / (1.0 + abs(ub))
            if rel_gap <= float(spec.oa_tol):
                return CombinatorialSolveResult(
                    weights=best_w,
                    status="OPTIMAL",
                    objective_value=ub,
                    solver_used=f"{last_milp_solver or 'HIGHS'}+{last_nlp_solver or 'CLARABEL'}",
                    backend=f"{backend_prefix}_oa",
                    active_mask=_extract_active_mask(best_w, best_bins, spec),
                    iterations=iters,
                    gap=max(0.0, rel_gap),
                )

    if best_w is not None:
        final_gap: float | None = (
            (ub - lb) / (1.0 + abs(ub)) if np.isfinite(lb) else None
        )
        return CombinatorialSolveResult(
            weights=best_w,
            status=(
                "OPTIMAL_INACCURATE"
                if final_gap is None or final_gap > spec.oa_tol
                else "OPTIMAL"
            ),
            objective_value=ub,
            solver_used=f"{last_milp_solver or 'HIGHS'}+{last_nlp_solver or 'CLARABEL'}",
            backend=f"{backend_prefix}_oa",
            active_mask=_extract_active_mask(best_w, best_bins, spec),
            iterations=iters,
            gap=max(0.0, final_gap) if final_gap is not None else None,
        )

    return CombinatorialSolveResult(
        weights=None,
        status=last_status,
        solver_used=last_milp_solver,
        backend=f"{backend_prefix}_oa",
        iterations=iters,
    )


def solve_dinkelbach_max_sharpe(
    n_assets: int,
    mu_excess: np.ndarray,
    sigma_vals: np.ndarray,
    l2_gamma: float,
    spec: CombinatorialConstraintSpec,
    build_linear_core: LinearCoreBuilder,
    *,
    borrow_rates: np.ndarray | None = None,
) -> CombinatorialSolveResult:
    """Solve combinatorial MAX_SHARPE via Dinkelbach parametric MISOCP iterations."""
    sym_sigma = 0.5 * (sigma_vals + sigma_vals.T)
    if l2_gamma > 0.0:
        sym_sigma = sym_sigma + float(l2_gamma) * np.eye(n_assets, dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(sym_sigma)
    eigvals = np.maximum(eigvals, 0.0)
    L_T = np.sqrt(eigvals)[:, None] * eigvecs.T

    def _borrow_core(
        w_var: cp.Variable,
        fixed_binaries: Mapping[str, np.ndarray] | None,
        relax_binaries: bool,
    ) -> tuple[list[Any], dict[str, cp.Variable], Any]:
        cons, bin_vars, extra = build_linear_core(w_var, fixed_binaries, relax_binaries)
        if borrow_rates is not None:
            s_var = cp.Variable(n_assets, nonneg=True)
            cons.append(s_var >= -w_var)
            extra = extra + (borrow_rates @ s_var)
        return cons, bin_vars, extra

    # Step 0: Find maximum feasible net excess return via MILP
    w0_var = cp.Variable(n_assets)
    c0, bins0, extra0 = _borrow_core(w0_var, None, False)
    p0 = cp.Problem(cp.Maximize(mu_excess @ w0_var - extra0), c0)
    s0, sol0 = solve_milp_problem(p0, spec)
    if s0 not in ("OPTIMAL", "OPTIMAL_INACCURATE") or w0_var.value is None:
        return CombinatorialSolveResult(
            weights=None, status=s0, solver_used=sol0, backend="dinkelbach"
        )

    w_best = np.asarray(w0_var.value, dtype=np.float64)
    b_best = _extract_binary_dict(bins0)
    active_mask_best: np.ndarray | None = _extract_active_mask(w_best, b_best, spec)
    borrow0 = (
        float(borrow_rates @ np.maximum(0.0, -w_best))
        if borrow_rates is not None
        else 0.0
    )
    ret0 = float(mu_excess @ w_best) - borrow0
    if ret0 <= 1e-12:
        return CombinatorialSolveResult(
            weights=np.zeros(n_assets, dtype=np.float64),
            status="ALL_CASH_FALLBACK",
            objective_value=0.0,
            solver_used=sol0,
            backend="dinkelbach",
            iterations=0,
        )

    vol0 = max(float(np.linalg.norm(L_T @ w_best)), 1e-12)
    theta = ret0 / vol0
    used_backend = "dinkelbach_oa"
    solver_used = sol0
    iters = 0

    for t in range(int(spec.dinkelbach_max_iter)):
        iters = t + 1
        sub_res = solve_combinatorial_convex(
            n_assets=n_assets,
            spec=spec,
            build_linear_core=_borrow_core,
            soc_L_T=L_T,
            soc_weight=theta,
            linear_c=-mu_excess,
            backend_prefix="dinkelbach",
        )
        used_backend = sub_res.backend
        if sub_res.solver_used is not None:
            solver_used = sub_res.solver_used

        if sub_res.weights is None:
            break

        w_next = sub_res.weights
        borrow_next = (
            float(borrow_rates @ np.maximum(0.0, -w_next))
            if borrow_rates is not None
            else 0.0
        )
        ret_next = float(mu_excess @ w_next) - borrow_next
        vol_next = float(np.linalg.norm(L_T @ w_next))
        f_val = ret_next - theta * vol_next

        theta_next: float | None = None
        if vol_next > 1e-10:
            theta_next = ret_next / vol_next
            if theta_next > theta:
                w_best = w_next
                active_mask_best = sub_res.active_mask

        if f_val <= float(spec.dinkelbach_tol) * (1.0 + abs(ret_next)):
            if theta_next is not None and theta_next >= theta:
                w_best = w_next
                active_mask_best = sub_res.active_mask
            theta = max(theta, theta_next or theta)
            break

        if theta_next is not None:
            if abs(theta_next - theta) <= float(spec.dinkelbach_tol) * (
                1.0 + abs(theta)
            ):
                theta = max(theta, theta_next)
                break
            theta = max(theta, theta_next)
        else:
            break

    return CombinatorialSolveResult(
        weights=w_best,
        status="OPTIMAL",
        objective_value=theta,
        solver_used=solver_used,
        backend=used_backend,
        active_mask=active_mask_best,
        iterations=iters,
    )
