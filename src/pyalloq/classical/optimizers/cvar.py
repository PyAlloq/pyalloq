from collections.abc import Mapping
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.constraints import CombinatorialConstraintSpec
from pyalloq_core.data import MarketData
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from pyalloq_core.utils import compute_clean_returns

from pyalloq.classical.optimizers._constraints import resolve_weight_bounds
from pyalloq.classical.optimizers._miqp_solver import (
    build_combinatorial_portfolio_constraints,
    clean_combinatorial_weights,
    solve_combinatorial_convex,
    solve_milp_problem,
    tighten_bounds_for_spec,
)


class MeanCVaRAllocator(BaseAllocator):
    """
    Single-period Conditional Value-at-Risk (CVaR / Expected Shortfall) Portfolio Optimizer
    using the Rockafellar & Uryasev (2000) convex linear programming formulation:

        CVaR_alpha(w) = alpha_var + (1 / ((1 - beta) * T)) * sum_{t=1}^T u_t
        subject to: u_t >= -r_t^T w - alpha_var, u_t >= 0.

    Supports:
    - `ObjectiveFunction.MIN_CVAR`: Minimize portfolio CVaR (optionally subject to `target_return`).
    - `ObjectiveFunction.EFFICIENT_RETURN`: Minimize portfolio CVaR subject to `mu^T w >= target_return`.
    - `ObjectiveFunction.MAX_RETURN`: Maximize `mu^T w - risk_aversion * CVaR_beta(w)`.
    - Custom `weight_bounds`, `market_neutral`, `max_leverage`, `max_turnover`, and `l2_gamma`.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        beta: float = 0.95,
        objective: ObjectiveFunction = ObjectiveFunction.MIN_CVAR,
        weight_bounds: tuple[float, float] | dict[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        max_leverage: float | None = None,
        target_return: float | None = None,
        risk_aversion: float | None = None,
        l2_gamma: float = 0.0,
        max_turnover: float | None = None,
        combinatorial_constraints: CombinatorialConstraintSpec | None = None,
    ) -> None:
        super().__init__(tickers or [])
        if not (0.0 < beta < 1.0):
            raise ValueError("`beta` confidence level must be strictly in (0, 1).")
        self.beta = float(beta)
        self.objective = objective
        self.weight_bounds = weight_bounds
        self.market_neutral = market_neutral
        self.max_leverage = max_leverage
        self.target_return = target_return
        self.risk_aversion = risk_aversion
        self.l2_gamma = float(l2_gamma)
        self.max_turnover = max_turnover
        self.combinatorial_constraints = combinatorial_constraints

    def _resolve_bounds(self, assets: list[str]) -> tuple[np.ndarray, np.ndarray]:
        n = len(assets)
        if isinstance(self.weight_bounds, tuple):
            low, high = float(self.weight_bounds[0]), float(self.weight_bounds[1])
            if self.market_neutral and low >= 0.0:
                low = -high
            return np.full(n, low, dtype=float), np.full(n, high, dtype=float)

        lb = np.zeros(n, dtype=float)
        ub = np.ones(n, dtype=float)
        default_low = -1.0 if self.market_neutral else 0.0
        for idx, asset in enumerate(assets):
            b = self.weight_bounds.get(asset, (default_low, 1.0))
            lb[idx] = float(b[0])
            ub[idx] = float(b[1])
        return lb, ub

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        all_assets = (
            list(cov_matrix.columns)
            if cov_matrix is not None
            else list(data.prices.columns)
        )
        if data is not None and len(data.prices) > 0:
            latest_p = data.prices.reindex(columns=all_assets).iloc[-1]
            active_mask = latest_p.notna().to_numpy(dtype=bool) & np.isfinite(
                latest_p.to_numpy(dtype=np.float64)
            )
            if not np.all(active_mask) and np.any(active_mask):
                active_assets = [
                    a for a, is_act in zip(all_assets, active_mask) if is_act
                ]
                sub_cov = (
                    cov_matrix.loc[active_assets, active_assets]
                    if cov_matrix is not None
                    else None
                )
                sub_mu = (
                    expected_returns.reindex(active_assets)
                    if expected_returns is not None
                    else None
                )
                sub_curr = (
                    current_weights.reindex(active_assets)
                    if current_weights is not None
                    else None
                )
                sub_data = MarketData(
                    prices=data.prices.reindex(columns=active_assets),
                    risk_free_rate=data.risk_free_rate,
                    risk_aversion=data.risk_aversion,
                )
                sub_res = self.allocate(
                    data=sub_data,
                    cov_matrix=sub_cov,
                    expected_returns=sub_mu,
                    current_weights=sub_curr,
                    **kwargs,
                )
                return OptimizationResult(
                    name=sub_res.name,
                    weights=sub_res.weights.reindex(all_assets, fill_value=0.0),
                    status=sub_res.status,
                    expected_return=sub_res.expected_return,
                    volatility=sub_res.volatility,
                    sharpe_ratio=sub_res.sharpe_ratio,
                    metadata=sub_res.metadata,
                )

        assets = all_assets
        n_assets = len(assets)
        raw_rets = compute_clean_returns(
            data.prices.reindex(columns=assets),
            warn_missing=True,
            context="MeanCVaRAllocator",
        )
        complete_rets = raw_rets.dropna()
        if len(complete_rets) >= max(2, len(raw_rets) // 2):
            returns_df = complete_rets
        else:
            returns_df = raw_rets.fillna(0.0)
        if len(returns_df) == 0:
            raise ValueError(
                "MarketData must contain at least 2 price rows to compute returns."
            )

        R = returns_df.to_numpy(dtype=float)
        t_obs = len(R)

        comb_spec: CombinatorialConstraintSpec | None = kwargs.get(
            "combinatorial_constraints", self.combinatorial_constraints
        )
        lb, ub = self._resolve_bounds(assets)
        lb, ub = tighten_bounds_for_spec(lb, ub, comb_spec)

        target_ret = kwargs.get("target_return", self.target_return)
        scale_factor = self._resolve_annualization_factor(returns_df)
        mu_series = (
            expected_returns.reindex(assets)
            if expected_returns is not None
            else returns_df.mean() * scale_factor
        )
        mu_vals = np.asarray(mu_series.values, dtype=float)
        tail_denom = max((1.0 - self.beta) * t_obs, 1e-8)

        if comb_spec is not None and comb_spec.is_active_for(
            current_weights is not None
        ):
            return self._allocate_combinatorial(
                data=data,
                cov_matrix=cov_matrix,
                assets=assets,
                R=R,
                t_obs=t_obs,
                tail_denom=tail_denom,
                scale_factor=scale_factor,
                mu_vals=mu_vals,
                lb=lb,
                ub=ub,
                comb_spec=comb_spec,
                current_weights=current_weights,
                target_ret=target_ret,
                returns_df=returns_df,
            )

        w = cp.Variable(n_assets)
        alpha_var = cp.Variable()
        u = cp.Variable(t_obs, nonneg=True)

        cvar_expr = alpha_var + cp.sum(u) / tail_denom

        constraints: list[Any] = [
            w >= lb,
            w <= ub,
            u >= -(R @ w) - alpha_var,
        ]

        if self.market_neutral:
            constraints.append(cp.sum(w) == 0.0)
            lev = self.max_leverage if self.max_leverage is not None else 1.0
            constraints.append(cp.norm1(w) <= float(lev))
        else:
            constraints.append(cp.sum(w) == 1.0)
            if self.max_leverage is not None:
                constraints.append(cp.norm1(w) <= float(self.max_leverage))

        if self.max_turnover is not None and current_weights is not None:
            w_prev = current_weights.reindex(assets).fillna(0.0).to_numpy(dtype=float)
            constraints.append(cp.norm1(w - w_prev) <= float(self.max_turnover))

        if self.objective in (
            ObjectiveFunction.MIN_CVAR,
            ObjectiveFunction.MIN_VOLATILITY,
            ObjectiveFunction.EFFICIENT_RETURN,
        ):
            if (
                self.objective == ObjectiveFunction.EFFICIENT_RETURN
                or target_ret is not None
            ):
                if target_ret is None:
                    raise ValueError(
                        "target_return must be provided for EFFICIENT_RETURN objective."
                    )
                constraints.append(mu_vals @ w >= float(target_ret))

            obj_expr: Any = cvar_expr
            if self.l2_gamma > 0.0:
                obj_expr = obj_expr + self.l2_gamma * cp.sum_squares(w)
            prob = cp.Problem(cp.Minimize(obj_expr), constraints)

        elif self.objective == ObjectiveFunction.MAX_RETURN:
            if self.risk_aversion is not None:
                gamma = float(self.risk_aversion)
            elif isinstance(data.risk_aversion, pd.Series):
                gamma = float(data.risk_aversion.iloc[-1])
            else:
                gamma = float(data.risk_aversion)

            daily_mu = mu_vals / scale_factor
            util_expr: Any = (daily_mu @ w) - gamma * cvar_expr
            if self.l2_gamma > 0.0:
                util_expr = util_expr - self.l2_gamma * cp.sum_squares(w)
            prob = cp.Problem(cp.Maximize(util_expr), constraints)
        else:
            raise NotImplementedError(
                f"Objective {self.objective} is not supported by MeanCVaRAllocator."
            )

        try:
            prob.solve()
        except cp.SolverError:
            prob.solve(solver=cp.SCS)

        if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
            return OptimizationResult(
                name="MeanCVaR",
                weights=pd.Series(0.0, index=assets),
                status=str(prob.status).upper(),
            )

        weights = np.clip(np.asarray(w.value, dtype=float), lb, ub)
        if not self.market_neutral and abs(float(np.sum(weights))) > 1e-12:
            weights = weights / float(np.sum(weights))

        cov_np = (
            np.asarray(
                cov_matrix.reindex(index=assets, columns=assets).values, dtype=float
            )
            if cov_matrix is not None
            else np.asarray(returns_df.cov().values * scale_factor, dtype=float)
        )
        exp_ret = float(mu_vals @ weights)
        vol = float(np.sqrt(max(float(weights.T @ cov_np @ weights), 0.0)))
        realized_losses = -(R @ weights)
        var_val = float(np.quantile(realized_losses, self.beta))
        tail_losses = realized_losses[realized_losses >= var_val]
        cvar_val = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_val

        return OptimizationResult(
            name="MeanCVaR",
            weights=pd.Series(weights, index=assets),
            status="OPTIMAL_CVAR",
            expected_return=exp_ret,
            volatility=vol,
            sharpe_ratio=exp_ret / vol if vol > 1e-12 else 0.0,
            metadata={
                "beta": self.beta,
                "daily_var": var_val,
                "daily_cvar": cvar_val,
                "objective_value": float(prob.value or 0.0),
            },
        )

    def _allocate_combinatorial(
        self,
        *,
        data: MarketData,
        cov_matrix: pd.DataFrame | None,
        assets: list[str],
        R: np.ndarray,
        t_obs: int,
        tail_denom: float,
        scale_factor: float,
        mu_vals: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        comb_spec: CombinatorialConstraintSpec,
        current_weights: pd.Series | None,
        target_ret: float | None,
        returns_df: pd.DataFrame,
    ) -> OptimizationResult:
        n_assets = len(assets)
        w_prev = (
            current_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            if current_weights is not None
            else None
        )

        gamma = 1.0
        daily_mu = mu_vals / scale_factor
        if self.objective == ObjectiveFunction.MAX_RETURN:
            if self.risk_aversion is not None:
                gamma = float(self.risk_aversion)
            elif isinstance(data.risk_aversion, pd.Series):
                gamma = float(data.risk_aversion.iloc[-1])
            else:
                gamma = float(data.risk_aversion)
        elif self.objective not in (
            ObjectiveFunction.MIN_CVAR,
            ObjectiveFunction.MIN_VOLATILITY,
            ObjectiveFunction.EFFICIENT_RETURN,
        ):
            raise NotImplementedError(
                f"Objective {self.objective} is not supported by MeanCVaRAllocator."
            )

        if (
            self.objective == ObjectiveFunction.EFFICIENT_RETURN
            or (
                self.objective != ObjectiveFunction.MAX_RETURN
                and target_ret is not None
            )
        ) and target_ret is None:
            raise ValueError(
                "target_return must be provided for EFFICIENT_RETURN objective."
            )

        def _build_cvar_core(
            w_var: cp.Variable,
            fixed_binaries: Mapping[str, np.ndarray] | None,
            relax_binaries: bool,
        ) -> tuple[list[Any], dict[str, cp.Variable], Any]:
            cons, bin_vars = build_combinatorial_portfolio_constraints(
                w_var,
                assets,
                data,
                lb,
                ub,
                comb_spec,
                market_neutral=self.market_neutral,
                fully_invested=True,
                max_leverage=self.max_leverage,
                max_turnover=self.max_turnover,
                current_weights=current_weights,
                fixed_binaries=fixed_binaries,
                relax_binaries=relax_binaries,
            )
            alpha_var = cp.Variable()
            u = cp.Variable(t_obs, nonneg=True)
            cons.append(u >= -(R @ w_var) - alpha_var)
            cvar_expr = alpha_var + cp.sum(u) / tail_denom

            if self.objective == ObjectiveFunction.MAX_RETURN:
                return cons, bin_vars, gamma * cvar_expr
            if (
                self.objective == ObjectiveFunction.EFFICIENT_RETURN
                or target_ret is not None
            ):
                assert target_ret is not None
                cons.append(mu_vals @ w_var >= float(target_ret))
            return cons, bin_vars, cvar_expr

        quad_Q = 2.0 * self.l2_gamma * np.eye(n_assets) if self.l2_gamma > 0.0 else None
        linear_c = -daily_mu if self.objective == ObjectiveFunction.MAX_RETURN else None
        solve_res = solve_combinatorial_convex(
            n_assets=n_assets,
            spec=comb_spec,
            build_linear_core=_build_cvar_core,
            quad_Q=quad_Q,
            linear_c=linear_c,
            backend_prefix="cvar_mip",
        )

        if (
            solve_res.status not in ("OPTIMAL", "OPTIMAL_INACCURATE")
            or solve_res.weights is None
        ):
            return OptimizationResult(
                name="MeanCVaR",
                weights=pd.Series(0.0, index=assets),
                status=solve_res.status,
                metadata={
                    "backend": solve_res.backend,
                    "solver_used": solve_res.solver_used,
                    "iterations": solve_res.iterations,
                },
            )

        weights = clean_combinatorial_weights(
            solve_res.weights,
            lb,
            ub,
            comb_spec,
            market_neutral=self.market_neutral,
            fully_invested=True,
            active_mask=solve_res.active_mask,
            w_prev=w_prev,
        )
        cov_np = (
            np.asarray(
                cov_matrix.reindex(index=assets, columns=assets).values, dtype=float
            )
            if cov_matrix is not None
            else np.asarray(returns_df.cov().values * scale_factor, dtype=float)
        )
        exp_ret = float(mu_vals @ weights)
        vol = float(np.sqrt(max(float(weights.T @ cov_np @ weights), 0.0)))
        realized_losses = -(R @ weights)
        var_val = float(np.quantile(realized_losses, self.beta))
        tail_losses = realized_losses[realized_losses >= var_val]
        cvar_val = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_val
        obj_sign = -1.0 if self.objective == ObjectiveFunction.MAX_RETURN else 1.0
        obj_val = (
            obj_sign * float(solve_res.objective_value)
            if solve_res.objective_value is not None
            else 0.0
        )

        return OptimizationResult(
            name="MeanCVaR",
            weights=pd.Series(weights, index=assets),
            status="OPTIMAL_CVAR",
            expected_return=exp_ret,
            volatility=vol,
            sharpe_ratio=exp_ret / vol if vol > 1e-12 else 0.0,
            metadata={
                "beta": self.beta,
                "daily_var": var_val,
                "daily_cvar": cvar_val,
                "objective_value": obj_val,
                "backend": solve_res.backend,
                "solver_used": solve_res.solver_used,
                "iterations": solve_res.iterations,
            },
        )


class CDaRAllocator(BaseAllocator):
    """
    Single-period Conditional Drawdown-at-Risk (CDaR) Portfolio Optimizer
    (Chekhlov, Uryasev & Zabarankin, 2005).
    Minimizes the tail expectation of uncompounded cumulative portfolio drawdowns over the sample path.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        beta: float = 0.95,
        weight_bounds: tuple[float, float] | dict[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        target_return: float | None = None,
        combinatorial_constraints: CombinatorialConstraintSpec | None = None,
    ) -> None:
        super().__init__(tickers or [])
        if not (0.0 < beta < 1.0):
            raise ValueError("`beta` confidence level must be strictly in (0, 1).")
        self.beta = float(beta)
        self.weight_bounds = weight_bounds
        self.target_return = target_return
        self.combinatorial_constraints = combinatorial_constraints

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        all_assets = (
            list(cov_matrix.columns)
            if cov_matrix is not None
            else list(data.prices.columns)
        )
        if data is not None and len(data.prices) > 0:
            latest_p = data.prices.reindex(columns=all_assets).iloc[-1]
            active_mask = latest_p.notna().to_numpy(dtype=bool) & np.isfinite(
                latest_p.to_numpy(dtype=np.float64)
            )
            if not np.all(active_mask) and np.any(active_mask):
                active_assets = [
                    a for a, is_act in zip(all_assets, active_mask) if is_act
                ]
                sub_cov = (
                    cov_matrix.loc[active_assets, active_assets]
                    if cov_matrix is not None
                    else None
                )
                sub_mu = (
                    expected_returns.reindex(active_assets)
                    if expected_returns is not None
                    else None
                )
                sub_curr = (
                    current_weights.reindex(active_assets)
                    if current_weights is not None
                    else None
                )
                sub_data = MarketData(
                    prices=data.prices.reindex(columns=active_assets),
                    risk_free_rate=data.risk_free_rate,
                    risk_aversion=data.risk_aversion,
                )
                sub_res = self.allocate(
                    data=sub_data,
                    cov_matrix=sub_cov,
                    expected_returns=sub_mu,
                    current_weights=sub_curr,
                    **kwargs,
                )
                return OptimizationResult(
                    name=sub_res.name,
                    weights=sub_res.weights.reindex(all_assets, fill_value=0.0),
                    status=sub_res.status,
                    expected_return=sub_res.expected_return,
                    volatility=sub_res.volatility,
                    sharpe_ratio=sub_res.sharpe_ratio,
                    metadata=sub_res.metadata,
                )

        assets = all_assets
        n_assets = len(assets)
        raw_rets = compute_clean_returns(
            data.prices.reindex(columns=assets),
            warn_missing=True,
            context="CDaRAllocator",
        )
        complete_rets = raw_rets.dropna()
        if len(complete_rets) >= max(2, len(raw_rets) // 2):
            returns_df = complete_rets
        else:
            returns_df = raw_rets.fillna(0.0)
        if len(returns_df) == 0:
            raise ValueError(
                "MarketData must contain at least 2 valid price rows to compute returns."
            )
        R = returns_df.to_numpy(dtype=float)
        t_obs = len(R)

        cum_R = np.cumsum(R, axis=0)
        comb_spec: CombinatorialConstraintSpec | None = kwargs.get(
            "combinatorial_constraints", self.combinatorial_constraints
        )
        lb, ub = resolve_weight_bounds(assets, weight_bounds=self.weight_bounds)
        lb, ub = tighten_bounds_for_spec(lb, ub, comb_spec)

        w = cp.Variable(n_assets)
        peak = cp.Variable(t_obs)
        dd = cp.Variable(t_obs, nonneg=True)
        alpha_var = cp.Variable()
        u = cp.Variable(t_obs, nonneg=True)

        cum_port = cum_R @ w
        is_comb = comb_spec is not None and comb_spec.is_active_for(
            current_weights is not None
        )
        active_bins: dict[str, cp.Variable] = {}
        if is_comb:
            assert comb_spec is not None
            constraints, active_bins = build_combinatorial_portfolio_constraints(
                w,
                assets,
                data,
                lb,
                ub,
                comb_spec,
                fully_invested=True,
                current_weights=current_weights,
            )
        else:
            constraints = [
                cp.sum(w) == 1.0,
                w >= lb,
                w <= ub,
            ]

        constraints.extend(
            [
                peak >= cum_port,
                peak[0] >= 0.0,
                dd >= peak - cum_port,
                u >= dd - alpha_var,
            ]
        )
        if t_obs > 1:
            constraints.append(peak[1:] >= peak[:-1])

        target_ret = kwargs.get("target_return", self.target_return)
        scale_factor = self._resolve_annualization_factor(returns_df)
        mu_series = (
            expected_returns.reindex(assets)
            if expected_returns is not None
            else returns_df.mean() * scale_factor
        )
        mu_vals = np.asarray(mu_series.values, dtype=float)
        if target_ret is not None:
            constraints.append(mu_vals @ w >= float(target_ret))

        tail_denom = max((1.0 - self.beta) * t_obs, 1e-8)
        cdar_expr = alpha_var + cp.sum(u) / tail_denom
        prob = cp.Problem(cp.Minimize(cdar_expr), constraints)

        solver_used: str | None = None
        if is_comb:
            assert comb_spec is not None
            status_str, solver_used = solve_milp_problem(prob, comb_spec)
            ok = status_str in ("OPTIMAL", "OPTIMAL_INACCURATE")
        else:
            try:
                prob.solve()
            except cp.SolverError:
                prob.solve(solver=cp.SCS)
            status_str = str(prob.status).upper()
            ok = status_str in ("OPTIMAL", "OPTIMAL_INACCURATE")

        if not ok or w.value is None:
            return OptimizationResult(
                name="CDaR",
                weights=pd.Series(0.0, index=assets),
                status=status_str,
                metadata={"solver_used": solver_used} if is_comb else {},
            )

        if is_comb:
            assert comb_spec is not None
            from pyalloq.classical.optimizers._miqp_solver import (
                _extract_active_mask,
                _extract_binary_dict,
            )

            w_raw = np.asarray(w.value, dtype=float)
            b_hat = _extract_binary_dict(active_bins)
            w_prev = (
                current_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
                if current_weights is not None
                else None
            )
            weights = clean_combinatorial_weights(
                w_raw,
                lb,
                ub,
                comb_spec,
                market_neutral=False,
                fully_invested=True,
                active_mask=_extract_active_mask(w_raw, b_hat, comb_spec),
                w_prev=w_prev,
            )
        else:
            weights = np.clip(np.asarray(w.value, dtype=float), lb, ub)
            if abs(float(np.sum(weights))) > 1e-12:
                weights = weights / float(np.sum(weights))

        cov_np = (
            np.asarray(
                cov_matrix.reindex(index=assets, columns=assets).values, dtype=float
            )
            if cov_matrix is not None
            else np.asarray(returns_df.cov().values * scale_factor, dtype=float)
        )
        exp_ret = float(mu_vals @ weights)
        vol = float(np.sqrt(max(float(weights.T @ cov_np @ weights), 0.0)))

        meta: dict[str, Any] = {
            "beta": self.beta,
            "cdar": float(prob.value or 0.0),
        }
        if is_comb:
            meta["backend"] = "cdar_milp"
            meta["solver_used"] = solver_used

        return OptimizationResult(
            name="CDaR",
            weights=pd.Series(weights, index=assets),
            status="OPTIMAL_CDAR",
            expected_return=exp_ret,
            volatility=vol,
            sharpe_ratio=exp_ret / vol if vol > 1e-12 else 0.0,
            metadata=meta,
        )
