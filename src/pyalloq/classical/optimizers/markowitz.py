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

from pyalloq.classical.optimizers._miqp_solver import (
    build_combinatorial_portfolio_constraints,
    clean_combinatorial_weights,
    solve_combinatorial_convex,
    solve_dinkelbach_max_sharpe,
    solve_milp_problem,
    tighten_bounds_for_spec,
)


class MarkowitzAllocator(BaseAllocator):
    """
    Single-period Mean-Variance (Markowitz) Portfolio Optimizer with institutional
    constraint support:
    - Objectives: `MAX_SHARPE`, `MIN_VOLATILITY`, `MAX_RETURN` (quadratic utility),
      `EFFICIENT_RETURN` (min variance for target return), `EFFICIENT_RISK` (max return for target vol).
    - Constraints: custom per-asset or global `weight_bounds`, `market_neutral` (dollar-neutral),
      gross `max_leverage`, single-period `max_turnover`, `sector_lower`/`sector_upper` group bounds,
      and L2 diversification regularization (`l2_gamma`).
    - All-cash fallback: for long-only `MAX_SHARPE` (non-`market_neutral`), when every expected
      return is at or below the risk-free rate, returns all-zero asset weights with
      `status="ALL_CASH_FALLBACK"` representing 100% cash.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        objective: ObjectiveFunction = ObjectiveFunction.MAX_SHARPE,
        weight_bounds: tuple[float, float] | dict[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        max_leverage: float | None = None,
        target_return: float | None = None,
        target_volatility: float | None = None,
        l2_gamma: float = 0.0,
        max_turnover: float | None = None,
        sector_mapper: dict[str, str] | pd.Series | None = None,
        sector_lower: dict[str, float] | None = None,
        sector_upper: dict[str, float] | None = None,
        combinatorial_constraints: CombinatorialConstraintSpec | None = None,
        borrow_rates: Mapping[str, float] | pd.Series | float | None = None,
        borrow_rate_feature_key: str | None = None,
    ) -> None:
        super().__init__(tickers or [])
        self.objective = objective
        self.weight_bounds = weight_bounds
        self.market_neutral = market_neutral
        self.max_leverage = max_leverage
        self.target_return = target_return
        self.target_volatility = target_volatility
        self.l2_gamma = float(l2_gamma)
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper
        self.combinatorial_constraints = combinatorial_constraints
        self.borrow_rates = borrow_rates
        self.borrow_rate_feature_key = borrow_rate_feature_key

    def _resolve_borrow_rates(
        self,
        assets: list[str],
        data: MarketData | None,
        override: Any = None,
    ) -> np.ndarray | None:
        def _to_vec(src: Any, base: np.ndarray) -> np.ndarray:
            if src is None:
                return base
            if isinstance(src, (int, float, np.number)):
                val = float(src)
                if not np.isfinite(val) or val < 0.0:
                    raise ValueError("borrow_rates must be finite and >= 0.")
                return np.full(len(assets), val, dtype=np.float64)
            if isinstance(src, pd.Series):
                aligned = src.reindex(assets).to_numpy(dtype=np.float64)
                if np.any(np.isnan(aligned)):
                    aligned = np.where(np.isnan(aligned), base, aligned)
                if np.any(~np.isfinite(aligned)) or np.any(aligned < 0.0):
                    raise ValueError("borrow_rates must contain finite values >= 0.")
                return aligned
            if isinstance(src, Mapping):
                out = base.copy()
                for idx, asset in enumerate(assets):
                    if asset in src:
                        val = float(src[asset])
                        if not np.isfinite(val) or val < 0.0:
                            raise ValueError(
                                f"borrow_rates[{asset!r}] must be finite and >= 0."
                            )
                        out[idx] = val
                return out
            arr = np.asarray(src, dtype=np.float64)
            if arr.shape != (len(assets),):
                raise ValueError("borrow_rates array length must match asset count.")
            if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
                raise ValueError("borrow_rates must be finite and >= 0.")
            return arr

        vec = np.zeros(len(assets), dtype=np.float64)
        vec = _to_vec(self.borrow_rates, vec)
        if (
            self.borrow_rate_feature_key is not None
            and data is not None
            and data.features
            and self.borrow_rate_feature_key in data.features
        ):
            feat_df = data.features[self.borrow_rate_feature_key]
            if isinstance(feat_df, pd.DataFrame) and not feat_df.empty:
                vec = _to_vec(feat_df.iloc[-1], vec)
            elif isinstance(feat_df, pd.Series) and not feat_df.empty:
                vec = _to_vec(feat_df, vec)
        if override is not None:
            vec = _to_vec(override, vec)
        if float(np.max(vec)) <= 1e-12:
            return None
        return vec

    def _resolve_bounds(
        self,
        assets: list[str],
        comb_spec: CombinatorialConstraintSpec | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(assets)
        if isinstance(self.weight_bounds, tuple):
            low, high = float(self.weight_bounds[0]), float(self.weight_bounds[1])
            if self.market_neutral and low >= 0.0:
                low = -high
            lb = np.full(n, low, dtype=float)
            ub = np.full(n, high, dtype=float)
            return tighten_bounds_for_spec(lb, ub, comb_spec)

        lb = np.zeros(n, dtype=float)
        ub = np.ones(n, dtype=float)
        default_low = -1.0 if self.market_neutral else 0.0
        for idx, asset in enumerate(assets):
            b = self.weight_bounds.get(asset, (default_low, 1.0))
            lb[idx] = float(b[0])
            ub[idx] = float(b[1])
        return tighten_bounds_for_spec(lb, ub, comb_spec)

    def _resolve_sector_constraints(
        self,
        w_var: Any,
        assets: list[str],
        data: MarketData,
        scale_var: Any | None = None,
    ) -> list[Any]:
        if not self.sector_lower and not self.sector_upper:
            return []

        mapper: pd.Series | None = None
        if isinstance(self.sector_mapper, pd.Series):
            mapper = self.sector_mapper.reindex(assets)
        elif isinstance(self.sector_mapper, dict):
            mapper = pd.Series(self.sector_mapper).reindex(assets)
        elif (
            data.cross_sectional is not None
            and "sector" in data.cross_sectional.columns
        ):
            mapper = data.cross_sectional["sector"].reindex(assets)

        if mapper is None:
            return []

        constraints: list[Any] = []
        rhs_scale = 1.0 if scale_var is None else scale_var

        if self.sector_lower:
            for sector, min_w in self.sector_lower.items():
                mask = (mapper == sector).to_numpy(dtype=bool)
                if np.any(mask):
                    constraints.append(cp.sum(w_var[mask]) >= float(min_w) * rhs_scale)

        if self.sector_upper:
            for sector, max_w in self.sector_upper.items():
                mask = (mapper == sector).to_numpy(dtype=bool)
                if np.any(mask):
                    constraints.append(cp.sum(w_var[mask]) <= float(max_w) * rhs_scale)

        return constraints

    def _build_standard_constraints(
        self,
        w: Any,
        assets: list[str],
        data: MarketData,
        current_weights: pd.Series | None = None,
    ) -> list[Any]:
        lb, ub = self._resolve_bounds(assets)
        constraints: list[Any] = [w >= lb, w <= ub]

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

        constraints.extend(self._resolve_sector_constraints(w, assets, data))
        return constraints

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if cov_matrix is None:
            if data is None or data.prices is None or data.prices.empty:
                raise ValueError(
                    "MarkowitzAllocator requires cov_matrix or valid MarketData prices."
                )
            prep_mu, cov_matrix = self._prepare_inputs(
                data.prices,
                expected_returns=expected_returns,
                cov_matrix=None,
            )
            if expected_returns is None:
                expected_returns = prep_mu
        all_assets = list(cov_matrix.columns)
        diag_vals = np.diag(np.asarray(cov_matrix.values, dtype=np.float64))
        not_sentinel = (diag_vals > 0.0) & (diag_vals < 1e4)
        tradable_attr = cov_matrix.attrs.get("tradability_mask")
        if tradable_attr is not None:
            active_mask = np.asarray(tradable_attr, dtype=bool) & not_sentinel
        elif data is not None and len(data.prices) > 0:
            latest_p = data.prices.reindex(columns=all_assets).iloc[-1]
            active_mask = (
                latest_p.notna().to_numpy(dtype=bool)
                & np.isfinite(latest_p.to_numpy(dtype=np.float64))
                & not_sentinel
            )
        else:
            active_mask = not_sentinel

        if not np.all(active_mask) and np.any(active_mask):
            active_assets = [a for a, is_act in zip(all_assets, active_mask) if is_act]
            sub_cov = cov_matrix.loc[active_assets, active_assets].copy()
            sub_cov.attrs["tradability_mask"] = [True] * len(active_assets)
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
            sub_res = self.allocate(
                data=data,
                cov_matrix=sub_cov,
                expected_returns=sub_mu,
                current_weights=sub_curr,
                **kwargs,
            )
            full_w = sub_res.weights.reindex(all_assets, fill_value=0.0)
            return OptimizationResult(
                name=sub_res.name,
                weights=full_w,
                status=sub_res.status,
                expected_return=sub_res.expected_return,
                volatility=sub_res.volatility,
                sharpe_ratio=sub_res.sharpe_ratio,
                metadata=sub_res.metadata,
            )

        assets = all_assets
        n_assets = len(assets)

        sigma_vals_np = np.asarray(cov_matrix.values, dtype=float)
        sigma_vals_np = 0.5 * (sigma_vals_np + sigma_vals_np.T)
        Sigma_vals = cp.psd_wrap(sigma_vals_np)

        if isinstance(data.risk_free_rate, pd.Series):
            rf = float(data.risk_free_rate.iloc[-1])
        else:
            rf = float(data.risk_free_rate)

        target_ret = kwargs.get("target_return", self.target_return)
        target_vol = kwargs.get("target_volatility", self.target_volatility)
        comb_spec: CombinatorialConstraintSpec | None = kwargs.get(
            "combinatorial_constraints", self.combinatorial_constraints
        )
        borrow_vec = self._resolve_borrow_rates(
            assets, data, override=kwargs.get("borrow_rates")
        )

        lb, ub = self._resolve_bounds(assets, comb_spec=comb_spec)
        if comb_spec is not None and comb_spec.is_active_for(
            current_weights is not None
        ):
            return self._allocate_combinatorial(
                data=data,
                cov_matrix=cov_matrix,
                assets=assets,
                sigma_vals_np=sigma_vals_np,
                expected_returns=expected_returns,
                rf=rf,
                lb=lb,
                ub=ub,
                comb_spec=comb_spec,
                current_weights=current_weights,
                target_ret=target_ret,
                target_vol=target_vol,
                borrow_vec=borrow_vec,
            )

        has_custom_sharpe_constraints = (
            self.market_neutral
            or self.max_leverage is not None
            or (self.max_turnover is not None and current_weights is not None)
            or self.l2_gamma > 0.0
            or borrow_vec is not None
            or np.any(lb != 0.0)
            or np.any(ub != 1.0)
            or bool(self.sector_lower)
            or bool(self.sector_upper)
        )

        weights: np.ndarray | None = None
        prob: cp.Problem

        if self.objective in (
            ObjectiveFunction.MIN_VOLATILITY,
            ObjectiveFunction.EFFICIENT_RETURN,
        ):
            w = cp.Variable(n_assets)
            constraints = self._build_standard_constraints(
                w, assets, data, current_weights=current_weights
            )
            if (
                self.objective == ObjectiveFunction.EFFICIENT_RETURN
                or target_ret is not None
            ):
                if expected_returns is None:
                    raise ValueError(
                        "expected_returns must be provided when using EFFICIENT_RETURN or target_return."
                    )
                if target_ret is None:
                    raise ValueError(
                        "target_return must be provided for EFFICIENT_RETURN objective."
                    )
                mu_vals = np.asarray(
                    expected_returns.reindex(assets).values, dtype=float
                )
                if borrow_vec is not None:
                    s_var = cp.Variable(n_assets, nonneg=True)
                    constraints.append(s_var >= -w)
                    constraints.append(
                        mu_vals @ w - borrow_vec @ s_var >= float(target_ret)
                    )
                else:
                    constraints.append(mu_vals @ w >= float(target_ret))

            obj_expr: Any = cp.quad_form(w, Sigma_vals)
            if self.l2_gamma > 0.0:
                obj_expr = obj_expr + self.l2_gamma * cp.sum_squares(w)

            prob = cp.Problem(cp.Minimize(obj_expr), constraints)
            try:
                prob.solve()
            except cp.SolverError:
                prob.solve(solver=cp.SCS)
            weights = np.asarray(w.value, dtype=float) if w.value is not None else None

        elif self.objective == ObjectiveFunction.EFFICIENT_RISK:
            if expected_returns is None:
                raise ValueError(
                    "expected_returns need to be provided for EFFICIENT_RISK objective."
                )
            if target_vol is None:
                raise ValueError(
                    "target_volatility must be provided for EFFICIENT_RISK objective."
                )
            mu_vals = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            w = cp.Variable(n_assets)
            constraints = self._build_standard_constraints(
                w, assets, data, current_weights=current_weights
            )
            constraints.append(cp.quad_form(w, Sigma_vals) <= float(target_vol) ** 2)
            obj_expr = mu_vals @ w
            if borrow_vec is not None:
                s_var = cp.Variable(n_assets, nonneg=True)
                constraints.append(s_var >= -w)
                obj_expr = obj_expr - borrow_vec @ s_var
            if self.l2_gamma > 0.0:
                obj_expr = obj_expr - self.l2_gamma * cp.sum_squares(w)

            prob = cp.Problem(cp.Maximize(obj_expr), constraints)
            try:
                prob.solve()
            except cp.SolverError:
                prob.solve(solver=cp.SCS)
            weights = np.asarray(w.value, dtype=float) if w.value is not None else None

        elif self.objective == ObjectiveFunction.MAX_SHARPE:
            if expected_returns is None:
                raise ValueError(
                    "expected_returns need to be provided for using MAX_SHARPE objective."
                )
            mu_vals = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            mu_excess = mu_vals - (0.0 if self.market_neutral else rf)

            if np.all(mu_excess <= 0) and not self.market_neutral and np.all(lb >= 0):
                return OptimizationResult(
                    name=f"Markowitz_{self.objective.name}",
                    weights=pd.Series(0.0, index=cov_matrix.index),
                    status="ALL_CASH_FALLBACK",
                    expected_return=rf,
                    volatility=0.0,
                    sharpe_ratio=0.0,
                    metadata={
                        "fallback_reason": "all_expected_returns_below_risk_free_rate",
                        "risk_free_rate": rf,
                    },
                )

            if not has_custom_sharpe_constraints:
                mu_scale = float(np.max(mu_excess))
                mu_scaled = mu_excess / mu_scale
                y = cp.Variable(n_assets)
                prob = cp.Problem(
                    cp.Minimize(cp.quad_form(y, Sigma_vals)),
                    [mu_scaled @ y == 1.0, y >= 0],
                )
                try:
                    prob.solve()
                except cp.SolverError:
                    prob.solve(solver=cp.SCS)
                if (
                    prob.status not in ("optimal", "optimal_inaccurate")
                    or y.value is None
                ):
                    for fallback_solver in (cp.CLARABEL, cp.SCS):
                        try:
                            prob.solve(solver=fallback_solver)
                        except cp.SolverError:
                            continue
                        if (
                            prob.status in ("optimal", "optimal_inaccurate")
                            and y.value is not None
                        ):
                            break
                if y.value is not None and abs(float(np.sum(y.value))) > 1e-12:
                    weights = np.asarray(y.value, dtype=float) / float(np.sum(y.value))
            else:
                mu_scale = float(np.max(np.abs(mu_excess)))
                if mu_scale <= 1e-12:
                    return OptimizationResult(
                        name=f"Markowitz_{self.objective.name}",
                        weights=pd.Series(0.0, index=cov_matrix.index),
                        status="ALL_CASH_FALLBACK",
                        expected_return=rf,
                        volatility=0.0,
                        sharpe_ratio=0.0,
                        metadata={
                            "fallback_reason": "all_expected_returns_below_risk_free_rate",
                            "risk_free_rate": rf,
                        },
                    )
                mu_scaled = mu_excess / mu_scale
                borrow_scaled = (
                    borrow_vec / mu_scale if borrow_vec is not None else None
                )
                # General homogenized Cornuejols-Tutuncu transformation with auxiliary scale kappa >= 0
                y = cp.Variable(n_assets)
                kappa = cp.Variable(nonneg=True)
                homog_constraints: list[Any] = [
                    y >= lb * kappa,
                    y <= ub * kappa,
                ]
                if borrow_scaled is not None:
                    s_y = cp.Variable(n_assets, nonneg=True)
                    homog_constraints.append(s_y >= -y)
                    homog_constraints.append(mu_scaled @ y - borrow_scaled @ s_y >= 1.0)
                else:
                    homog_constraints.append(mu_scaled @ y == 1.0)
                if self.market_neutral:
                    homog_constraints.append(cp.sum(y) == 0.0)
                    lev = self.max_leverage if self.max_leverage is not None else 1.0
                    homog_constraints.append(cp.norm1(y) <= float(lev) * kappa)
                else:
                    homog_constraints.append(cp.sum(y) == kappa)
                    if self.max_leverage is not None:
                        homog_constraints.append(
                            cp.norm1(y) <= float(self.max_leverage) * kappa
                        )

                if self.max_turnover is not None and current_weights is not None:
                    w_prev = (
                        current_weights.reindex(assets)
                        .fillna(0.0)
                        .to_numpy(dtype=float)
                    )
                    homog_constraints.append(
                        cp.norm1(y - w_prev * kappa) <= float(self.max_turnover) * kappa
                    )

                homog_constraints.extend(
                    self._resolve_sector_constraints(y, assets, data, scale_var=kappa)
                )

                obj_homog: Any = cp.quad_form(y, Sigma_vals)
                if self.l2_gamma > 0.0:
                    obj_homog = obj_homog + self.l2_gamma * cp.sum_squares(y)

                prob = cp.Problem(cp.Minimize(obj_homog), homog_constraints)
                try:
                    prob.solve()
                except cp.SolverError:
                    prob.solve(solver=cp.SCS)
                if (
                    prob.status
                    not in (
                        "optimal",
                        "optimal_inaccurate",
                        "infeasible",
                        "infeasible_inaccurate",
                    )
                    or y.value is None
                    or kappa.value is None
                ):
                    for fallback_solver in (cp.CLARABEL, cp.SCS):
                        try:
                            prob.solve(solver=fallback_solver)
                        except cp.SolverError:
                            continue
                        if (
                            prob.status
                            in (
                                "optimal",
                                "optimal_inaccurate",
                                "infeasible",
                                "infeasible_inaccurate",
                            )
                            and y.value is not None
                            and kappa.value is not None
                        ):
                            break
                if (
                    y.value is not None
                    and kappa.value is not None
                    and float(kappa.value) > 1e-12
                ):
                    weights = np.asarray(y.value, dtype=float) / float(kappa.value)

        elif self.objective == ObjectiveFunction.MAX_RETURN:
            if expected_returns is None:
                raise ValueError(
                    "expected_returns need to be provided for using MAX_RETURN objective."
                )
            mu_vals = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            w = cp.Variable(n_assets)
            if isinstance(data.risk_aversion, pd.Series):
                risk_aversion = float(data.risk_aversion.iloc[-1])
            else:
                risk_aversion = float(data.risk_aversion)

            constraints = self._build_standard_constraints(
                w, assets, data, current_weights=current_weights
            )
            utility: Any = (mu_vals @ w) - risk_aversion * cp.quad_form(w, Sigma_vals)
            if borrow_vec is not None:
                s_var = cp.Variable(n_assets, nonneg=True)
                constraints.append(s_var >= -w)
                utility = utility - borrow_vec @ s_var
            if self.l2_gamma > 0.0:
                utility = utility - self.l2_gamma * cp.sum_squares(w)

            prob = cp.Problem(cp.Maximize(utility), constraints)
            try:
                prob.solve()
            except cp.SolverError:
                prob.solve(solver=cp.SCS)
            weights = np.asarray(w.value, dtype=float) if w.value is not None else None

        else:
            raise NotImplementedError(
                f"Objective: {self.objective} is not implemented."
            )

        if prob.status not in ["optimal", "optimal_inaccurate"] or weights is None:
            fallback_idx = self.tickers if self.tickers else assets
            return OptimizationResult(
                weights=pd.Series(0.0, index=fallback_idx),
                status=str(prob.status).upper(),
            )

        weights = np.clip(weights, lb, ub)
        if not self.market_neutral and abs(float(np.sum(weights))) > 1e-12:
            weights = weights / float(np.sum(weights))

        vol = float(np.sqrt(max(float(weights.T @ sigma_vals_np @ weights), 0.0)))
        borrow_drag = (
            float(borrow_vec @ np.maximum(0.0, -weights))
            if borrow_vec is not None
            else 0.0
        )
        gross_exp_ret: float | None = None
        exp_ret: float | None = None
        sharpe: float | None = None
        if expected_returns is not None:
            mu_arr = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            gross_exp_ret = float(mu_arr @ weights)
            exp_ret = gross_exp_ret - borrow_drag
            sharpe = (
                (exp_ret - (0.0 if self.market_neutral else rf)) / vol
                if vol > 1e-12
                else 0.0
            )

        meta: dict[str, Any] = {
            "objective_value": prob.value,
            "solver_used": prob.solver_stats.solver_name
            if hasattr(prob, "solver_stats") and prob.solver_stats is not None
            else None,
        }
        if borrow_vec is not None:
            meta["annualized_borrow_drag"] = borrow_drag
            meta["gross_expected_return"] = gross_exp_ret

        return OptimizationResult(
            name=f"Markowitz_{self.objective.name}",
            weights=pd.Series(weights, index=cov_matrix.index),
            status=str(prob.status).upper(),
            expected_return=exp_ret,
            volatility=vol,
            sharpe_ratio=sharpe,
            metadata=meta,
        )

    def efficient_frontier(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame,
        expected_returns: pd.Series,
        n_points: int = 20,
    ) -> list[OptimizationResult]:
        """
        Traces out `n_points` portfolios along the Mean-Variance Efficient Frontier
        between the Minimum Volatility portfolio return and the maximum feasible return.
        """
        if n_points < 2:
            raise ValueError("n_points must be >= 2.")

        assets = list(cov_matrix.columns)
        mu_vals = np.asarray(expected_returns.reindex(assets).values, dtype=float)

        min_vol_alloc = MarkowitzAllocator(
            tickers=assets,
            objective=ObjectiveFunction.MIN_VOLATILITY,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
            max_leverage=self.max_leverage,
            l2_gamma=self.l2_gamma,
            sector_mapper=self.sector_mapper,
            sector_lower=self.sector_lower,
            sector_upper=self.sector_upper,
            combinatorial_constraints=self.combinatorial_constraints,
            borrow_rates=self.borrow_rates,
            borrow_rate_feature_key=self.borrow_rate_feature_key,
        )
        res_min = min_vol_alloc.allocate(
            data, cov_matrix=cov_matrix, expected_returns=expected_returns
        )
        min_ret = (
            float(res_min.expected_return)
            if res_min.expected_return is not None
            else float(np.min(mu_vals))
        )

        borrow_ef = self._resolve_borrow_rates(assets, data)
        lb_ef, ub_ef = self._resolve_bounds(
            assets, comb_spec=self.combinatorial_constraints
        )
        w_max = cp.Variable(len(assets))
        if (
            self.combinatorial_constraints is not None
            and self.combinatorial_constraints.has_active_position_binaries
        ):
            c_max, _ = build_combinatorial_portfolio_constraints(
                w_max,
                assets,
                data,
                lb_ef,
                ub_ef,
                self.combinatorial_constraints,
                market_neutral=self.market_neutral,
                fully_invested=True,
                max_leverage=self.max_leverage,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
            )
            max_obj_expr: Any = mu_vals @ w_max
            if borrow_ef is not None:
                s_max = cp.Variable(len(assets), nonneg=True)
                c_max.append(s_max >= -w_max)
                max_obj_expr = max_obj_expr - (borrow_ef @ s_max)
            prob_max = cp.Problem(cp.Maximize(max_obj_expr), c_max)
            max_status, _ = solve_milp_problem(prob_max, self.combinatorial_constraints)
            max_ret = (
                float(prob_max.value)
                if max_status in ("OPTIMAL", "OPTIMAL_INACCURATE")
                and prob_max.value is not None
                else float(np.max(mu_vals))
            )
        else:
            c_max = self._build_standard_constraints(w_max, assets, data)
            max_obj_expr = mu_vals @ w_max
            if borrow_ef is not None:
                s_max = cp.Variable(len(assets), nonneg=True)
                c_max.append(s_max >= -w_max)
                max_obj_expr = max_obj_expr - (borrow_ef @ s_max)
            prob_max = cp.Problem(cp.Maximize(max_obj_expr), c_max)
            try:
                prob_max.solve()
            except cp.SolverError:
                prob_max.solve(solver=cp.SCS)
            max_ret = (
                float(prob_max.value)
                if prob_max.status in ("optimal", "optimal_inaccurate")
                and prob_max.value is not None
                else float(np.max(mu_vals))
            )

        target_grid = np.linspace(min_ret, max_ret - 1e-6, n_points)
        frontier: list[OptimizationResult] = []
        for tr in target_grid:
            ef_alloc = MarkowitzAllocator(
                tickers=assets,
                objective=ObjectiveFunction.EFFICIENT_RETURN,
                weight_bounds=self.weight_bounds,
                market_neutral=self.market_neutral,
                max_leverage=self.max_leverage,
                target_return=float(tr),
                l2_gamma=self.l2_gamma,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
                combinatorial_constraints=self.combinatorial_constraints,
                borrow_rates=self.borrow_rates,
                borrow_rate_feature_key=self.borrow_rate_feature_key,
            )
            res = ef_alloc.allocate(
                data, cov_matrix=cov_matrix, expected_returns=expected_returns
            )
            if "OPTIMAL" in res.status:
                frontier.append(res)
        return frontier

    def _allocate_combinatorial(
        self,
        *,
        data: MarketData,
        cov_matrix: pd.DataFrame,
        assets: list[str],
        sigma_vals_np: np.ndarray,
        expected_returns: pd.Series | None,
        rf: float,
        lb: np.ndarray,
        ub: np.ndarray,
        comb_spec: CombinatorialConstraintSpec,
        current_weights: pd.Series | None,
        target_ret: float | None,
        target_vol: float | None,
        borrow_vec: np.ndarray | None = None,
    ) -> OptimizationResult:
        n_assets = len(assets)
        w_prev = (
            current_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            if current_weights is not None
            else None
        )

        def _base_core(
            w_var: cp.Variable,
            fixed_binaries: Mapping[str, np.ndarray] | None,
            relax_binaries: bool,
        ) -> tuple[list[Any], dict[str, cp.Variable], float]:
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
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
                fixed_binaries=fixed_binaries,
                relax_binaries=relax_binaries,
            )
            return cons, bin_vars, 0.0

        def _base_core_with_borrow(
            w_var: cp.Variable,
            fixed_binaries: Mapping[str, np.ndarray] | None,
            relax_binaries: bool,
        ) -> tuple[list[Any], dict[str, cp.Variable], Any]:
            cons, bin_vars, extra = _base_core(w_var, fixed_binaries, relax_binaries)
            if borrow_vec is not None:
                s_var = cp.Variable(n_assets, nonneg=True)
                cons.append(s_var >= -w_var)
                return cons, bin_vars, extra + (borrow_vec @ s_var)
            return cons, bin_vars, extra

        obj_sign = 1.0
        if self.objective in (
            ObjectiveFunction.MIN_VOLATILITY,
            ObjectiveFunction.EFFICIENT_RETURN,
        ):
            mu_ret_vec: np.ndarray | None = None
            if (
                self.objective == ObjectiveFunction.EFFICIENT_RETURN
                or target_ret is not None
            ):
                if expected_returns is None:
                    raise ValueError(
                        "expected_returns must be provided when using EFFICIENT_RETURN or target_return."
                    )
                if target_ret is None:
                    raise ValueError(
                        "target_return must be provided for EFFICIENT_RETURN objective."
                    )
                mu_ret_vec = np.asarray(
                    expected_returns.reindex(assets).values, dtype=float
                )

            def _ret_core(
                w_var: cp.Variable,
                fixed_binaries: Mapping[str, np.ndarray] | None,
                relax_binaries: bool,
            ) -> tuple[list[Any], dict[str, cp.Variable], float]:
                cons, bin_vars, extra = _base_core(
                    w_var, fixed_binaries, relax_binaries
                )
                if mu_ret_vec is not None and target_ret is not None:
                    if borrow_vec is not None:
                        s_var = cp.Variable(n_assets, nonneg=True)
                        cons.append(s_var >= -w_var)
                        cons.append(
                            mu_ret_vec @ w_var - borrow_vec @ s_var >= float(target_ret)
                        )
                    else:
                        cons.append(mu_ret_vec @ w_var >= float(target_ret))
                return cons, bin_vars, extra

            quad_Q = 2.0 * (sigma_vals_np + self.l2_gamma * np.eye(n_assets))
            solve_res = solve_combinatorial_convex(
                n_assets=n_assets,
                spec=comb_spec,
                build_linear_core=_ret_core,
                quad_Q=quad_Q,
                backend_prefix="miqp",
            )
        elif self.objective == ObjectiveFunction.EFFICIENT_RISK:
            if expected_returns is None:
                raise ValueError(
                    "expected_returns need to be provided for EFFICIENT_RISK objective."
                )
            if target_vol is None:
                raise ValueError(
                    "target_volatility must be provided for EFFICIENT_RISK objective."
                )
            mu_vals = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            quad_Q_eff = (
                2.0 * self.l2_gamma * np.eye(n_assets) if self.l2_gamma > 0.0 else None
            )
            solve_res = solve_combinatorial_convex(
                n_assets=n_assets,
                spec=comb_spec,
                build_linear_core=_base_core_with_borrow,
                quad_Q=quad_Q_eff,
                linear_c=-mu_vals,
                quad_constraint_G=sigma_vals_np,
                quad_constraint_rhs=float(target_vol) ** 2,
                backend_prefix="miqcp",
            )
            obj_sign = -1.0
        elif self.objective == ObjectiveFunction.MAX_RETURN:
            if expected_returns is None:
                raise ValueError(
                    "expected_returns need to be provided for using MAX_RETURN objective."
                )
            mu_vals = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            if isinstance(data.risk_aversion, pd.Series):
                risk_aversion = float(data.risk_aversion.iloc[-1])
            else:
                risk_aversion = float(data.risk_aversion)
            quad_Q_util = 2.0 * (
                risk_aversion * sigma_vals_np + self.l2_gamma * np.eye(n_assets)
            )
            solve_res = solve_combinatorial_convex(
                n_assets=n_assets,
                spec=comb_spec,
                build_linear_core=_base_core_with_borrow,
                quad_Q=quad_Q_util,
                linear_c=-mu_vals,
                backend_prefix="miqp",
            )
            obj_sign = -1.0
        elif self.objective == ObjectiveFunction.MAX_SHARPE:
            if expected_returns is None:
                raise ValueError(
                    "expected_returns need to be provided for using MAX_SHARPE objective."
                )
            mu_vals = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            mu_excess = mu_vals - (0.0 if self.market_neutral else rf)
            solve_res = solve_dinkelbach_max_sharpe(
                n_assets=n_assets,
                mu_excess=mu_excess,
                sigma_vals=sigma_vals_np,
                l2_gamma=self.l2_gamma,
                spec=comb_spec,
                build_linear_core=_base_core,
                borrow_rates=borrow_vec,
            )
        else:
            raise NotImplementedError(
                f"Objective: {self.objective} is not implemented."
            )

        if solve_res.status == "ALL_CASH_FALLBACK":
            return OptimizationResult(
                name=f"Markowitz_{self.objective.name}",
                weights=pd.Series(0.0, index=cov_matrix.index),
                status="ALL_CASH_FALLBACK",
                expected_return=rf,
                volatility=0.0,
                sharpe_ratio=0.0,
                metadata={
                    "fallback_reason": "all_expected_returns_below_risk_free_rate",
                    "risk_free_rate": rf,
                    "backend": solve_res.backend,
                    "solver_used": solve_res.solver_used,
                    "iterations": solve_res.iterations,
                },
            )

        if (
            solve_res.status not in ("OPTIMAL", "OPTIMAL_INACCURATE")
            or solve_res.weights is None
        ):
            fallback_idx = self.tickers if self.tickers else assets
            return OptimizationResult(
                name=f"Markowitz_{self.objective.name}",
                weights=pd.Series(0.0, index=fallback_idx),
                status=solve_res.status,
                metadata={
                    "backend": solve_res.backend,
                    "solver_used": solve_res.solver_used,
                    "iterations": solve_res.iterations,
                    "gap": solve_res.gap,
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
        vol = float(np.sqrt(max(float(weights.T @ sigma_vals_np @ weights), 0.0)))
        borrow_drag = (
            float(borrow_vec @ np.maximum(0.0, -weights))
            if borrow_vec is not None
            else 0.0
        )
        gross_exp_ret: float | None = None
        exp_ret: float | None = None
        sharpe: float | None = None
        if expected_returns is not None:
            mu_arr = np.asarray(expected_returns.reindex(assets).values, dtype=float)
            gross_exp_ret = float(mu_arr @ weights)
            exp_ret = gross_exp_ret - borrow_drag
            sharpe = (
                (exp_ret - (0.0 if self.market_neutral else rf)) / vol
                if vol > 1e-12
                else 0.0
            )

        obj_val = (
            obj_sign * float(solve_res.objective_value)
            if solve_res.objective_value is not None
            else None
        )
        meta: dict[str, Any] = {
            "objective_value": obj_val,
            "solver_used": solve_res.solver_used,
            "backend": solve_res.backend,
            "iterations": solve_res.iterations,
            "gap": solve_res.gap,
        }
        if borrow_vec is not None:
            meta["annualized_borrow_drag"] = borrow_drag
            meta["gross_expected_return"] = gross_exp_ret

        return OptimizationResult(
            name=f"Markowitz_{self.objective.name}",
            weights=pd.Series(weights, index=cov_matrix.index),
            status=solve_res.status,
            expected_return=exp_ret,
            volatility=vol,
            sharpe_ratio=sharpe,
            metadata=meta,
        )
