"""Environment-invariant portfolio optimization: Group-DRO & V-REx / IRM."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from scipy.optimize import minimize

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    project_weights_onto_constraints,
    resolve_weight_bounds,
    solve_cvxpy_problem,
)

IRMPenalty = Literal["group_dro", "vrex"]
IRMLossType = Literal["mean_variance", "cvar", "linear"]


def _partition_return_environments(
    rets_df: pd.DataFrame,
    data: MarketData,
    *,
    n_environments: int,
    regime_feature_key: str | None,
) -> list[np.ndarray]:
    """Partition ``rets_df`` rows into environment return matrices."""
    t_len = len(rets_df)
    if t_len == 0:
        return []

    if regime_feature_key is not None and regime_feature_key in data.features:
        reg_s = data.features[regime_feature_key].reindex(rets_df.index).mean(axis=1)
        vals = pd.to_numeric(reg_s, errors="coerce").to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        unique_vals = np.unique(finite)
        if 2 <= len(unique_vals) <= 8:
            envs = [
                rets_df.iloc[np.where(vals == u)[0]].to_numpy(dtype=np.float64)
                for u in unique_vals
            ]
            envs = [e for e in envs if len(e) >= 3]
            if len(envs) >= 2:
                return envs
        if len(finite) >= n_environments * 3:
            edges = np.quantile(finite, np.linspace(0.0, 1.0, n_environments + 1))
            edges[0] -= 1e-9
            edges[-1] += 1e-9
            envs = []
            for idx_e in range(n_environments):
                mask = (vals > edges[idx_e]) & (vals <= edges[idx_e + 1])
                sub = rets_df.iloc[np.where(mask)[0]].to_numpy(dtype=np.float64)
                if len(sub) >= 3:
                    envs.append(sub)
            if len(envs) >= 2:
                return envs

    k_envs = min(max(2, int(n_environments)), max(2, t_len // 3))
    splits = np.array_split(np.arange(t_len), k_envs)
    return [rets_df.iloc[s].to_numpy(dtype=np.float64) for s in splits if len(s) >= 2]


def _env_numpy_loss(
    w: np.ndarray,
    r_env: np.ndarray,
    *,
    loss_type: IRMLossType,
    risk_aversion: float,
    cvar_beta: float,
) -> float:
    port_r = r_env @ w
    mean_r = float(np.mean(port_r)) * 252.0
    if loss_type == "linear":
        return -mean_r
    if loss_type == "mean_variance":
        var_r = float(np.var(port_r, ddof=1)) * 252.0 if len(port_r) > 1 else 0.0
        return 0.5 * risk_aversion * var_r - mean_r
    # Smooth-ish empirical CVaR loss (Rockafellar-Uryasev discrete quantile tail)
    losses = -port_r * 252.0
    tail_frac = max(1e-6, 1.0 - cvar_beta)
    k_tail = max(1, int(np.ceil(tail_frac * len(losses))))
    top_losses = np.sort(losses)[::-1][:k_tail]
    return float(np.mean(top_losses))


class IRMRegularizedAllocator(BaseAllocator):
    """Environment-Invariant Portfolio Optimizer (Group-DRO & V-REx / IRM).

    Trains portfolio weights across distinct macro/regime environments
    ``e in {1, ..., E}`` so performance does not collapse when single-period
    correlations shift out-of-sample:

    - ``penalty="group_dro"``: ``min_{w in C} max_e L_e(w)`` — exact DCP-convex
      minimax formulation solved globally via CVXPY for ``mean_variance``,
      ``cvar``, and ``linear`` losses.
    - ``penalty="vrex"``: ``min_{w in C} mean_e(L_e(w)) + lam * Var_e(L_e(w))``
      (Krueger et al., 2021). Exact convex QP in CVXPY when ``loss_type="linear"``;
      for quadratic ``mean_variance`` or ``cvar`` losses, variance of loss is
      quartic/non-convex and solved via bounded SLSQP to a local optimum.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        penalty: IRMPenalty = "group_dro",
        loss_type: IRMLossType = "mean_variance",
        invariance_lambda: float = 2.0,
        risk_aversion: float = 2.0,
        cvar_beta: float = 0.95,
        n_environments: int = 3,
        regime_feature_key: str | None = None,
        lookback: int | None = 252,
        l2_gamma: float = 1e-4,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        fully_invested: bool = True,
        max_leverage: float | None = None,
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        if penalty not in ("group_dro", "vrex"):
            raise ValueError("`penalty` must be 'group_dro' or 'vrex'.")
        if loss_type not in ("mean_variance", "cvar", "linear"):
            raise ValueError(
                "`loss_type` must be 'mean_variance', 'cvar', or 'linear'."
            )
        if invariance_lambda < 0.0 or risk_aversion <= 0.0 or l2_gamma < 0.0:
            raise ValueError("Invalid negative penalty or risk parameter.")
        if not (0.0 < cvar_beta < 1.0):
            raise ValueError("`cvar_beta` must lie in (0, 1).")

        super().__init__(tickers or [])
        self.penalty: IRMPenalty = penalty
        self.loss_type: IRMLossType = loss_type
        self.invariance_lambda = float(invariance_lambda)
        self.risk_aversion = float(risk_aversion)
        self.cvar_beta = float(cvar_beta)
        self.n_environments = max(2, int(n_environments))
        self.regime_feature_key = regime_feature_key
        self.lookback = int(lookback) if lookback is not None else None
        self.l2_gamma = float(l2_gamma)
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.fully_invested = bool(fully_invested)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def _build_env_cvxpy_losses(
        self,
        w: cp.Variable,
        envs: list[np.ndarray],
    ) -> tuple[list[Any], list[Any]]:
        """Build DCP-convex per-environment loss expressions and auxiliary constraints."""
        losses: list[Any] = []
        extra_constraints: list[Any] = []
        n_assets = int(w.shape[0])

        for r_env in envs:
            mu_e = np.mean(r_env, axis=0) * 252.0
            if self.loss_type == "linear":
                losses.append(-(mu_e @ w))
            elif self.loss_type == "mean_variance":
                centered = r_env - np.mean(r_env, axis=0, keepdims=True)
                cov_e = (centered.T @ centered) / max(1, len(r_env) - 1) * 252.0
                cov_e = 0.5 * (cov_e + cov_e.T) + 1e-6 * np.eye(
                    n_assets, dtype=np.float64
                )
                losses.append(
                    0.5 * self.risk_aversion * cp.quad_form(w, cp.psd_wrap(cov_e))
                    - (mu_e @ w)
                )
            else:
                t_e = len(r_env)
                alpha_var = cp.Variable()
                u_e = cp.Variable(t_e, nonneg=True)
                extra_constraints.append(u_e >= (-r_env * 252.0) @ w - alpha_var)
                cvar_expr = alpha_var + cp.sum(u_e) / (
                    (1.0 - self.cvar_beta) * float(t_e)
                )
                losses.append(cvar_expr)
        return losses, extra_constraints

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        assets = list(data.prices.columns)
        n_assets = len(assets)
        current_weights: pd.Series | None = kwargs.get("current_weights")

        prices_win = (
            data.prices.iloc[-self.lookback :] if self.lookback else data.prices
        )
        rets_df = prices_win.pct_change().dropna()
        envs = _partition_return_environments(
            rets_df,
            data,
            n_environments=self.n_environments,
            regime_feature_key=self.regime_feature_key,
        )

        if not envs:
            w_eq = np.full(n_assets, 1.0 / max(1, n_assets), dtype=np.float64)
            return OptimizationResult(
                name="IRMRegularized",
                weights=pd.Series(w_eq, index=assets),
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={"penalty": self.penalty, "loss_type": self.loss_type},
            )

        w_out: np.ndarray
        status: str

        if self.penalty == "group_dro" or self.loss_type == "linear":
            w = cp.Variable(n_assets)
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
            env_losses_expr, aux_cons = self._build_env_cvxpy_losses(w, envs)
            constraints.extend(aux_cons)

            if self.penalty == "group_dro":
                t_max = cp.Variable()
                for l_expr in env_losses_expr:
                    constraints.append(l_expr <= t_max)
                obj_expr: Any = t_max
            else:
                e_count = float(len(env_losses_expr))
                l_vec = cp.hstack(env_losses_expr)
                mean_l = cp.sum(l_vec) / e_count
                var_l = cp.sum_squares(l_vec - mean_l) / e_count
                obj_expr = mean_l + self.invariance_lambda * var_l

            if self.l2_gamma > 0.0:
                obj_expr = obj_expr + self.l2_gamma * cp.sum_squares(w)

            prob = cp.Problem(cp.Minimize(obj_expr), constraints)
            status = solve_cvxpy_problem(prob)
            if w.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
                w_out = np.asarray(w.value, dtype=np.float64)
            else:
                w_out = np.full(n_assets, 1.0 / max(1, n_assets), dtype=np.float64)
        else:
            # Non-convex V-REx over mean_variance or cvar -> SLSQP + constraint projection
            lb, ub = resolve_weight_bounds(
                assets,
                weight_bounds=self.weight_bounds,
                market_neutral=self.market_neutral,
            )
            w0 = np.clip(
                np.zeros(n_assets, dtype=np.float64)
                if self.market_neutral
                else np.full(n_assets, 1.0 / max(1, n_assets), dtype=np.float64),
                lb,
                ub,
            )
            slsqp_cons: list[dict[str, Any]] = []
            if self.market_neutral:
                slsqp_cons.append({"type": "eq", "fun": lambda x: float(np.sum(x))})
                lev = self.max_leverage if self.max_leverage is not None else 1.0
                slsqp_cons.append(
                    {
                        "type": "ineq",
                        "fun": lambda x, max_lev=lev: float(
                            max_lev - np.sum(np.abs(x))
                        ),
                    }
                )
            elif self.fully_invested:
                slsqp_cons.append(
                    {"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0)}
                )

            def _vrex_obj(x: np.ndarray) -> float:
                vals = np.array(
                    [
                        _env_numpy_loss(
                            x,
                            r_env,
                            loss_type=self.loss_type,
                            risk_aversion=self.risk_aversion,
                            cvar_beta=self.cvar_beta,
                        )
                        for r_env in envs
                    ],
                    dtype=np.float64,
                )
                return float(
                    np.mean(vals)
                    + self.invariance_lambda * np.var(vals)
                    + self.l2_gamma * float(np.sum(x * x))
                )

            opt = minimize(  # type: ignore[call-overload]
                _vrex_obj,
                w0,
                method="SLSQP",
                bounds=[(float(lo), float(hi)) for lo, hi in zip(lb, ub, strict=True)],
                constraints=slsqp_cons,
                options={"maxiter": 250, "ftol": 1e-8},
            )
            raw_w = np.asarray(opt.x, dtype=np.float64) if opt.x is not None else w0
            w_out, proj_status = project_weights_onto_constraints(
                raw_w,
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
            status = "OPTIMAL_VREX_LOCAL" if opt.success else proj_status

        realized_env_losses = [
            _env_numpy_loss(
                w_out,
                r_env,
                loss_type=self.loss_type,
                risk_aversion=self.risk_aversion,
                cvar_beta=self.cvar_beta,
            )
            for r_env in envs
        ]
        return OptimizationResult(
            name="IRMRegularized",
            weights=pd.Series(w_out, index=assets),
            status=status,
            metadata={
                "penalty": self.penalty,
                "loss_type": self.loss_type,
                "n_environments_used": len(envs),
                "env_losses": realized_env_losses,
                "worst_env_loss": float(max(realized_env_losses)),
                "env_loss_variance": float(np.var(realized_env_losses)),
            },
        )


__all__ = ["IRMLossType", "IRMPenalty", "IRMRegularizedAllocator"]
