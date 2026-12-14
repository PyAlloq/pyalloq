"""Regularized Parametric Portfolio Policy (PPP) allocator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from scipy import sparse

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    project_weights_onto_constraints,
    solve_cvxpy_problem,
)
from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    extract_feature_panel,
)


class ParametricPolicyAllocator(BaseAllocator):
    """
    Brandt, Santa-Clara & Valkanov (2009) + DeMiguel et al. (2020) Regularized
    Parametric Portfolio Policy (PPP) allocator.

    Parameterizes portfolio weights directly as linear tilts on cross-sectionally
    standardized features around a benchmark portfolio:

        w_{i,t}(theta) = w_bar_{i,t} + (1 / N_t) * theta^T x_tilde_{i,t}

    Features:
    - Exact K-dimensional convex utility maximization (`mean_variance`, `crra`, `cvar`)
      avoiding N x N covariance estimation/inversion entirely.
    - Annualized Mean-Variance objective scaling (`annualize_objective=True`) so L1/L2
      regularization defaults remain scale-consistent across daily/weekly/monthly data.
    - True drifted-weight in-sample L1 turnover cost (`turnover_cost_bps > 0`).
    - Optional time-series CV tuning of `(l1_reg, l2_reg)` (`auto_tune_reg=True`).
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        utility: Literal["mean_variance", "crra", "cvar"] = "mean_variance",
        risk_aversion: float = 5.0,
        cvar_beta: float = 0.95,
        cvar_return_weight: float = 1.0,
        l1_reg: float = 1e-3,
        l2_reg: float = 1e-2,
        turnover_cost_bps: float = 0.0,
        annualize_objective: bool = True,
        auto_tune_reg: bool = False,
        cv_folds: int = 4,
        l1_grid: Sequence[float] = (0.0, 1e-4, 1e-3, 1e-2),
        l2_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1),
        benchmark: Literal["equal", "market_cap"]
        | pd.Series
        | Mapping[str, float] = "equal",
        weight_bounds: tuple[float, float] | dict[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        max_leverage: float | None = None,
        max_turnover: float | None = None,
        sector_mapper: dict[str, str] | pd.Series | None = None,
        sector_lower: dict[str, float] | None = None,
        sector_upper: dict[str, float] | None = None,
        feature_keys: Sequence[str] | None = None,
        feature_roles: Sequence[FeatureRole | str] | None = None,
        feature_directions: Mapping[str, int] | None = None,
        standardize: Literal["zscore", "rank", "none"] = "zscore",
        include_macro_interactions: bool = False,
        macro_keys: Sequence[str] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        if utility not in ("mean_variance", "crra", "cvar"):
            raise ValueError("`utility` must be 'mean_variance', 'crra', or 'cvar'.")
        if risk_aversion <= 0.0:
            raise ValueError("`risk_aversion` must be strictly positive.")
        if not (0.0 < cvar_beta < 1.0):
            raise ValueError("`cvar_beta` must be strictly in (0, 1).")
        if l1_reg < 0.0 or l2_reg < 0.0 or turnover_cost_bps < 0.0:
            raise ValueError(
                "Regularization and turnover cost parameters must be >= 0."
            )

        self.utility = utility
        self.risk_aversion = float(risk_aversion)
        self.cvar_beta = float(cvar_beta)
        self.cvar_return_weight = float(cvar_return_weight)
        self.l1_reg = float(l1_reg)
        self.l2_reg = float(l2_reg)
        self.turnover_cost_bps = float(turnover_cost_bps)
        self.annualize_objective = bool(annualize_objective)
        self.auto_tune_reg = bool(auto_tune_reg)
        self.cv_folds = max(2, int(cv_folds))
        self.l1_grid = tuple(float(v) for v in l1_grid)
        self.l2_grid = tuple(float(v) for v in l2_grid)
        self.benchmark = benchmark
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper
        self.feature_keys = list(feature_keys) if feature_keys is not None else None
        self.feature_roles = list(feature_roles) if feature_roles is not None else None
        self.feature_directions = (
            dict(feature_directions) if feature_directions is not None else None
        )
        self.standardize: Literal["zscore", "rank", "none"] = standardize
        self.include_macro_interactions = bool(include_macro_interactions)
        self.macro_keys = list(macro_keys) if macro_keys is not None else None

    def _resolve_benchmark_weights(
        self,
        data: MarketData,
        active_assets: list[str],
    ) -> np.ndarray:
        n = len(active_assets)
        if self.market_neutral:
            return np.zeros(n, dtype=np.float64)

        if isinstance(self.benchmark, str):
            if self.benchmark == "equal":
                return np.full(n, 1.0 / n, dtype=np.float64)
            if self.benchmark == "market_cap":
                if (
                    data.cross_sectional is not None
                    and "market_cap" in data.cross_sectional.columns
                ):
                    mcaps = (
                        data.cross_sectional["market_cap"]
                        .reindex(active_assets)
                        .fillna(0.0)
                        .to_numpy(dtype=np.float64)
                    )
                    total = float(np.sum(np.maximum(mcaps, 0.0)))
                    if total > 1e-12:
                        return np.maximum(mcaps, 0.0) / total
                return np.full(n, 1.0 / n, dtype=np.float64)
            raise ValueError(
                f"Unsupported benchmark '{self.benchmark}'. Use 'equal', 'market_cap', or Series/dict."
            )

        ser = pd.Series(self.benchmark, dtype=float).reindex(active_assets).fillna(0.0)
        vals = ser.to_numpy(dtype=np.float64)
        total = float(np.sum(vals))
        if abs(total) > 1e-12:
            return vals / total
        return np.full(n, 1.0 / n, dtype=np.float64)

    def _build_problem(
        self,
        R: np.ndarray,
        r_bench: np.ndarray,
        F: np.ndarray,
        X_hist: np.ndarray,
        X_decision: np.ndarray,
        w_bench: np.ndarray,
        active_assets: list[str],
        data: MarketData,
        current_weights: pd.Series | None,
        ann_factor: float,
        l1_val: float,
        l2_val: float,
        enforce_decision_constraints: bool = True,
    ) -> tuple[cp.Problem, cp.Variable, Any]:
        t_len, n_assets, k_feat = X_hist.shape
        theta = cp.Variable(k_feat)

        r_gross = r_bench + F @ theta
        constraints: list[Any] = []
        tc_expr: Any = 0.0
        if self.turnover_cost_bps > 0.0 and t_len >= 2:
            # Drifted weights w_{t^-} = w_bench_drifted + (X_drifted[t-1] @ theta) / N
            gross_port_denom = np.maximum(1.0 + r_bench[1:], 1e-6)[:, None]
            drift_ratio = (1.0 + R[1:]) / gross_port_denom  # (T-1, N)
            w_bench_drifted = w_bench[None, :] * drift_ratio  # (T-1, N)
            dw_const = (w_bench[None, :] - w_bench_drifted).reshape(-1)

            x_drifted = X_hist[:-1] * drift_ratio[:, :, None]
            dx = (X_hist[1:] - x_drifted) / float(n_assets)  # (T-1, N, K)
            dx_flat = dx.reshape((t_len - 1) * n_assets, k_feat)

            sum_blocks = sparse.kron(
                sparse.eye(t_len - 1, format="csr"),
                np.ones((1, n_assets), dtype=np.float64),
                format="csr",
            )
            tc_rate = self.turnover_cost_bps / 10000.0
            tc_raw = tc_rate * (sum_blocks @ cp.abs(dw_const + dx_flat @ theta))
            tc_var = cp.Variable(t_len - 1, nonneg=True)
            constraints.append(tc_var >= tc_raw)
            tc_full = cp.hstack([np.array([0.0]), tc_var])
            r_port = r_gross - tc_full
            tc_expr = cp.sum(tc_raw) / float(t_len)
        else:
            r_port = r_gross

        reg = l1_val * cp.norm1(theta) + l2_val * cp.sum_squares(theta)
        obj_scale = ann_factor if self.annualize_objective else 1.0

        if self.utility == "mean_variance":
            r_b_mean = float(np.mean(r_bench))
            f_mean = np.mean(F, axis=0)
            r_b_c = r_bench - r_b_mean
            f_c = F - f_mean[None, :]
            mean_ret = (r_b_mean + f_mean @ theta - tc_expr) * obj_scale
            var_ret = (cp.sum_squares(r_b_c + f_c @ theta) / float(t_len)) * obj_scale
            utility_expr = mean_ret - 0.5 * self.risk_aversion * var_ret
        elif self.utility == "crra":
            wealth = 1.0 + r_port
            constraints.append(wealth >= 1e-4)
            if abs(self.risk_aversion - 1.0) < 1e-6:
                utility_expr = (cp.sum(cp.log(wealth)) / float(t_len)) * obj_scale
            else:
                p = 1.0 - self.risk_aversion
                utility_expr = (
                    (1.0 / p) * cp.sum(cp.power(wealth, p)) / float(t_len)
                ) * obj_scale
        else:  # cvar
            alpha = cp.Variable()
            z = cp.Variable(t_len, nonneg=True)
            constraints.append(z >= -r_port - alpha)
            cvar_expr = alpha + cp.sum(z) / ((1.0 - self.cvar_beta) * float(t_len))
            mean_ret = cp.sum(r_port) / float(t_len)
            scale_sqrt = float(np.sqrt(obj_scale)) if self.annualize_objective else 1.0
            utility_expr = (
                self.cvar_return_weight * mean_ret * obj_scale - cvar_expr * scale_sqrt
            )

        w_latest = w_bench + (X_decision @ theta) / float(n_assets)
        if enforce_decision_constraints:
            constraints.extend(
                build_cvxpy_constraints(
                    w_latest,
                    active_assets,
                    data,
                    weight_bounds=self.weight_bounds,
                    market_neutral=self.market_neutral,
                    fully_invested=True,
                    max_leverage=self.max_leverage,
                    max_turnover=self.max_turnover,
                    current_weights=current_weights,
                    sector_mapper=self.sector_mapper,
                    sector_lower=self.sector_lower,
                    sector_upper=self.sector_upper,
                )
            )

        prob = cp.Problem(cp.Maximize(utility_expr - reg), constraints)
        return prob, theta, w_latest

    def _auto_tune_regularization(
        self,
        R: np.ndarray,
        r_bench: np.ndarray,
        F: np.ndarray,
        X_hist: np.ndarray,
        X_decision: np.ndarray,
        w_bench: np.ndarray,
        active_assets: list[str],
        data: MarketData,
        ann_factor: float,
    ) -> tuple[float, float]:
        t_len = R.shape[0]
        n_folds = min(self.cv_folds, max(2, t_len // 15))
        fold_edges = np.linspace(0, t_len, n_folds + 1, dtype=int)

        best_pair = (self.l1_reg, self.l2_reg)
        best_val_score = -float("inf")
        obj_scale = ann_factor if self.annualize_objective else 1.0

        for l1_cand in self.l1_grid:
            for l2_cand in self.l2_grid:
                fold_scores: list[float] = []
                for f_idx in range(n_folds):
                    v_start, v_end = int(fold_edges[f_idx]), int(fold_edges[f_idx + 1])
                    if v_end - v_start < 4:
                        continue
                    mask = np.ones(t_len, dtype=bool)
                    mask[v_start:v_end] = False
                    if int(np.sum(mask)) < 8:
                        continue

                    prob_cv, theta_cv, _ = self._build_problem(
                        R=R[mask],
                        r_bench=r_bench[mask],
                        F=F[mask],
                        X_hist=X_hist[mask],
                        X_decision=X_decision,
                        w_bench=w_bench,
                        active_assets=active_assets,
                        data=data,
                        current_weights=None,
                        ann_factor=ann_factor,
                        l1_val=l1_cand,
                        l2_val=l2_cand,
                        enforce_decision_constraints=False,
                    )
                    st = solve_cvxpy_problem(prob_cv)
                    if (
                        st not in ("OPTIMAL", "OPTIMAL_INACCURATE")
                        or theta_cv.value is None
                    ):
                        continue
                    th = np.asarray(theta_cv.value, dtype=np.float64)
                    r_val = r_bench[~mask] + F[~mask] @ th
                    m_val = float(np.mean(r_val)) * obj_scale
                    v_val = float(np.var(r_val, ddof=1)) * obj_scale
                    fold_scores.append(m_val - 0.5 * self.risk_aversion * v_val)

                if fold_scores:
                    mean_score = float(np.mean(fold_scores))
                    if mean_score > best_val_score:
                        best_val_score = mean_score
                        best_pair = (l1_cand, l2_cand)

        return best_pair

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        features: Mapping[str, pd.DataFrame] | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        panel = extract_feature_panel(
            data,
            features=features,
            cov_matrix=cov_matrix,
            tickers=self.tickers,
            feature_keys=self.feature_keys,
            feature_roles=self.feature_roles,
            feature_directions=self.feature_directions,
            standardize=self.standardize,
            include_macro_interactions=self.include_macro_interactions,
            macro_keys=self.macro_keys,
            allow_empty=True,
        )
        active_assets = panel.active_assets
        n_active = len(active_assets)
        w_bench = self._resolve_benchmark_weights(data, active_assets)

        if (
            not panel.feature_names
            or panel.X_hist.shape[2] == 0
            or len(panel.returns) == 0
        ):
            w_fb, _ = project_weights_onto_constraints(
                w_bench,
                active_assets,
                data,
                weight_bounds=self.weight_bounds,
                market_neutral=self.market_neutral,
                fully_invested=True,
                max_leverage=self.max_leverage,
                max_turnover=self.max_turnover,
                current_weights=current_weights,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
            )
            return OptimizationResult(
                weights=expand_active_weights(w_fb, active_assets, panel.assets),
                status="FALLBACK_BENCHMARK",
                name="ParametricPolicyAllocator",
                metadata={"n_features": 0, "projected_fallback": False},
            )

        R = panel.returns.to_numpy(dtype=np.float64)
        ann_factor = self._resolve_annualization_factor(panel.returns)
        r_bench = R @ w_bench
        F = np.einsum("tnk,tn->tk", panel.X_hist, R) / float(n_active)

        l1_use, l2_use = self.l1_reg, self.l2_reg
        if self.auto_tune_reg and len(R) >= 24:
            l1_use, l2_use = self._auto_tune_regularization(
                R=R,
                r_bench=r_bench,
                F=F,
                X_hist=panel.X_hist,
                X_decision=panel.X_decision,
                w_bench=w_bench,
                active_assets=active_assets,
                data=data,
                ann_factor=ann_factor,
            )

        prob, theta_var, w_latest_expr = self._build_problem(
            R=R,
            r_bench=r_bench,
            F=F,
            X_hist=panel.X_hist,
            X_decision=panel.X_decision,
            w_bench=w_bench,
            active_assets=active_assets,
            data=data,
            current_weights=current_weights,
            ann_factor=ann_factor,
            l1_val=l1_use,
            l2_val=l2_use,
            enforce_decision_constraints=True,
        )
        status = solve_cvxpy_problem(prob)
        projected_fallback = False

        if status in ("OPTIMAL", "OPTIMAL_INACCURATE") and theta_var.value is not None:
            theta_val = np.asarray(theta_var.value, dtype=np.float64)
            w_active = np.asarray(w_latest_expr.value, dtype=np.float64)
        else:
            prob_unc, theta_unc, w_unc = self._build_problem(
                R=R,
                r_bench=r_bench,
                F=F,
                X_hist=panel.X_hist,
                X_decision=panel.X_decision,
                w_bench=w_bench,
                active_assets=active_assets,
                data=data,
                current_weights=current_weights,
                ann_factor=ann_factor,
                l1_val=l1_use,
                l2_val=l2_use,
                enforce_decision_constraints=False,
            )
            status_unc = solve_cvxpy_problem(prob_unc)
            if (
                status_unc in ("OPTIMAL", "OPTIMAL_INACCURATE")
                and theta_unc.value is not None
            ):
                theta_val = np.asarray(theta_unc.value, dtype=np.float64)
                raw_w = np.asarray(w_unc.value, dtype=np.float64)
            else:
                theta_val = np.zeros(len(panel.feature_names), dtype=np.float64)
                raw_w = w_bench.copy()

            w_active, proj_status = project_weights_onto_constraints(
                raw_w,
                active_assets,
                data,
                weight_bounds=self.weight_bounds,
                market_neutral=self.market_neutral,
                fully_invested=True,
                max_leverage=self.max_leverage,
                max_turnover=self.max_turnover,
                current_weights=current_weights,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
            )
            status = proj_status
            projected_fallback = True

        tilts = w_active - w_bench
        weights = expand_active_weights(w_active, active_assets, panel.assets)

        in_sample_to = 0.0
        if len(panel.X_hist) >= 2:
            w_hist_tilts = np.einsum("tnk,k->tn", panel.X_hist, theta_val) / float(
                n_active
            )
            in_sample_to = float(
                np.mean(np.sum(np.abs(np.diff(w_hist_tilts, axis=0)), axis=1))
            )

        return OptimizationResult(
            weights=weights,
            status=status,
            name="ParametricPolicyAllocator",
            metadata={
                "theta": pd.Series(theta_val, index=panel.feature_names, dtype=float),
                "benchmark_weights": pd.Series(
                    w_bench, index=active_assets, dtype=float
                ),
                "active_tilts": pd.Series(tilts, index=active_assets, dtype=float),
                "utility": self.utility,
                "n_features": len(panel.feature_names),
                "in_sample_turnover": in_sample_to,
                "projected_fallback": projected_fallback,
                "annualize_objective": self.annualize_objective,
                "selected_l1_reg": float(l1_use),
                "selected_l2_reg": float(l2_use),
            },
        )
