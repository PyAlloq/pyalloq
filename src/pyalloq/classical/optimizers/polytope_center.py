"""Polytope Center Optimization (Chebyshev Center & Analytic Center) allocator."""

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

from pyalloq.classical.optimizers._constraints import (
    _resolve_sector_mapper,
    project_weights_onto_constraints,
    resolve_weight_bounds,
    solve_cvxpy_problem,
)
from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    extract_cross_sectional_snapshot,
)


class PolytopeCenterAllocator(BaseAllocator):
    """
    Convex Polytope Center Optimizer (Chebyshev Center & Analytic Center).

    Defines portfolio construction strictly via geometric half-spaces a_j^T w <= b_j
    derived from cross-sectional feature tilts, factor neutrality rules, box/sector
    caps, and optional custom linear constraints—without estimating noisy expected
    returns or inverting a covariance matrix:

    - `"chebyshev"`: Maximizes the radius r of the largest Euclidean ball inscribed
      inside the constraint polytope (Boyd & Vandenberghe, 2004).
    - `"analytic"`: Minimizes the convex log-barrier -sum_j ln(b_j - a_j^T w),
      yielding a smooth, naturally diversified interior point.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        center_type: Literal["chebyshev", "analytic"] = "chebyshev",
        feature_bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
        feature_lower_bounds: Mapping[str, float] | None = None,
        feature_upper_bounds: Mapping[str, float] | None = None,
        feature_directions: Mapping[str, int] | None = None,
        neutralize_features: Sequence[str] | None = None,
        neutrality_tol: float = 0.05,
        default_feature_tilt: float | None = 0.1,
        A_ineq: np.ndarray | None = None,
        b_ineq: np.ndarray | None = None,
        C_eq: np.ndarray | None = None,
        d_eq: np.ndarray | None = None,
        allow_slack_relaxation: bool = True,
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
        standardize: Literal["zscore", "rank", "none"] = "zscore",
    ) -> None:
        super().__init__(tickers or [])
        if center_type not in ("chebyshev", "analytic"):
            raise ValueError("`center_type` must be 'chebyshev' or 'analytic'.")
        if neutrality_tol < 0.0:
            raise ValueError("`neutrality_tol` must be non-negative.")

        self.center_type = center_type
        lower_map = (
            dict(feature_lower_bounds) if feature_lower_bounds is not None else {}
        )
        upper_map = (
            dict(feature_upper_bounds) if feature_upper_bounds is not None else {}
        )
        if feature_bounds is not None:
            for k, (lo, hi) in feature_bounds.items():
                if lo is not None:
                    lower_map[str(k)] = float(lo)
                if hi is not None:
                    upper_map[str(k)] = float(hi)
        self.feature_lower_bounds = lower_map
        self.feature_upper_bounds = upper_map
        self.feature_directions = (
            dict(feature_directions) if feature_directions is not None else None
        )
        self.neutralize_features = (
            list(neutralize_features) if neutralize_features is not None else []
        )
        self.neutrality_tol = float(neutrality_tol)
        self.default_feature_tilt = default_feature_tilt
        self.A_ineq = A_ineq
        self.b_ineq = b_ineq
        self.C_eq = C_eq
        self.d_eq = d_eq
        self.allow_slack_relaxation = bool(allow_slack_relaxation)
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper
        self.feature_keys = list(feature_keys) if feature_keys is not None else None
        self.feature_roles = list(feature_roles) if feature_roles is not None else None
        self.standardize: Literal["zscore", "rank", "none"] = standardize

    def _assemble_halfspaces(
        self,
        data: MarketData,
        active_assets: list[str],
        feature_names: list[str],
        X_decision: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return:
            A_hard, b_hard: hard structural inequality half-spaces (box, sector, custom A_ineq)
            A_soft, b_soft: feature tilt/bound half-spaces (eligible for slack relaxation)
            C_eq, d_eq: equality constraints
        """
        n = len(active_assets)
        lb, ub = resolve_weight_bounds(
            active_assets,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
        )

        hard_rows: list[np.ndarray] = []
        hard_rhs: list[float] = []

        # Box bounds: w <= ub and -w <= -lb
        eye_n = np.eye(n, dtype=np.float64)
        for i in range(n):
            if np.isfinite(ub[i]):
                hard_rows.append(eye_n[i])
                hard_rhs.append(float(ub[i]))
            if np.isfinite(lb[i]):
                hard_rows.append(-eye_n[i])
                hard_rhs.append(-float(lb[i]))

        # Sector bounds
        if self.sector_lower or self.sector_upper:
            mapper = _resolve_sector_mapper(active_assets, data, self.sector_mapper)
            if mapper is not None:
                if self.sector_lower:
                    for sector, min_w in self.sector_lower.items():
                        mask = np.asarray(mapper == sector, dtype=np.float64)
                        if np.any(mask > 0.5):
                            hard_rows.append(-mask)
                            hard_rhs.append(-float(min_w))
                if self.sector_upper:
                    for sector, max_w in self.sector_upper.items():
                        mask = np.asarray(mapper == sector, dtype=np.float64)
                        if np.any(mask > 0.5):
                            hard_rows.append(mask)
                            hard_rhs.append(float(max_w))

        if self.A_ineq is not None and self.b_ineq is not None:
            a_custom = np.asarray(self.A_ineq, dtype=np.float64)
            b_custom = np.asarray(self.b_ineq, dtype=np.float64).reshape(-1)
            for j in range(a_custom.shape[0]):
                hard_rows.append(a_custom[j])
                hard_rhs.append(float(b_custom[j]))

        # Soft feature half-spaces
        soft_rows: list[np.ndarray] = []
        soft_rhs: list[float] = []
        feat_idx = {name: idx for idx, name in enumerate(feature_names)}

        has_explicit = bool(
            self.feature_lower_bounds
            or self.feature_upper_bounds
            or self.neutralize_features
        )

        for name, lower in self.feature_lower_bounds.items():
            if name in feat_idx:
                x_col = X_decision[:, feat_idx[name]]
                soft_rows.append(-x_col)
                soft_rhs.append(-float(lower))

        for name, upper in self.feature_upper_bounds.items():
            if name in feat_idx:
                x_col = X_decision[:, feat_idx[name]]
                soft_rows.append(x_col)
                soft_rhs.append(float(upper))

        for name in self.neutralize_features:
            if name in feat_idx:
                x_col = X_decision[:, feat_idx[name]]
                soft_rows.append(x_col)
                soft_rhs.append(self.neutrality_tol)
                soft_rows.append(-x_col)
                soft_rhs.append(self.neutrality_tol)

        if not has_explicit and self.default_feature_tilt is not None:
            for idx, name in enumerate(feature_names):
                x_col = X_decision[:, idx]
                if float(np.linalg.norm(x_col)) <= 1e-12:
                    continue
                meta = data.feature_metadata.get(name)
                if meta is not None and meta.role == FeatureRole.RISK:
                    soft_rows.append(x_col)
                    soft_rhs.append(self.neutrality_tol)
                    soft_rows.append(-x_col)
                    soft_rhs.append(self.neutrality_tol)
                else:
                    soft_rows.append(-x_col)
                    soft_rhs.append(-float(self.default_feature_tilt))

        # Equalities
        eq_rows: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
        eq_rhs: list[float] = [0.0 if self.market_neutral else 1.0]
        if self.C_eq is not None and self.d_eq is not None:
            c_custom = np.asarray(self.C_eq, dtype=np.float64)
            d_custom = np.asarray(self.d_eq, dtype=np.float64).reshape(-1)
            for j in range(c_custom.shape[0]):
                eq_rows.append(c_custom[j])
                eq_rhs.append(float(d_custom[j]))

        A_hard = (
            np.vstack(hard_rows) if hard_rows else np.zeros((0, n), dtype=np.float64)
        )
        b_hard = (
            np.asarray(hard_rhs, dtype=np.float64)
            if hard_rhs
            else np.zeros(0, dtype=np.float64)
        )
        A_soft = (
            np.vstack(soft_rows) if soft_rows else np.zeros((0, n), dtype=np.float64)
        )
        b_soft = (
            np.asarray(soft_rhs, dtype=np.float64)
            if soft_rhs
            else np.zeros(0, dtype=np.float64)
        )
        C_mat = np.vstack(eq_rows)
        d_vec = np.asarray(eq_rhs, dtype=np.float64)
        return A_hard, b_hard, A_soft, b_soft, C_mat, d_vec

    def _solve_center(
        self,
        A_mat: np.ndarray,
        b_vec: np.ndarray,
        C_mat: np.ndarray,
        d_vec: np.ndarray,
        active_assets: list[str],
        current_weights: pd.Series | None,
    ) -> tuple[np.ndarray | None, float | None, str]:
        n = len(active_assets)
        w = cp.Variable(n)
        cons: list[Any] = [C_mat @ w == d_vec]

        if self.market_neutral:
            lev = self.max_leverage if self.max_leverage is not None else 1.0
            cons.append(cp.norm1(w) <= float(lev))
        elif self.max_leverage is not None:
            cons.append(cp.norm1(w) <= float(self.max_leverage))

        if self.max_turnover is not None and current_weights is not None:
            w_prev = (
                current_weights.reindex(active_assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            cons.append(cp.norm1(w - w_prev) <= float(self.max_turnover))

        row_norms = np.linalg.norm(A_mat, axis=1)
        valid = row_norms > 1e-12
        A_v = A_mat[valid]
        b_v = b_vec[valid]
        norms_v = row_norms[valid]

        if len(b_v) == 0:
            prob = cp.Problem(cp.Minimize(cp.sum_squares(w)), cons)
            status = solve_cvxpy_problem(prob)
            return (
                np.asarray(w.value, dtype=np.float64) if w.value is not None else None,
                0.0,
                status,
            )

        if self.center_type == "chebyshev":
            r = cp.Variable(nonneg=True)
            cons.append(A_v @ w + r * norms_v <= b_v)
            prob = cp.Problem(cp.Maximize(r), cons)
            status = solve_cvxpy_problem(prob)
            if w.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
                return (
                    np.asarray(w.value, dtype=np.float64),
                    float(r.value) if r.value is not None else 0.0,
                    status,
                )
            return None, None, status

        # Analytic center: min -sum ln(s_j) s.t. A w + s == b, s >= 1e-7
        s = cp.Variable(len(b_v), nonneg=True)
        cons.append(A_v @ w + s == b_v)
        cons.append(s >= 1e-7)
        prob = cp.Problem(cp.Minimize(-cp.sum(cp.log(s))), cons)
        status = solve_cvxpy_problem(prob)
        if w.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
            return np.asarray(w.value, dtype=np.float64), None, status
        return None, None, status

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        features: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        snap = extract_cross_sectional_snapshot(
            data,
            features=features,
            cov_matrix=cov_matrix,
            tickers=self.tickers,
            feature_keys=self.feature_keys,
            feature_roles=self.feature_roles,
            feature_directions=self.feature_directions,
            standardize=self.standardize,
            allow_empty=True,
        )
        active_assets = snap.active_assets
        n_active = len(active_assets)

        A_hard, b_hard, A_soft, b_soft, C_mat, d_vec = self._assemble_halfspaces(
            data,
            active_assets=active_assets,
            feature_names=snap.feature_names,
            X_decision=snap.X_decision,
        )

        A_all = np.vstack([A_hard, A_soft]) if len(b_soft) > 0 else A_hard
        b_all = np.concatenate([b_hard, b_soft]) if len(b_soft) > 0 else b_hard

        w_active, radius, status = self._solve_center(
            A_all, b_all, C_mat, d_vec, active_assets, current_weights
        )
        relaxed = False
        slack_total = 0.0

        if w_active is None and self.allow_slack_relaxation and len(b_soft) > 0:
            # Phase-1 minimum L1 slack on soft feature half-spaces
            w_p1 = cp.Variable(n_active)
            slack = cp.Variable(len(b_soft), nonneg=True)
            cons_p1: list[Any] = [
                C_mat @ w_p1 == d_vec,
                A_soft @ w_p1 <= b_soft + slack,
            ]
            if len(b_hard) > 0:
                cons_p1.append(A_hard @ w_p1 <= b_hard)
            if self.market_neutral:
                lev = self.max_leverage if self.max_leverage is not None else 1.0
                cons_p1.append(cp.norm1(w_p1) <= float(lev))
            elif self.max_leverage is not None:
                cons_p1.append(cp.norm1(w_p1) <= float(self.max_leverage))
            if self.max_turnover is not None and current_weights is not None:
                w_prev = (
                    current_weights.reindex(active_assets)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                cons_p1.append(cp.norm1(w_p1 - w_prev) <= float(self.max_turnover))

            prob_p1 = cp.Problem(cp.Minimize(cp.sum(slack)), cons_p1)
            status_p1 = solve_cvxpy_problem(prob_p1)
            if (
                status_p1 in ("OPTIMAL", "OPTIMAL_INACCURATE")
                and slack.value is not None
            ):
                s_val = np.maximum(np.asarray(slack.value, dtype=np.float64), 0.0)
                slack_total = float(np.sum(s_val))
                b_soft_rel = b_soft + s_val + 1e-3
                b_rel = np.concatenate([b_hard, b_soft_rel])
                w_active, radius, status = self._solve_center(
                    A_all, b_rel, C_mat, d_vec, active_assets, current_weights
                )
                relaxed = True

        if w_active is None:
            # Final structural fallback without feature bounds
            raw_eq = (
                np.zeros(n_active, dtype=np.float64)
                if self.market_neutral
                else np.full(n_active, 1.0 / n_active, dtype=np.float64)
            )
            w_active, status = project_weights_onto_constraints(
                raw_eq,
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
            relaxed = True

        feat_exposures = (
            pd.Series(
                snap.X_decision.T @ w_active, index=snap.feature_names, dtype=float
            )
            if snap.feature_names
            else pd.Series(dtype=float)
        )
        weights = expand_active_weights(w_active, active_assets, snap.assets)
        return OptimizationResult(
            weights=weights,
            status=status,
            name="PolytopeCenterAllocator",
            metadata={
                "center_type": self.center_type,
                "chebyshev_radius": radius,
                "n_halfspaces": int(A_all.shape[0]),
                "n_feature_halfspaces": int(A_soft.shape[0]),
                "feature_exposures": feat_exposures,
                "snapshot_source": snap.source,
                "relaxed": relaxed,
                "slack_total": slack_total,
            },
        )
