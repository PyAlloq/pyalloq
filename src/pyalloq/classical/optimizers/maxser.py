"""MAXSER & MAXSER-PR high-dimensional LASSO portfolio optimizers."""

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
from scipy.special import betainc, betaln
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Lasso

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    solve_cvxpy_problem,
)
from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    extract_feature_panel,
)


class MAXSERAllocator(BaseAllocator):
    """
    Ao, Li & Zheng (2019, RFS) MAXSER & Huang, Li & Zheng (2025) MAXSER-PR
    high-dimensional portfolio optimizer.

    Reframes risk-constrained maximum Sharpe ratio optimization as an L1-penalized
    linear regression against an analytically bias-corrected target response r_c,
    optionally integrating cross-sectional feature predictions (MAXSER-PR).
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        target_volatility: float = 0.15,
        use_features: bool = True,
        cv_folds: int = 5,
        l1_grid_size: int = 30,
        l1_reg: float | None = None,
        pr_ridge_alpha: float = 10.0,
        pr_blend: float = 0.5,
        fully_invested: bool = False,
        long_only: bool = False,
        weight_bounds: tuple[float, float]
        | dict[str, tuple[float, float]]
        | None = None,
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
        if target_volatility <= 0.0:
            raise ValueError("`target_volatility` must be strictly positive.")
        if cv_folds < 2:
            raise ValueError("`cv_folds` must be >= 2.")
        if l1_grid_size < 3:
            raise ValueError("`l1_grid_size` must be >= 3.")

        self.target_volatility = float(target_volatility)
        self.use_features = bool(use_features)
        self.cv_folds = int(cv_folds)
        self.l1_grid_size = int(l1_grid_size)
        self.l1_reg = l1_reg
        self.pr_ridge_alpha = float(max(1e-6, pr_ridge_alpha))
        self.pr_blend = float(np.clip(pr_blend, 0.0, 1.0))
        self.fully_invested = bool(fully_invested)
        self.long_only = bool(long_only)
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

    @staticmethod
    def _estimate_theta_hat(R: np.ndarray, mu: np.ndarray) -> float:
        """Bias-corrected Kan-Zhou / Ao-Li-Zheng squared maximum Sharpe estimator."""
        t_len, n_assets = R.shape
        if t_len < 3 or n_assets == 0:
            return 1e-4

        if n_assets < t_len - 2:
            sigma = np.cov(R, rowvar=False, ddof=1)
            if np.ndim(sigma) == 0:
                sigma = np.array([[float(sigma)]], dtype=np.float64)
            sigma = 0.5 * (sigma + sigma.T) + 1e-10 * np.eye(n_assets)
            try:
                inv_sigma_mu = np.linalg.solve(sigma, mu)
                theta_s = float(mu @ inv_sigma_mu)
            except np.linalg.LinAlgError:
                theta_s = 1e-4

            if theta_s <= 1e-12 or not np.isfinite(theta_s):
                return 1e-4

            a = 0.5 * float(n_assets)
            b = 0.5 * float(t_len - n_assets)
            x = theta_s / (1.0 + theta_s)
            ibeta = float(betainc(a, b, x))
            if ibeta > 1e-300:
                log_num = (
                    np.log(2.0)
                    + a * np.log(theta_s)
                    - 0.5 * float(t_len - 2) * np.log(1.0 + theta_s)
                )
                log_den = np.log(float(t_len)) + float(betaln(a, b)) + np.log(ibeta)
                adj = float(np.exp(np.clip(log_num - log_den, -50.0, 20.0)))
            else:
                adj = 0.0

            theta_a = (
                (float(t_len - n_assets - 2) * theta_s - float(n_assets)) / float(t_len)
            ) + adj
            return float(max(theta_a, 1e-4))

        # High-dimensional regime N >= T - 2: Ledoit-Wolf shrinkage covariance
        lw = LedoitWolf(assume_centered=False).fit(R)
        sigma_lw = 0.5 * (lw.covariance_ + lw.covariance_.T) + 1e-10 * np.eye(n_assets)
        inv_sigma_mu = np.linalg.solve(sigma_lw, mu)
        theta_s = max(float(mu @ inv_sigma_mu), 1e-4)
        scale = float(max(t_len - 2, 1)) / float(t_len + n_assets)
        return float(max(theta_s * scale, 1e-4))

    def _has_constraints(self) -> bool:
        return bool(
            self.fully_invested
            or self.long_only
            or self.weight_bounds is not None
            or self.market_neutral
            or self.max_leverage is not None
            or self.max_turnover is not None
            or self.sector_lower
            or self.sector_upper
        )

    def _select_lambda_cv(
        self,
        R: np.ndarray,
        r_c: float,
        sigma_target_daily: float,
    ) -> float:
        if self.l1_reg is not None:
            return float(self.l1_reg)

        t_len, _ = R.shape
        y = np.full(t_len, r_c, dtype=np.float64)
        # sklearn Lasso minimizes (1 / (2*T)) ||y - R w||^2 + alpha ||w||_1
        alpha_max = float(np.max(np.abs(R.T @ y))) / float(max(t_len, 1))
        if alpha_max <= 1e-12 or not np.isfinite(alpha_max):
            return 1e-4

        alphas = np.geomspace(alpha_max * 0.95, alpha_max * 1e-4, self.l1_grid_size)
        n_folds = min(self.cv_folds, max(2, t_len // 5))
        fold_edges = np.linspace(0, t_len, n_folds + 1, dtype=int)

        best_alpha = float(alphas[len(alphas) // 2])
        best_score = float("inf")
        y_norm = max(r_c * r_c, 1e-8)

        for alpha in alphas:
            fold_vols: list[float] = []
            fold_mses: list[float] = []
            for f_idx in range(n_folds):
                v_start, v_end = int(fold_edges[f_idx]), int(fold_edges[f_idx + 1])
                if v_end - v_start < 2:
                    continue
                mask = np.ones(t_len, dtype=bool)
                mask[v_start:v_end] = False
                if np.sum(mask) < 3:
                    continue

                reg = Lasso(
                    alpha=float(alpha), fit_intercept=False, max_iter=5000, tol=1e-6
                )
                reg.fit(R[mask], y[mask])
                w_fold = reg.coef_
                pred_val = R[~mask] @ w_fold
                mse_val = float(np.mean((y[~mask] - pred_val) ** 2))
                vol_val = float(np.std(pred_val, ddof=1)) if len(pred_val) >= 2 else 0.0
                fold_vols.append(vol_val)
                fold_mses.append(mse_val)

            if fold_vols:
                cv_vol = float(np.mean(fold_vols))
                vol_rel_err = abs(cv_vol - sigma_target_daily) / max(
                    sigma_target_daily, 1e-8
                )
                mse_rel = float(np.mean(fold_mses)) / y_norm
                score = vol_rel_err + 0.05 * mse_rel
                if score < best_score:
                    best_score = score
                    best_alpha = float(alpha)

        return best_alpha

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
            standardize=self.standardize,
            allow_empty=True,
        )
        active_assets = panel.active_assets
        n_active = len(active_assets)
        R = panel.returns.to_numpy(dtype=np.float64)
        t_len = R.shape[0]

        if t_len < 3:
            w_eq = np.full(n_active, 1.0 / n_active, dtype=np.float64)
            return OptimizationResult(
                weights=expand_active_weights(w_eq, active_assets, panel.assets),
                status="FALLBACK_INSUFFICIENT_HISTORY",
                name="MAXSERAllocator",
            )

        ann_factor = self._resolve_annualization_factor(panel.returns)
        sigma_period = self.target_volatility / float(np.sqrt(ann_factor))

        mu_hist = np.mean(R, axis=0)
        mode = "maxser"
        R_work = R.copy()

        # MAXSER-PR: integrate cross-sectional feature-predicted returns
        if self.use_features and panel.X_hist.shape[2] > 0:
            k_feat = panel.X_hist.shape[2]
            x_flat = panel.X_hist.reshape(t_len * n_active, k_feat)
            r_flat = R.reshape(t_len * n_active)
            gram = x_flat.T @ x_flat + self.pr_ridge_alpha * float(t_len) * np.eye(
                k_feat
            )
            gamma_hat = np.linalg.solve(gram, x_flat.T @ r_flat)
            mu_pr = panel.X_decision @ gamma_hat
            mu_eff = (1.0 - self.pr_blend) * mu_hist + self.pr_blend * mu_pr
            R_work = (R - mu_hist[None, :]) + mu_eff[None, :]
            mode = "maxser_pr"
        else:
            mu_eff = mu_hist

        theta_hat = self._estimate_theta_hat(R_work, mu_eff)
        r_c = ((1.0 + theta_hat) / float(np.sqrt(theta_hat))) * sigma_period

        alpha_cv = self._select_lambda_cv(
            R_work, r_c=r_c, sigma_target_daily=sigma_period
        )

        status = "OPTIMAL"
        if not self._has_constraints():
            lasso = Lasso(alpha=alpha_cv, fit_intercept=False, max_iter=10000, tol=1e-7)
            lasso.fit(R_work, np.full(t_len, r_c, dtype=np.float64))
            w_active = np.asarray(lasso.coef_, dtype=np.float64)
        else:
            w_var = cp.Variable(n_active)
            # Match sklearn objective scaling: (1 / (2*T)) ||r_c - R w||^2 + alpha ||w||_1
            y_target = np.full(t_len, r_c, dtype=np.float64)
            obj = cp.Minimize(
                0.5 * cp.sum_squares(y_target - R_work @ w_var) / float(t_len)
                + alpha_cv * cp.norm1(w_var)
            )
            eff_bounds: tuple[float, float] | dict[str, tuple[float, float]]
            if self.weight_bounds is not None:
                eff_bounds = self.weight_bounds
            elif self.long_only:
                eff_bounds = (0.0, 1.0)
            else:
                eff_bounds = (-2.0, 2.0)

            cons = build_cvxpy_constraints(
                w_var,
                active_assets,
                data,
                weight_bounds=eff_bounds,
                market_neutral=self.market_neutral,
                fully_invested=self.fully_invested,
                max_leverage=self.max_leverage,
                max_turnover=self.max_turnover,
                current_weights=current_weights,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
            )
            prob = cp.Problem(obj, cons)
            status = solve_cvxpy_problem(prob)
            if w_var.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
                w_active = np.asarray(w_var.value, dtype=np.float64)
            else:
                w_active = (
                    np.zeros(n_active, dtype=np.float64)
                    if self.market_neutral
                    else np.full(n_active, 1.0 / n_active, dtype=np.float64)
                )

        realized_ann_vol = float(np.std(R @ w_active, ddof=1) * np.sqrt(ann_factor))
        weights = expand_active_weights(w_active, active_assets, panel.assets)
        return OptimizationResult(
            weights=weights,
            status=status,
            name="MAXSERAllocator",
            volatility=realized_ann_vol,
            metadata={
                "mode": mode,
                "theta_hat": float(theta_hat),
                "r_c": float(r_c),
                "selected_lambda": float(alpha_cv),
                "target_volatility": float(self.target_volatility),
                "n_nonzero": int(np.sum(np.abs(w_active) > 1e-6)),
            },
        )
