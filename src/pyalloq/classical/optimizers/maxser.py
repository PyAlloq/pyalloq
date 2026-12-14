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

    On the long-only fully-invested simplex (`long_only=True, fully_invested=True`),
    where ||w||_1 == 1 is constant, automatically switches to active-deviation
    Elastic-Net regularization around 1/N (`lambda_1 ||w - 1/N||_1 + lambda_2 ||w - 1/N||_2^2`)
    tuned via constrained K-fold CV so regularization remains effective.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        target_volatility: float = 0.15,
        use_features: bool = True,
        pr_mode: Literal["conditional_mean", "factor_augmented"] = "conditional_mean",
        cv_folds: int = 5,
        l1_grid_size: int = 25,
        l1_reg: float | None = None,
        simplex_l2_ratio: float = 0.25,
        pr_ridge_alpha: float = 0.1,
        pr_blend: float = 0.75,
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
        feature_directions: Mapping[str, int] | None = None,
        standardize: Literal["zscore", "rank", "none"] = "zscore",
    ) -> None:
        super().__init__(tickers or [])
        if target_volatility <= 0.0:
            raise ValueError("`target_volatility` must be strictly positive.")
        if pr_mode not in ("conditional_mean", "factor_augmented"):
            raise ValueError(
                "`pr_mode` must be 'conditional_mean' or 'factor_augmented'."
            )
        if cv_folds < 2:
            raise ValueError("`cv_folds` must be >= 2.")
        if l1_grid_size < 3:
            raise ValueError("`l1_grid_size` must be >= 3.")

        self.target_volatility = float(target_volatility)
        self.use_features = bool(use_features)
        self.pr_mode = pr_mode
        self.cv_folds = int(cv_folds)
        self.l1_grid_size = int(l1_grid_size)
        self.l1_reg = l1_reg
        self.simplex_l2_ratio = float(max(0.0, simplex_l2_ratio))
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
        self.feature_directions = (
            dict(feature_directions) if feature_directions is not None else None
        )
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

    def _is_long_only_simplex(self) -> bool:
        return bool(self.fully_invested and self.long_only and not self.market_neutral)

    def _effective_bounds(self) -> tuple[float, float] | dict[str, tuple[float, float]]:
        if self.weight_bounds is not None:
            return self.weight_bounds
        if self.long_only:
            return (0.0, 1.0)
        return (-2.0, 2.0)

    def _solve_constrained(
        self,
        R_train: np.ndarray,
        r_c: float,
        alpha: float,
        active_assets: list[str],
        data: MarketData,
        current_weights: pd.Series | None,
    ) -> tuple[np.ndarray, str]:
        t_len, n_active = R_train.shape
        w_var = cp.Variable(n_active)
        y_target = np.full(t_len, r_c, dtype=np.float64)
        mse_term = 0.5 * cp.sum_squares(y_target - R_train @ w_var) / float(t_len)

        if self._is_long_only_simplex():
            w_eq = np.full(n_active, 1.0 / n_active, dtype=np.float64)
            diff = w_var - w_eq
            penalty = alpha * (
                cp.norm1(diff) + self.simplex_l2_ratio * cp.sum_squares(diff)
            )
        else:
            penalty = alpha * cp.norm1(w_var)

        cons = build_cvxpy_constraints(
            w_var,
            active_assets,
            data,
            weight_bounds=self._effective_bounds(),
            market_neutral=self.market_neutral,
            fully_invested=self.fully_invested,
            max_leverage=self.max_leverage,
            max_turnover=self.max_turnover,
            current_weights=current_weights,
            sector_mapper=self.sector_mapper,
            sector_lower=self.sector_lower,
            sector_upper=self.sector_upper,
        )
        prob = cp.Problem(cp.Minimize(mse_term + penalty), cons)
        status = solve_cvxpy_problem(prob)
        if w_var.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
            return np.asarray(w_var.value, dtype=np.float64), status

        fallback = (
            np.zeros(n_active, dtype=np.float64)
            if self.market_neutral
            else np.full(n_active, 1.0 / n_active, dtype=np.float64)
        )
        return fallback, status

    def _select_lambda_cv(
        self,
        R: np.ndarray,
        r_c: float,
        sigma_target_daily: float,
        active_assets: list[str],
        data: MarketData,
    ) -> float:
        if self.l1_reg is not None:
            return float(self.l1_reg)

        t_len, n_active = R.shape
        y = np.full(t_len, r_c, dtype=np.float64)
        is_simplex = self._is_long_only_simplex()

        if is_simplex:
            w_eq = np.full(n_active, 1.0 / n_active, dtype=np.float64)
            grad_eq = R.T @ (R @ w_eq - y) / float(max(t_len, 1))
            alpha_max = float(np.max(np.abs(grad_eq)))
        else:
            alpha_max = float(np.max(np.abs(R.T @ y))) / float(max(t_len, 1))

        if alpha_max <= 1e-12 or not np.isfinite(alpha_max):
            return 1e-4

        grid_n = min(self.l1_grid_size, 10) if is_simplex else self.l1_grid_size
        alphas = np.geomspace(alpha_max * 0.95, alpha_max * 1e-4, grid_n)
        n_folds = min(self.cv_folds, max(2, t_len // 8))
        fold_edges = np.linspace(0, t_len, n_folds + 1, dtype=int)

        best_alpha = float(alphas[len(alphas) // 2])
        best_score = float("inf")
        y_norm = max(r_c * r_c, 1e-8)

        for alpha in alphas:
            fold_vols: list[float] = []
            fold_mses: list[float] = []
            fold_sharpes: list[float] = []
            for f_idx in range(n_folds):
                v_start, v_end = int(fold_edges[f_idx]), int(fold_edges[f_idx + 1])
                if v_end - v_start < 3:
                    continue
                mask = np.ones(t_len, dtype=bool)
                mask[v_start:v_end] = False
                if int(np.sum(mask)) < 4:
                    continue

                if is_simplex:
                    w_fold, _ = self._solve_constrained(
                        R[mask],
                        r_c=r_c,
                        alpha=float(alpha),
                        active_assets=active_assets,
                        data=data,
                        current_weights=None,
                    )
                else:
                    reg = Lasso(
                        alpha=float(alpha), fit_intercept=False, max_iter=5000, tol=1e-6
                    )
                    reg.fit(R[mask], y[mask])
                    w_fold = reg.coef_

                pred_val = R[~mask] @ w_fold
                mse_val = float(np.mean((y[~mask] - pred_val) ** 2))
                vol_val = float(np.std(pred_val, ddof=1)) if len(pred_val) >= 2 else 0.0
                mean_val = float(np.mean(pred_val))
                fold_vols.append(vol_val)
                fold_mses.append(mse_val)
                fold_sharpes.append(mean_val / max(vol_val, 1e-6))

            if fold_vols:
                cv_vol = float(np.mean(fold_vols))
                if is_simplex:
                    # On the simplex, maximize out-of-sample risk-adjusted return
                    score = -float(np.mean(fold_sharpes)) + 0.1 * (
                        abs(cv_vol - sigma_target_daily) / max(sigma_target_daily, 1e-8)
                    )
                else:
                    vol_rel_err = abs(cv_vol - sigma_target_daily) / max(
                        sigma_target_daily, 1e-8
                    )
                    mse_rel = float(np.mean(fold_mses)) / y_norm
                    score = vol_rel_err + 0.05 * mse_rel
                if score < best_score:
                    best_score = score
                    best_alpha = float(alpha)

        return best_alpha

    def _fit_pr_signal(
        self, X_hist: np.ndarray, R: np.ndarray, X_decision: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Estimate scale-invariant cross-sectional Ridge slope and out-of-sample PR R^2."""
        t_len, n_active, k_feat = X_hist.shape
        x_flat = X_hist.reshape(t_len * n_active, k_feat)
        r_flat = R.reshape(t_len * n_active)
        norm_factor = float(max(t_len * n_active, 1))
        gram = (x_flat.T @ x_flat) / norm_factor + self.pr_ridge_alpha * np.eye(k_feat)
        gamma_hat = np.linalg.solve(gram, (x_flat.T @ r_flat) / norm_factor)
        mu_pr = X_decision @ gamma_hat

        # K-fold cross-sectional predictive R^2
        n_folds = min(self.cv_folds, max(2, t_len // 10))
        fold_edges = np.linspace(0, t_len, n_folds + 1, dtype=int)
        ss_res = 0.0
        ss_tot = 0.0
        for f_idx in range(n_folds):
            v_start, v_end = int(fold_edges[f_idx]), int(fold_edges[f_idx + 1])
            if v_end - v_start < 2:
                continue
            mask = np.ones(t_len, dtype=bool)
            mask[v_start:v_end] = False
            if int(np.sum(mask)) < 3:
                continue
            xf_tr = X_hist[mask].reshape(-1, k_feat)
            rf_tr = R[mask].reshape(-1)
            nf_tr = float(max(len(rf_tr), 1))
            g_tr = (xf_tr.T @ xf_tr) / nf_tr + self.pr_ridge_alpha * np.eye(k_feat)
            gam_tr = np.linalg.solve(g_tr, (xf_tr.T @ rf_tr) / nf_tr)
            pred_val = np.einsum("tnk,k->tn", X_hist[~mask], gam_tr)
            r_val = R[~mask]
            ss_res += float(np.sum((r_val - pred_val) ** 2))
            ss_tot += float(np.sum(r_val**2))

        pr_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-16 else 0.0
        return gamma_hat, mu_pr, pr_r2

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
        pr_r2: float | None = None
        gamma_hat: np.ndarray | None = None

        if self.use_features and panel.X_hist.shape[2] > 0:
            gamma_hat, mu_pr, pr_r2 = self._fit_pr_signal(
                panel.X_hist, R, panel.X_decision
            )
            mu_eff = (1.0 - self.pr_blend) * mu_hist + self.pr_blend * mu_pr
            if self.pr_mode == "factor_augmented":
                # Scenario 2: decompose R into factor-predicted component and residual
                r_hat_hist = np.einsum("tnk,k->tn", panel.X_hist, gamma_hat)
                R_resid = R - r_hat_hist
                R_work = (R_resid - np.mean(R_resid, axis=0, keepdims=True)) + mu_eff[
                    None, :
                ]
            else:
                R_work = (R - mu_hist[None, :]) + mu_eff[None, :]
            mode = "maxser_pr"
        else:
            mu_eff = mu_hist

        theta_hat = self._estimate_theta_hat(R_work, mu_eff)
        r_c = ((1.0 + theta_hat) / float(np.sqrt(theta_hat))) * sigma_period

        alpha_cv = self._select_lambda_cv(
            R_work,
            r_c=r_c,
            sigma_target_daily=sigma_period,
            active_assets=active_assets,
            data=data,
        )

        status = "OPTIMAL"
        if not self._has_constraints():
            lasso = Lasso(alpha=alpha_cv, fit_intercept=False, max_iter=10000, tol=1e-7)
            lasso.fit(R_work, np.full(t_len, r_c, dtype=np.float64))
            w_active = np.asarray(lasso.coef_, dtype=np.float64)
            # In factor_augmented mode, add direct characteristic factor sleeve scaled to budget
            if (
                self.pr_mode == "factor_augmented"
                and gamma_hat is not None
                and panel.X_decision.shape[1] > 0
            ):
                gram_d = panel.X_decision.T @ panel.X_decision + 1e-4 * np.eye(
                    panel.X_decision.shape[1]
                )
                p_dec = np.linalg.solve(gram_d, panel.X_decision.T).T
                w_fac = p_dec @ gamma_hat
                fac_vol = float(np.std(R @ w_fac, ddof=1))
                if fac_vol > 1e-12:
                    w_fac = w_fac * (sigma_period / fac_vol)
                w_active = 0.5 * w_active + 0.5 * w_fac
        else:
            w_active, status = self._solve_constrained(
                R_work,
                r_c=r_c,
                alpha=alpha_cv,
                active_assets=active_assets,
                data=data,
                current_weights=current_weights,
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
                "pr_mode": self.pr_mode if mode == "maxser_pr" else None,
                "pr_r2": pr_r2,
                "theta_hat": float(theta_hat),
                "r_c": float(r_c),
                "selected_lambda": float(alpha_cv),
                "target_volatility": float(self.target_volatility),
                "simplex_active_regularization": self._is_long_only_simplex(),
                "n_nonzero": int(np.sum(np.abs(w_active) > 1e-6)),
            },
        )
