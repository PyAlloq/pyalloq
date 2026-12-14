"""Characteristic-Managed Projections (OLS / GLS) & Instrumented PCA (IPCA) allocator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from sklearn.covariance import LedoitWolf

from pyalloq.classical.optimizers._constraints import project_weights_onto_constraints
from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    extract_feature_panel,
)
from pyalloq.classical.optimizers.risk_parity import RiskParityAllocator


class FeatureProjectionAllocator(BaseAllocator):
    """
    Characteristic-Managed Hyperplane Projection & Instrumented PCA (IPCA) Allocator.

    References:
    - Fama & MacBeth (1973) cross-sectional OLS/GLS characteristic projections.
    - Kelly, Pruitt & Su (2019, JFE) Instrumented Principal Component Analysis (IPCA).

    Projects the N-dimensional asset space onto a K-dimensional (OLS/GLS) or
    M-dimensional (IPCA) characteristic factor basis P_t, solves a well-conditioned
    low-dimensional allocation over the pure factor returns via `meta_allocator`,
    and maps meta-weights alpha_t back to asset weights via w_t = w_bench + scale * P_t @ alpha_t.
    In IPCA mode, optionally estimates the unrestricted alpha pricing-error intercept
    Gamma_alpha (`include_alpha=True`) alongside dynamic loadings Gamma_beta, plus
    total R^2 and predictive R^2 diagnostics.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        mode: Literal["ols", "gls", "ipca"] = "ols",
        n_factors: int = 3,
        include_alpha: bool = False,
        ridge_reg: float = 1e-4,
        ipca_max_iter: int = 50,
        ipca_tol: float = 1e-6,
        meta_allocator: BaseAllocator | None = None,
        benchmark: Literal["none", "equal", "market_cap"]
        | pd.Series
        | Mapping[str, float] = "none",
        active_scale: float = 1.0,
        enforce_constraints: bool = False,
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
        if mode not in ("ols", "gls", "ipca"):
            raise ValueError("`mode` must be 'ols', 'gls', or 'ipca'.")
        if n_factors < 1:
            raise ValueError("`n_factors` must be >= 1.")

        self.mode = mode
        self.n_factors = int(n_factors)
        self.include_alpha = bool(include_alpha)
        self.ridge_reg = float(max(0.0, ridge_reg))
        self.ipca_max_iter = max(1, int(ipca_max_iter))
        self.ipca_tol = float(ipca_tol)
        self.meta_allocator = meta_allocator
        self.benchmark = benchmark
        self.active_scale = float(active_scale)
        self.enforce_constraints = bool(enforce_constraints)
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
    ) -> np.ndarray | None:
        n = len(active_assets)
        if isinstance(self.benchmark, str):
            if self.benchmark == "none":
                return None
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
                f"Unsupported benchmark '{self.benchmark}'. Use 'none', 'equal', 'market_cap', or Series/dict."
            )

        ser = pd.Series(self.benchmark, dtype=float).reindex(active_assets).fillna(0.0)
        vals = ser.to_numpy(dtype=np.float64)
        total = float(np.sum(vals))
        if abs(total) > 1e-12:
            return vals / total
        return np.full(n, 1.0 / n, dtype=np.float64)

    def _solve_ols_basis(self, X: np.ndarray) -> np.ndarray:
        """P = X (X^T X + reg I)^-1 of shape (N, K)."""
        k = X.shape[1]
        gram = X.T @ X + self.ridge_reg * np.eye(k, dtype=np.float64)
        return np.linalg.solve(gram, X.T).T

    def _solve_gls_basis(self, X: np.ndarray, sigma_inv: np.ndarray) -> np.ndarray:
        """P = Sigma^-1 X (X^T Sigma^-1 X + reg I)^-1 of shape (N, K)."""
        k = X.shape[1]
        sinv_x = sigma_inv @ X
        gram = X.T @ sinv_x + self.ridge_reg * np.eye(k, dtype=np.float64)
        return np.linalg.solve(gram, sinv_x.T).T

    def _fit_ipca(
        self, X_hist: np.ndarray, R: np.ndarray, n_latents: int
    ) -> tuple[np.ndarray, np.ndarray | None, float, float]:
        """
        Kelly, Pruitt & Su (2019) Alternating Least Squares for Gamma_beta in R^{K x M}
        and optional unrestricted alpha intercept Gamma_alpha in R^K.

        Returns (gamma_beta, gamma_alpha, total_r2, predictive_r2).
        """
        t_len, n_assets, k_feat = X_hist.shape
        m = min(n_latents, k_feat, max(n_assets - 1, 1))
        if m <= 0:
            return np.eye(k_feat, dtype=np.float64), None, 0.0, 0.0

        Z = np.einsum("tnk,tn->tk", X_hist, R) / float(max(n_assets, 1))
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        gamma_beta = vt[:m].T  # (K, M)
        gamma_alpha = np.zeros(k_feat, dtype=np.float64) if self.include_alpha else None

        xtx_all = [X_hist[t].T @ X_hist[t] for t in range(t_len)]
        xtr_all = [X_hist[t].T @ R[t] for t in range(t_len)]

        F_mat = np.zeros((t_len, m), dtype=np.float64)
        for _ in range(self.ipca_max_iter):
            # 1. Update latent factors f_t given (Gamma_alpha, Gamma_beta)
            for t in range(t_len):
                rhs_f = xtr_all[t]
                if gamma_alpha is not None:
                    rhs_f = rhs_f - xtx_all[t] @ gamma_alpha
                xtx_g = gamma_beta.T @ xtx_all[
                    t
                ] @ gamma_beta + self.ridge_reg * np.eye(m)
                F_mat[t] = np.linalg.solve(xtx_g, gamma_beta.T @ rhs_f)

            # 2. Update [Gamma_alpha, Gamma_beta] via Kronecker linear system
            if gamma_alpha is not None:
                dim_f = m + 1
                lhs = self.ridge_reg * np.eye(k_feat * dim_f, dtype=np.float64)
                rhs = np.zeros((k_feat, dim_f), dtype=np.float64)
                for t in range(t_len):
                    ft_aug = np.concatenate([np.array([1.0]), F_mat[t]])
                    lhs += np.kron(np.outer(ft_aug, ft_aug), xtx_all[t])
                    rhs += np.outer(xtr_all[t], ft_aug)
                vec_g = np.linalg.solve(lhs, rhs.reshape(-1, order="F"))
                g_aug = vec_g.reshape((k_feat, dim_f), order="F")
                gamma_alpha_new = g_aug[:, 0]
                gamma_raw = g_aug[:, 1:]
            else:
                lhs = self.ridge_reg * np.eye(k_feat * m, dtype=np.float64)
                rhs = np.zeros((k_feat, m), dtype=np.float64)
                for t in range(t_len):
                    ft = F_mat[t]
                    lhs += np.kron(np.outer(ft, ft), xtx_all[t])
                    rhs += np.outer(xtr_all[t], ft)
                vec_g = np.linalg.solve(lhs, rhs.reshape(-1, order="F"))
                gamma_raw = vec_g.reshape((k_feat, m), order="F")
                gamma_alpha_new = None

            q_mat, _ = np.linalg.qr(gamma_raw)
            for j in range(m):
                col = q_mat[:, j]
                idx_max = int(np.argmax(np.abs(col)))
                if col[idx_max] < 0.0:
                    q_mat[:, j] = -col

            diff = float(np.linalg.norm(q_mat - gamma_beta, ord="fro"))
            gamma_beta = q_mat
            if gamma_alpha_new is not None:
                diff = max(diff, float(np.linalg.norm(gamma_alpha_new - gamma_alpha)))  # type: ignore[operator]
                gamma_alpha = gamma_alpha_new
            if diff <= self.ipca_tol:
                break

        # Final factor update after orthonormalization
        for t in range(t_len):
            rhs_f = xtr_all[t]
            if gamma_alpha is not None:
                rhs_f = rhs_f - xtx_all[t] @ gamma_alpha
            xtx_g = gamma_beta.T @ xtx_all[t] @ gamma_beta + self.ridge_reg * np.eye(m)
            F_mat[t] = np.linalg.solve(xtx_g, gamma_beta.T @ rhs_f)

        # Compute Total R^2 and Predictive R^2
        f_mean = np.mean(F_mat, axis=0)
        ss_tot = float(np.sum(R**2))
        if ss_tot > 1e-16:
            r_hat_total = np.einsum("tnk,km,tm->tn", X_hist, gamma_beta, F_mat)
            r_hat_pred = np.einsum("tnk,km,m->tn", X_hist, gamma_beta, f_mean)
            if gamma_alpha is not None:
                alpha_term = np.einsum("tnk,k->tn", X_hist, gamma_alpha)
                r_hat_total = r_hat_total + alpha_term
                r_hat_pred = r_hat_pred + alpha_term
            total_r2 = 1.0 - float(np.sum((R - r_hat_total) ** 2)) / ss_tot
            predictive_r2 = 1.0 - float(np.sum((R - r_hat_pred) ** 2)) / ss_tot
        else:
            total_r2, predictive_r2 = 0.0, 0.0

        return gamma_beta, gamma_alpha, total_r2, predictive_r2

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
        k_feat = len(panel.feature_names)
        w_bench = self._resolve_benchmark_weights(data, active_assets)

        if k_feat == 0 or panel.X_hist.shape[2] == 0 or len(panel.returns) < 2:
            if w_bench is not None:
                w_eq = w_bench
            elif self.market_neutral:
                w_eq = np.zeros(n_active, dtype=np.float64)
            else:
                w_eq = np.full(n_active, 1.0 / n_active, dtype=np.float64)
            return OptimizationResult(
                weights=expand_active_weights(w_eq, active_assets, panel.assets),
                status="FALLBACK_NO_FEATURES",
                name="FeatureProjectionAllocator",
            )

        R = panel.returns.to_numpy(dtype=np.float64)
        t_len = R.shape[0]
        ann_factor = self._resolve_annualization_factor(panel.returns)

        gamma_ipca: np.ndarray | None = None
        gamma_alpha: np.ndarray | None = None
        total_r2: float | None = None
        predictive_r2: float | None = None

        if self.mode == "ols":
            factor_names = list(panel.feature_names)
            factor_rets = np.zeros((t_len, k_feat), dtype=np.float64)
            for t in range(t_len):
                p_t = self._solve_ols_basis(panel.X_hist[t])
                factor_rets[t] = p_t.T @ R[t]
            P_decision = self._solve_ols_basis(panel.X_decision)
        elif self.mode == "gls":
            factor_names = list(panel.feature_names)
            if cov_matrix is not None:
                sigma_est = (
                    cov_matrix.reindex(index=active_assets, columns=active_assets)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
            else:
                lw = LedoitWolf(assume_centered=False).fit(R)
                sigma_est = lw.covariance_
            sigma_est = 0.5 * (sigma_est + sigma_est.T) + 1e-6 * np.eye(n_active)
            sigma_inv = np.linalg.inv(sigma_est)

            factor_rets = np.zeros((t_len, k_feat), dtype=np.float64)
            for t in range(t_len):
                p_t = self._solve_gls_basis(panel.X_hist[t], sigma_inv)
                factor_rets[t] = p_t.T @ R[t]
            P_decision = self._solve_gls_basis(panel.X_decision, sigma_inv)
        else:  # ipca
            gamma_ipca, gamma_alpha, total_r2, predictive_r2 = self._fit_ipca(
                panel.X_hist, R, self.n_factors
            )
            m_latents = gamma_ipca.shape[1]
            factor_names = [f"ipca_factor_{j + 1}" for j in range(m_latents)]
            factor_rets = np.zeros((t_len, m_latents), dtype=np.float64)
            for t in range(t_len):
                b_t = panel.X_hist[t] @ gamma_ipca
                p_t = self._solve_ols_basis(b_t)
                factor_rets[t] = p_t.T @ R[t]
            B_dec = panel.X_decision @ gamma_ipca
            P_decision = self._solve_ols_basis(B_dec)

        f_df = pd.DataFrame(
            factor_rets, index=panel.returns.index, columns=factor_names
        )
        f_df_clipped = f_df.clip(lower=-0.95)
        f_prices = 100.0 * (1.0 + f_df_clipped).cumprod()
        factor_md = MarketData(assets=factor_names, prices=f_prices)
        factor_cov = pd.DataFrame(
            np.cov(factor_rets, rowvar=False, ddof=1) * ann_factor
            if len(factor_names) > 1
            else np.array([[float(np.var(factor_rets, ddof=1) * ann_factor)]]),
            index=factor_names,
            columns=factor_names,
        )
        factor_cov = factor_cov + 1e-8 * np.eye(len(factor_names))
        factor_mu = pd.Series(
            np.mean(factor_rets, axis=0) * ann_factor, index=factor_names
        )

        meta = self.meta_allocator or RiskParityAllocator(tickers=factor_names)
        meta_res = meta.allocate(
            factor_md,
            cov_matrix=factor_cov,
            expected_returns=factor_mu,
        )
        alpha_vec = (
            meta_res.weights.reindex(factor_names)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        if (
            not np.all(np.isfinite(alpha_vec))
            or float(np.sum(np.abs(alpha_vec))) <= 1e-12
        ):
            alpha_vec = np.full(
                len(factor_names), 1.0 / len(factor_names), dtype=np.float64
            )

        active_tilt = P_decision @ alpha_vec
        if gamma_alpha is not None and float(np.linalg.norm(gamma_alpha)) > 1e-12:
            p_ols_dec = self._solve_ols_basis(panel.X_decision)
            alpha_sleeve = p_ols_dec @ gamma_alpha
            norm_s = float(np.sum(np.abs(alpha_sleeve)))
            if norm_s > 1e-12:
                active_tilt = active_tilt + (alpha_sleeve / norm_s) * 0.25

        if w_bench is not None:
            w_raw = w_bench + self.active_scale * active_tilt
        else:
            w_raw = self.active_scale * active_tilt

        status = meta_res.status

        if self.enforce_constraints:
            w_active, status = project_weights_onto_constraints(
                w_raw,
                active_assets,
                data,
                weight_bounds=self.weight_bounds,
                market_neutral=self.market_neutral,
                fully_invested=not self.market_neutral,
                max_leverage=self.max_leverage,
                max_turnover=self.max_turnover,
                current_weights=current_weights,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
            )
        else:
            w_active = w_raw

        weights = expand_active_weights(w_active, active_assets, panel.assets)
        meta_dict: dict[str, Any] = {
            "mode": self.mode,
            "factor_names": factor_names,
            "meta_weights": pd.Series(alpha_vec, index=factor_names, dtype=float),
            "projection_matrix": pd.DataFrame(
                P_decision, index=active_assets, columns=factor_names
            ),
            "enforce_constraints": self.enforce_constraints,
            "benchmark_used": w_bench is not None,
        }
        if gamma_ipca is not None:
            meta_dict["gamma"] = pd.DataFrame(
                gamma_ipca, index=panel.feature_names, columns=factor_names
            )
            meta_dict["total_r2"] = total_r2
            meta_dict["predictive_r2"] = predictive_r2
        if gamma_alpha is not None:
            meta_dict["gamma_alpha"] = pd.Series(
                gamma_alpha, index=panel.feature_names, dtype=float
            )

        return OptimizationResult(
            weights=weights,
            status=status,
            name="FeatureProjectionAllocator",
            metadata=meta_dict,
        )
