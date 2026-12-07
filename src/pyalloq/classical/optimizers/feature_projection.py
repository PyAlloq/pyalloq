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
    and maps meta-weights alpha_t back to asset weights via w_t = P_t @ alpha_t.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        mode: Literal["ols", "gls", "ipca"] = "ols",
        n_factors: int = 3,
        ridge_reg: float = 1e-4,
        ipca_max_iter: int = 50,
        ipca_tol: float = 1e-6,
        meta_allocator: BaseAllocator | None = None,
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
        self.ridge_reg = float(max(0.0, ridge_reg))
        self.ipca_max_iter = max(1, int(ipca_max_iter))
        self.ipca_tol = float(ipca_tol)
        self.meta_allocator = meta_allocator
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
        self.standardize: Literal["zscore", "rank", "none"] = standardize
        self.include_macro_interactions = bool(include_macro_interactions)
        self.macro_keys = list(macro_keys) if macro_keys is not None else None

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

    def _fit_ipca_gamma(
        self, X_hist: np.ndarray, R: np.ndarray, n_latents: int
    ) -> np.ndarray:
        """
        Kelly, Pruitt & Su (2019) Alternating Least Squares for Gamma in R^{K x M}
        with orthonormal columns.
        """
        t_len, n_assets, k_feat = X_hist.shape
        m = min(n_latents, k_feat, max(n_assets - 1, 1))
        if m <= 0:
            return np.eye(k_feat, dtype=np.float64)

        # Initialize Gamma via SVD of characteristic-managed portfolios Z_t = X_t^T r_t / N
        Z = np.einsum("tnk,tn->tk", X_hist, R) / float(max(n_assets, 1))
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        gamma = vt[:m].T  # (K, M)

        xtx_all = [X_hist[t].T @ X_hist[t] for t in range(t_len)]
        xtr_all = [X_hist[t].T @ R[t] for t in range(t_len)]

        for _ in range(self.ipca_max_iter):
            # 1. Update latent factors f_t given Gamma
            f_list = []
            for t in range(t_len):
                xtx_g = gamma.T @ xtx_all[t] @ gamma + self.ridge_reg * np.eye(m)
                f_t = np.linalg.solve(xtx_g, gamma.T @ xtr_all[t])
                f_list.append(f_t)
            F_mat = np.vstack(f_list)  # (T, M)

            # 2. Update Gamma given {f_t} via Kronecker linear system
            lhs = self.ridge_reg * np.eye(k_feat * m, dtype=np.float64)
            rhs = np.zeros((k_feat, m), dtype=np.float64)
            for t in range(t_len):
                ft = F_mat[t]
                lhs += np.kron(np.outer(ft, ft), xtx_all[t])
                rhs += np.outer(xtr_all[t], ft)

            vec_gamma = np.linalg.solve(lhs, rhs.reshape(-1, order="F"))
            gamma_raw = vec_gamma.reshape((k_feat, m), order="F")

            # Orthonormalize columns via SVD polar/QR and fix deterministic sign
            q_mat, _ = np.linalg.qr(gamma_raw)
            for j in range(m):
                col = q_mat[:, j]
                idx_max = int(np.argmax(np.abs(col)))
                if col[idx_max] < 0.0:
                    q_mat[:, j] = -col

            diff = float(np.linalg.norm(q_mat - gamma, ord="fro"))
            gamma = q_mat
            if diff <= self.ipca_tol:
                break

        return gamma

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
            include_macro_interactions=self.include_macro_interactions,
            macro_keys=self.macro_keys,
            allow_empty=True,
        )
        active_assets = panel.active_assets
        n_active = len(active_assets)
        k_feat = len(panel.feature_names)

        if k_feat == 0 or len(panel.returns) < 2:
            w_eq = (
                np.zeros(n_active, dtype=np.float64)
                if self.market_neutral
                else np.full(n_active, 1.0 / n_active, dtype=np.float64)
            )
            return OptimizationResult(
                weights=expand_active_weights(w_eq, active_assets, panel.assets),
                status="FALLBACK_NO_FEATURES",
                name="FeatureProjectionAllocator",
            )

        R = panel.returns.to_numpy(dtype=np.float64)
        t_len = R.shape[0]
        ann_factor = self._resolve_annualization_factor(panel.returns)

        gamma_ipca: np.ndarray | None = None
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
            gamma_ipca = self._fit_ipca_gamma(panel.X_hist, R, self.n_factors)
            m_latents = gamma_ipca.shape[1]
            factor_names = [f"ipca_factor_{j + 1}" for j in range(m_latents)]
            factor_rets = np.zeros((t_len, m_latents), dtype=np.float64)
            for t in range(t_len):
                b_t = panel.X_hist[t] @ gamma_ipca
                p_t = self._solve_ols_basis(b_t)
                factor_rets[t] = p_t.T @ R[t]
            B_dec = panel.X_decision @ gamma_ipca
            P_decision = self._solve_ols_basis(B_dec)

        # Build well-conditioned K x K (or M x M) factor MarketData for meta_allocator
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

        w_raw = P_decision @ alpha_vec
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
        }
        if gamma_ipca is not None:
            meta_dict["gamma"] = pd.DataFrame(
                gamma_ipca, index=panel.feature_names, columns=factor_names
            )

        return OptimizationResult(
            weights=weights,
            status=status,
            name="FeatureProjectionAllocator",
            metadata=meta_dict,
        )
