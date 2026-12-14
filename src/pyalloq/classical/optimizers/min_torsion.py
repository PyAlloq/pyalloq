"""Meucci's Minimum Torsion Bets & Effective Number of Bets (ENB) allocator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal, cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from scipy.optimize import minimize

from pyalloq.classical.optimizers._constraints import (
    _resolve_sector_mapper,
    project_weights_onto_constraints,
    resolve_weight_bounds,
)
from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    extract_feature_panel,
    resolve_active_assets,
)


def compute_minimum_torsion(
    cov_matrix: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> np.ndarray:
    """
    Compute Meucci, Santangelo & Deguest (2015) Minimum Torsion matrix t_MT
    such that t_MT @ Sigma @ t_MT^T is diagonal and t_MT is closest to identity.
    """
    sigma = np.asarray(cov_matrix, dtype=np.float64)
    sigma = 0.5 * (sigma + sigma.T)
    k = sigma.shape[0]
    if k == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if k == 1:
        return np.ones((1, 1), dtype=np.float64)

    vols = np.sqrt(np.maximum(np.diag(sigma), 1e-12))
    inv_vols = 1.0 / vols
    corr = sigma * np.outer(inv_vols, inv_vols)
    corr = 0.5 * (corr + corr.T)

    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-10)
    c_sqrt = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
    c_inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T

    d = np.ones(k, dtype=np.float64)
    pi = np.eye(k, dtype=np.float64)
    for _ in range(max_iter):
        u_mat = d[:, None] * c_sqrt
        u_svd, _, vt_svd = np.linalg.svd(u_mat, full_matrices=False)
        pi = u_svd @ vt_svd
        d_new = np.diag(pi @ c_sqrt)
        if np.max(np.abs(d_new - d)) <= tol:
            d = d_new
            break
        d = d_new

    signs = np.where(d >= 0.0, 1.0, -1.0)
    d = d * signs
    pi = signs[:, None] * pi

    t_corr = (d[:, None] * pi) @ c_inv_sqrt
    t_mt = (vols[:, None] * t_corr) * inv_vols[None, :]
    return np.asarray(t_mt, dtype=np.float64)


def _compute_tracking_errors(
    t_mt: np.ndarray, cov_matrix: np.ndarray
) -> tuple[float, float, float]:
    """Compare normalized tracking error of Minimum Torsion vs ZCA and PCA whitening."""
    sigma = 0.5 * (cov_matrix + cov_matrix.T)
    k = sigma.shape[0]
    if k <= 1:
        return 0.0, 0.0, 0.0

    vols = np.sqrt(np.maximum(np.diag(sigma), 1e-12))
    inv_vols = 1.0 / vols
    corr = sigma * np.outer(inv_vols, inv_vols)
    corr = 0.5 * (corr + corr.T)

    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-10)

    # ZCA whitening (d = 1, pi = I): t_ZCA = D_sigma C^{-1/2} D_sigma^{-1}
    c_inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
    t_zca = (vols[:, None] * c_inv_sqrt) * inv_vols[None, :]

    # PCA whitening (descending eigenvalues): t_PCA = D_sigma Lambda^{-1/2} V^T D_sigma^{-1}
    order = np.argsort(eigvals)[::-1]
    ev_desc = eigvals[order]
    vec_desc = eigvecs[:, order]
    for j in range(k):
        col = vec_desc[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            vec_desc[:, j] = -col
    t_pca = (
        vols[:, None] * ((1.0 / np.sqrt(ev_desc))[:, None] * vec_desc.T)
    ) * inv_vols[None, :]

    def _te(t_mat: np.ndarray) -> float:
        diff = (inv_vols[:, None] * (t_mat - np.eye(k))) * vols[None, :]
        val = float(np.trace(diff @ corr @ diff.T)) / float(k)
        return float(np.sqrt(max(val, 0.0)))

    return _te(t_mt), _te(t_zca), _te(t_pca)


class MinTorsionENBAllocator(BaseAllocator):
    """
    Meucci, Santangelo & Deguest (2015) Minimum Torsion Effective Number of Bets (ENB)
    portfolio optimizer.

    Rotates correlated assets or factor/feature exposures into minimally perturbed
    uncorrelated torsion bets and maximizes the diversification entropy:
        N_Ent(w) = exp(-sum_k d_k(w) ln d_k(w))

    Supports 4 factor sources:
    - Direct `(T, K)` `factor_returns` DataFrame
    - Explicit `(N, K)` `factor_loadings`
    - 3D time-varying feature panel `X_hist` (computing causal time-varying factor returns)
    - 2D cross-sectional feature snapshot `(N, K)` or raw asset covariance (`factor_source="assets"`)

    When `include_residual_bet=True` and `K < N`, accounts for unexplained idiosyncratic
    residual risk alongside the K torsion bets so ENB cannot over-concentrate in residual noise.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        factor_source: Literal["auto", "assets", "features"] = "auto",
        factor_loadings: pd.DataFrame | np.ndarray | None = None,
        factor_returns: pd.DataFrame | None = None,
        include_residual_bet: bool = True,
        feature_directions: Mapping[str, int] | None = None,
        n_restarts: int = 5,
        ridge_reg: float = 1e-5,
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
        seed: int = 42,
    ) -> None:
        super().__init__(tickers or [])
        if factor_source not in ("auto", "assets", "features"):
            raise ValueError("`factor_source` must be 'auto', 'assets', or 'features'.")
        self.factor_source = factor_source
        self.factor_loadings = factor_loadings
        self.factor_returns = factor_returns
        self.include_residual_bet = bool(include_residual_bet)
        self.feature_directions = (
            dict(feature_directions) if feature_directions is not None else None
        )
        self.n_restarts = max(1, int(n_restarts))
        self.ridge_reg = float(ridge_reg)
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
        self.seed = int(seed)

    def _build_slsqp_constraints(
        self,
        active_assets: list[str],
        data: MarketData,
        current_weights: pd.Series | None,
    ) -> list[dict[str, Any]]:
        cons: list[dict[str, Any]] = []
        if self.market_neutral:
            cons.append({"type": "eq", "fun": lambda w: float(np.sum(w))})
            lev = self.max_leverage if self.max_leverage is not None else 1.0
            cons.append(
                {"type": "ineq", "fun": lambda w, L=lev: float(L - np.sum(np.abs(w)))}
            )
        else:
            cons.append({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)})
            if self.max_leverage is not None:
                lev = float(self.max_leverage)
                cons.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, L=lev: float(L - np.sum(np.abs(w))),
                    }
                )

        if self.max_turnover is not None and current_weights is not None:
            w_prev = (
                current_weights.reindex(active_assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            tol_to = float(self.max_turnover)
            cons.append(
                {
                    "type": "ineq",
                    "fun": lambda w, wp=w_prev, mt=tol_to: float(
                        mt - np.sum(np.abs(w - wp))
                    ),
                }
            )

        if self.sector_lower or self.sector_upper:
            mapper = _resolve_sector_mapper(active_assets, data, self.sector_mapper)
            if mapper is not None:
                if self.sector_lower:
                    for sector, min_w in self.sector_lower.items():
                        mask = (mapper == sector).to_numpy(dtype=bool)
                        if np.any(mask):
                            cons.append(
                                {
                                    "type": "ineq",
                                    "fun": lambda w, m=mask, b=float(min_w): float(
                                        np.sum(w[m]) - b
                                    ),
                                }
                            )
                if self.sector_upper:
                    for sector, max_w in self.sector_upper.items():
                        mask = (mapper == sector).to_numpy(dtype=bool)
                        if np.any(mask):
                            cons.append(
                                {
                                    "type": "ineq",
                                    "fun": lambda w, m=mask, b=float(max_w): float(
                                        b - np.sum(w[m])
                                    ),
                                }
                            )
        return cons

    @staticmethod
    def _project_psd(mat: np.ndarray, floor: float = 0.0) -> np.ndarray:
        sym = 0.5 * (mat + mat.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, floor)
        res = (eigvecs * eigvals) @ eigvecs.T
        return 0.5 * (res + res.T)

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        features: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        all_assets, active_assets, _ = resolve_active_assets(
            data, cov_matrix=cov_matrix, tickers=self.tickers, features=features
        )
        n_assets = len(active_assets)

        returns_df = data.prices[active_assets].pct_change().dropna()
        ann_factor = self._resolve_annualization_factor(returns_df)

        if cov_matrix is not None:
            sigma_assets = (
                cov_matrix.reindex(index=active_assets, columns=active_assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        else:
            sigma_assets = (
                returns_df.cov().fillna(0.0).to_numpy(dtype=np.float64) * ann_factor
            )
        sigma_assets = 0.5 * (sigma_assets + sigma_assets.T) + 1e-8 * np.eye(n_assets)

        used_source = "assets"
        factor_names: list[str] = list(active_assets)
        B_mat: np.ndarray | None = None
        F_hist_df: pd.DataFrame | None = None

        if self.factor_returns is not None and not self.factor_returns.empty:
            aligned_f = self.factor_returns.reindex(returns_df.index).dropna()
            if len(aligned_f) >= 2:
                F_hist_df = aligned_f.astype(np.float64)
                factor_names = [str(c) for c in F_hist_df.columns]
                R_sub = returns_df.reindex(F_hist_df.index).to_numpy(dtype=np.float64)
                F_sub = F_hist_df.to_numpy(dtype=np.float64)
                F_c = F_sub - np.mean(F_sub, axis=0, keepdims=True)
                R_c = R_sub - np.mean(R_sub, axis=0, keepdims=True)
                k_f = F_sub.shape[1]
                ftf = F_c.T @ F_c + self.ridge_reg * np.eye(k_f)
                B_mat = np.linalg.solve(ftf, F_c.T @ R_c).T  # (N, K)
                used_source = "factor_returns"

        if B_mat is None and self.factor_loadings is not None:
            if isinstance(self.factor_loadings, pd.DataFrame):
                B_mat = (
                    self.factor_loadings.reindex(index=active_assets)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                factor_names = [str(c) for c in self.factor_loadings.columns]
            else:
                B_mat = np.asarray(self.factor_loadings, dtype=np.float64)
                factor_names = [f"factor_{i}" for i in range(B_mat.shape[1])]
            used_source = "factor_loadings"

        X_hist_panel: np.ndarray | None = None
        if B_mat is None and self.factor_source in ("auto", "features"):
            try:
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
                k_feat = len(panel.feature_names)
                if (self.factor_source == "features" and k_feat >= 1) or (
                    self.factor_source == "auto" and k_feat >= 2
                ):
                    B_mat = panel.X_decision
                    factor_names = list(panel.feature_names)
                    used_source = "features"
                    if panel.X_hist.shape[2] == k_feat and panel.X_hist.shape[0] >= 2:
                        X_hist_panel = panel.X_hist
            except (ValueError, KeyError):
                B_mat = None

        sigma_resid: np.ndarray | None = None
        if (
            B_mat is not None
            and B_mat.shape == (n_assets, B_mat.shape[1])
            and B_mat.shape[1] >= 1
        ):
            k_factors = B_mat.shape[1]
            R_mat = returns_df.to_numpy(dtype=np.float64)
            if F_hist_df is not None:
                F_arr = F_hist_df.to_numpy(dtype=np.float64)
                sigma_factor = np.cov(F_arr, rowvar=False) * ann_factor
                resid_mat = (
                    returns_df.reindex(F_hist_df.index).to_numpy(dtype=np.float64)
                    - F_arr @ B_mat.T
                )
            elif X_hist_panel is not None:
                # Causal time-varying cross-sectional factor returns f_t = (X_t^T X_t + reg I)^-1 X_t^T r_t
                t_len = R_mat.shape[0]
                f_series = np.zeros((t_len, k_factors), dtype=np.float64)
                resid_mat = np.zeros_like(R_mat)
                eye_k = self.ridge_reg * np.eye(k_factors)
                for t in range(t_len):
                    Xt = X_hist_panel[t]
                    ft = np.linalg.solve(Xt.T @ Xt + eye_k, Xt.T @ R_mat[t])
                    f_series[t] = ft
                    resid_mat[t] = R_mat[t] - Xt @ ft
                sigma_factor = np.cov(f_series, rowvar=False) * ann_factor
            elif len(R_mat) >= 2:
                btb = B_mat.T @ B_mat + self.ridge_reg * np.eye(k_factors)
                proj = np.linalg.solve(btb, B_mat.T).T
                F_hist = R_mat @ proj
                sigma_factor = np.cov(F_hist, rowvar=False) * ann_factor
                resid_mat = R_mat - F_hist @ B_mat.T
            else:
                btb = B_mat.T @ B_mat + self.ridge_reg * np.eye(k_factors)
                proj = np.linalg.solve(btb, B_mat.T).T
                sigma_factor = proj.T @ sigma_assets @ proj
                resid_mat = np.zeros((0, n_assets), dtype=np.float64)

            if np.ndim(sigma_factor) == 0:
                sigma_factor = np.array([[float(sigma_factor)]], dtype=np.float64)
            sigma_factor = 0.5 * (sigma_factor + sigma_factor.T) + 1e-8 * np.eye(
                k_factors
            )

            t_mt = compute_minimum_torsion(sigma_factor)
            te_mt, te_zca, te_pca = _compute_tracking_errors(t_mt, sigma_factor)
            t_inv = np.linalg.inv(t_mt)
            M = B_mat @ t_inv  # (N, K)
            torsion_cov = t_mt @ sigma_factor @ t_mt.T

            if self.include_residual_bet and k_factors < n_assets:
                if resid_mat.shape[0] >= 2:
                    raw_resid = np.cov(resid_mat, rowvar=False) * ann_factor
                else:
                    raw_resid = sigma_assets - B_mat @ sigma_factor @ B_mat.T
                sigma_resid = self._project_psd(raw_resid, floor=0.0)
                if float(np.trace(sigma_resid)) <= 1e-12:
                    sigma_resid = None
        else:
            used_source = "assets"
            factor_names = list(active_assets)
            t_mt = compute_minimum_torsion(sigma_assets)
            te_mt, te_zca, te_pca = _compute_tracking_errors(t_mt, sigma_assets)
            t_inv = np.linalg.inv(t_mt)
            M = t_inv  # (N, N)
            torsion_cov = t_mt @ sigma_assets @ t_mt.T

        bet_vars = np.maximum(np.diag(torsion_cov), 1e-12)
        t_fro = float(np.linalg.norm(torsion_cov, ord="fro"))
        off_fro = float(
            np.linalg.norm(torsion_cov - np.diag(np.diag(torsion_cov)), ord="fro")
        )
        diag_err = off_fro / max(t_fro, 1e-12)

        def _compute_shares(
            w: np.ndarray,
        ) -> tuple[np.ndarray, float, np.ndarray, float]:
            b = M.T @ w
            v_sys = (b**2) * bet_vars
            if sigma_resid is not None:
                v_res = max(float(w @ sigma_resid @ w), 0.0)
                v_all = np.append(v_sys, v_res)
            else:
                v_all = v_sys
            total_v = float(np.sum(v_all))
            if total_v <= 1e-16:
                d_eq = np.full(len(v_all), 1.0 / len(v_all), dtype=np.float64)
                return b, 0.0, d_eq, 0.0
            d = v_all / total_v
            return b, v_res if sigma_resid is not None else 0.0, d, total_v

        def neg_entropy(w: np.ndarray) -> float:
            _, _, d, total_v = _compute_shares(w)
            if total_v <= 1e-16:
                return 0.0
            d_safe = np.maximum(d, 1e-16)
            return float(np.sum(d * np.log(d_safe)))

        def neg_entropy_grad(w: np.ndarray) -> np.ndarray:
            b, _, d, total_v = _compute_shares(w)
            if total_v <= 1e-16:
                return np.zeros_like(w)
            d_safe = np.maximum(d, 1e-16)
            log_d = np.log(d_safe)
            h_val = float(np.sum(d * log_d))
            grad_b = bet_vars * b * (log_d[: len(bet_vars)] - h_val)
            grad_w = (2.0 / total_v) * (M @ grad_b)
            if sigma_resid is not None:
                grad_w += (2.0 / total_v) * (log_d[-1] - h_val) * (sigma_resid @ w)
            return np.asarray(grad_w, dtype=np.float64)

        lb, ub = resolve_weight_bounds(
            active_assets,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
        )
        bounds: list[tuple[float, float]] = [
            (float(low), float(high)) for low, high in zip(lb, ub)
        ]
        cons = self._build_slsqp_constraints(active_assets, data, current_weights)

        starts: list[np.ndarray] = []
        if self.market_neutral:
            w_zero = np.zeros(n_assets, dtype=np.float64)
            if n_assets >= 2:
                w_zero[0] = 0.25
                w_zero[-1] = -0.25
            starts.append(w_zero)
        else:
            starts.append(np.full(n_assets, 1.0 / n_assets, dtype=np.float64))
            inv_v = 1.0 / np.sqrt(np.maximum(np.diag(sigma_assets), 1e-8))
            starts.append(inv_v / np.sum(inv_v))

        rng = np.random.default_rng(self.seed)
        while len(starts) < self.n_restarts:
            if self.market_neutral:
                raw = rng.normal(0.0, 0.2, size=n_assets)
            else:
                raw = rng.dirichlet(np.ones(n_assets))
            w_proj, _ = project_weights_onto_constraints(
                raw,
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
            starts.append(w_proj)

        best_w = starts[0]
        best_h = float("inf")
        best_success = False

        for w0 in starts:
            w0_clipped = np.asarray(np.clip(w0, lb, ub), dtype=np.float64)
            res = minimize(
                fun=cast(Any, neg_entropy),
                x0=w0_clipped,
                method="SLSQP",
                jac=cast(Any, neg_entropy_grad),
                bounds=bounds,
                constraints=cast(Any, cons),
                options={"ftol": 1e-10, "maxiter": 400},
            )
            val = float(res.fun)
            if np.isfinite(val) and (res.success or not best_success) and val < best_h:
                best_h = val
                best_w = np.asarray(res.x, dtype=np.float64)
                best_success = bool(res.success)

        _, _, d_opt, _ = _compute_shares(best_w)
        d_safe = np.maximum(d_opt, 1e-16)
        enb = float(np.exp(-np.sum(d_opt * np.log(d_safe))))

        contrib_names = list(factor_names)
        resid_share = 0.0
        if sigma_resid is not None:
            contrib_names.append("residual")
            resid_share = float(d_opt[-1])

        weights = expand_active_weights(best_w, active_assets, all_assets)
        port_vol = float(np.sqrt(max(float(best_w @ sigma_assets @ best_w), 0.0)))
        return OptimizationResult(
            weights=weights,
            status="OPTIMAL" if best_success else "SUBOPTIMAL",
            name="MinTorsionENBAllocator",
            volatility=port_vol,
            metadata={
                "enb": enb,
                "max_possible_enb": float(len(d_opt)),
                "bet_contributions": pd.Series(d_opt, index=contrib_names),
                "factor_variance_share": float(1.0 - resid_share),
                "residual_risk_share": resid_share,
                "torsion_matrix": t_mt,
                "diagonalization_error": diag_err,
                "torsion_tracking_error": te_mt,
                "zca_tracking_error": te_zca,
                "pca_tracking_error": te_pca,
                "factor_source": used_source,
            },
        )
