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

    # Ensure positive diagonal orientation
    signs = np.where(d >= 0.0, 1.0, -1.0)
    d = d * signs
    pi = signs[:, None] * pi

    t_corr = (d[:, None] * pi) @ c_inv_sqrt
    t_mt = (vols[:, None] * t_corr) * inv_vols[None, :]
    return np.asarray(t_mt, dtype=np.float64)


class MinTorsionENBAllocator(BaseAllocator):
    """
    Meucci, Santangelo & Deguest (2015) Minimum Torsion Effective Number of Bets (ENB)
    portfolio optimizer.

    Rotates correlated assets or factor/feature exposures into minimally perturbed
    uncorrelated torsion bets and maximizes the diversification entropy:
        N_Ent(w) = exp(-sum_k d_k(w) ln d_k(w))
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        factor_source: Literal["auto", "assets", "features"] = "auto",
        factor_loadings: pd.DataFrame | np.ndarray | None = None,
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

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        features: Mapping[str, pd.DataFrame] | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        all_assets, active_assets, _ = resolve_active_assets(
            data, cov_matrix=cov_matrix, tickers=self.tickers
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

        # Resolve factor exposure matrix B (N x K) and factor covariance Sigma_F (K x K)
        used_source = "assets"
        factor_names: list[str] = list(active_assets)
        B_mat: np.ndarray | None = None

        if self.factor_loadings is not None:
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
        elif self.factor_source in ("auto", "features"):
            try:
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
                k_feat = len(panel.feature_names)
                if (self.factor_source == "features" and k_feat >= 1) or (
                    self.factor_source == "auto" and k_feat >= 2
                ):
                    B_mat = panel.X_decision
                    factor_names = list(panel.feature_names)
                    used_source = "features"
            except (ValueError, KeyError):
                B_mat = None

        if (
            B_mat is not None
            and B_mat.shape == (n_assets, B_mat.shape[1])
            and B_mat.shape[1] >= 1
        ):
            k_factors = B_mat.shape[1]
            # Factor return covariance from cross-sectional projection F = R B (B^T B + reg I)^-1
            btb = B_mat.T @ B_mat + self.ridge_reg * np.eye(k_factors)
            proj = np.linalg.solve(btb, B_mat.T).T  # (N, K)
            R_mat = returns_df.to_numpy(dtype=np.float64)
            if len(R_mat) >= 2:
                F_hist = R_mat @ proj
                sigma_factor = np.cov(F_hist, rowvar=False) * ann_factor
                if np.ndim(sigma_factor) == 0:
                    sigma_factor = np.array([[float(sigma_factor)]], dtype=np.float64)
            else:
                sigma_factor = proj.T @ sigma_assets @ proj
            sigma_factor = 0.5 * (sigma_factor + sigma_factor.T) + 1e-8 * np.eye(
                k_factors
            )
            t_mt = compute_minimum_torsion(sigma_factor)
            # M maps asset weights w -> torsion bet exposures b = M^T w = t_mt^{-T} B^T w
            t_inv = np.linalg.inv(t_mt)
            M = B_mat @ t_inv  # (N, K)
            torsion_cov = t_mt @ sigma_factor @ t_mt.T
        else:
            used_source = "assets"
            factor_names = list(active_assets)
            t_mt = compute_minimum_torsion(sigma_assets)
            t_inv = np.linalg.inv(t_mt)
            M = t_inv  # (N, N)
            torsion_cov = t_mt @ sigma_assets @ t_mt.T

        bet_vars = np.maximum(np.diag(torsion_cov), 1e-12)
        t_fro = float(np.linalg.norm(torsion_cov, ord="fro"))
        off_fro = float(
            np.linalg.norm(torsion_cov - np.diag(np.diag(torsion_cov)), ord="fro")
        )
        diag_err = off_fro / max(t_fro, 1e-12)

        def neg_entropy(w: np.ndarray) -> float:
            b = M.T @ w
            v = (b**2) * bet_vars
            total_v = float(np.sum(v))
            if total_v <= 1e-16:
                return 0.0
            d = v / total_v
            d_safe = np.maximum(d, 1e-16)
            return float(np.sum(d * np.log(d_safe)))

        def neg_entropy_grad(w: np.ndarray) -> np.ndarray:
            b = M.T @ w
            v = (b**2) * bet_vars
            total_v = float(np.sum(v))
            if total_v <= 1e-16:
                return np.zeros_like(w)
            d = v / total_v
            d_safe = np.maximum(d, 1e-16)
            log_d = np.log(d_safe)
            h_val = float(np.sum(d * log_d))
            grad_b = bet_vars * b * (log_d - h_val)
            return np.asarray((2.0 / total_v) * (M @ grad_b), dtype=np.float64)

        lb, ub = resolve_weight_bounds(
            active_assets,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
        )
        bounds: list[tuple[float, float]] = [
            (float(low), float(high)) for low, high in zip(lb, ub)
        ]
        cons = self._build_slsqp_constraints(active_assets, data, current_weights)

        # Build feasible multi-start initializations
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

        # Ensure strict feasibility via final projection if needed
        b_opt = M.T @ best_w
        v_opt = (b_opt**2) * bet_vars
        total_v_opt = float(np.sum(v_opt))
        d_opt = (
            v_opt / total_v_opt
            if total_v_opt > 1e-16
            else np.full(len(bet_vars), 1.0 / len(bet_vars))
        )
        d_safe = np.maximum(d_opt, 1e-16)
        enb = float(np.exp(-np.sum(d_opt * np.log(d_safe))))

        weights = expand_active_weights(best_w, active_assets, all_assets)
        port_vol = float(np.sqrt(max(float(best_w @ sigma_assets @ best_w), 0.0)))
        return OptimizationResult(
            weights=weights,
            status="OPTIMAL" if best_success else "SUBOPTIMAL",
            name="MinTorsionENBAllocator",
            volatility=port_vol,
            metadata={
                "enb": enb,
                "max_possible_enb": float(len(bet_vars)),
                "bet_contributions": pd.Series(d_opt, index=factor_names),
                "torsion_matrix": t_mt,
                "diagonalization_error": diag_err,
                "factor_source": used_source,
            },
        )
