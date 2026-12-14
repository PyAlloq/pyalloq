"""Meucci's Factor Entropy Pooling (FEP) and Feature-Ranking Hyperplane Views."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class RankingView:
    """Cross-sectional feature ranking view imposing Sharpe-ratio ordering half-spaces."""

    feature_name: str
    mode: Literal["adjacent", "quantiles"] = "quantiles"
    n_quantiles: int = 5
    min_sharpe_spread: float = 0.0
    direction: Literal[1, -1] = 1

    def __post_init__(self) -> None:
        if self.mode not in ("adjacent", "quantiles"):
            raise ValueError("`mode` must be 'adjacent' or 'quantiles'.")
        if self.n_quantiles < 2:
            raise ValueError("`n_quantiles` must be >= 2.")
        if self.min_sharpe_spread < 0.0:
            raise ValueError("`min_sharpe_spread` must be non-negative.")
        if self.direction not in (1, -1):
            raise ValueError("`direction` must be 1 or -1.")


@dataclass
class FactorEntropyResult:
    """Posterior mean, covariance, and KL diagnostics from Factor Entropy Pooling."""

    posterior_mean: np.ndarray
    posterior_cov: np.ndarray
    prior_mean: np.ndarray
    prior_cov: np.ndarray
    kl_divergence: float
    dual_multipliers: np.ndarray
    confidence: float
    success: bool
    message: str


class FeatureRankingViewBuilder:
    """Translates cross-sectional feature scores into Sharpe-ordering linear hyperplanes."""

    def __init__(
        self,
        asset_names: Sequence[str],
        asset_vols: np.ndarray | pd.Series,
        feature_scores: Mapping[str, pd.Series | np.ndarray],
    ) -> None:
        self.asset_names = [str(a) for a in asset_names]
        self.n_assets = len(self.asset_names)
        if isinstance(asset_vols, pd.Series):
            vols = asset_vols.reindex(self.asset_names).to_numpy(dtype=np.float64)
        else:
            vols = np.asarray(asset_vols, dtype=np.float64)
        if vols.shape != (self.n_assets,):
            raise ValueError(
                f"asset_vols shape {vols.shape} does not match {self.n_assets} assets."
            )
        self.asset_vols = np.maximum(np.where(np.isfinite(vols), vols, 1.0), 1e-8)
        self.feature_scores: dict[str, np.ndarray] = {}
        for k, v in feature_scores.items():
            if isinstance(v, pd.Series):
                arr = v.reindex(self.asset_names).fillna(0.0).to_numpy(dtype=np.float64)
            else:
                arr = np.asarray(v, dtype=np.float64)
            if arr.shape != (self.n_assets,):
                raise ValueError(
                    f"Feature '{k}' shape {arr.shape} does not match {self.n_assets} assets."
                )
            self.feature_scores[str(k)] = np.where(np.isfinite(arr), arr, 0.0)

    def build(
        self, views: Sequence[RankingView]
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Build inequality system A_ineq @ mu <= b_ineq for Sharpe-ratio ordering."""
        if self.n_assets < 2 or not views:
            return None, None

        rows: list[np.ndarray] = []
        rhs: list[float] = []
        inv_vols = 1.0 / self.asset_vols

        for view in views:
            if view.feature_name not in self.feature_scores:
                raise KeyError(
                    f"Feature '{view.feature_name}' not found in FeatureRankingViewBuilder."
                )
            scores = self.feature_scores[view.feature_name]
            ordered = np.argsort(view.direction * scores, kind="mergesort")

            if view.mode == "adjacent":
                for idx in range(len(ordered) - 1):
                    i_low = int(ordered[idx])
                    i_high = int(ordered[idx + 1])
                    if np.isclose(scores[i_low], scores[i_high], atol=1e-12):
                        continue
                    row = np.zeros(self.n_assets, dtype=np.float64)
                    row[i_low] = inv_vols[i_low]
                    row[i_high] = -inv_vols[i_high]
                    rows.append(row)
                    rhs.append(-float(view.min_sharpe_spread))
            else:
                n_q = min(view.n_quantiles, self.n_assets)
                buckets = [b for b in np.array_split(ordered, n_q) if len(b) > 0]
                for q in range(len(buckets) - 1):
                    b_low = buckets[q]
                    b_high = buckets[q + 1]
                    row = np.zeros(self.n_assets, dtype=np.float64)
                    row[b_low] = inv_vols[b_low] / float(len(b_low))
                    row[b_high] = -inv_vols[b_high] / float(len(b_high))
                    rows.append(row)
                    rhs.append(-float(view.min_sharpe_spread))

        if not rows:
            return None, None
        return np.vstack(rows), np.asarray(rhs, dtype=np.float64)


class FactorEntropyPooler:
    """
    Meucci, Ardia & Colasante (2014) Factor Entropy Pooling via analytical KL (Bregman)
    projection onto linear equality and inequality view hyperplanes.

    Supports low-rank factor parameterization Sigma_0 = B @ Sigma_F @ B^T + diag(d)
    so view projections scale cleanly to hundreds of assets without inverting an N x N matrix.
    """

    def __init__(
        self,
        prior_mean: np.ndarray,
        factor_loadings: np.ndarray | None = None,
        factor_cov: np.ndarray | None = None,
        idiosyncratic_var: np.ndarray | None = None,
        prior_cov: np.ndarray | None = None,
    ) -> None:
        self.prior_mean = np.asarray(prior_mean, dtype=np.float64).reshape(-1)
        self.n_assets = self.prior_mean.shape[0]

        if factor_loadings is not None:
            B = np.asarray(factor_loadings, dtype=np.float64)
            if B.ndim != 2 or B.shape[0] != self.n_assets:
                raise ValueError(
                    f"factor_loadings must have shape ({self.n_assets}, K), got {B.shape}."
                )
            k_factors = B.shape[1]
            if factor_cov is None:
                S_f = np.eye(k_factors, dtype=np.float64)
            else:
                S_f = np.asarray(factor_cov, dtype=np.float64)
                S_f = 0.5 * (S_f + S_f.T)
            if idiosyncratic_var is None:
                d = np.full(self.n_assets, 1e-6, dtype=np.float64)
            else:
                d = np.maximum(
                    np.asarray(idiosyncratic_var, dtype=np.float64).reshape(-1), 1e-10
                )
            self._is_low_rank = True
            self._B = B
            self._Sigma_F = S_f
            self._d = d
            self._dense_cov: np.ndarray | None = None
        elif prior_cov is not None:
            cov = np.asarray(prior_cov, dtype=np.float64)
            if cov.shape != (self.n_assets, self.n_assets):
                raise ValueError(
                    f"prior_cov must have shape ({self.n_assets}, {self.n_assets}), got {cov.shape}."
                )
            self._is_low_rank = False
            self._B = np.zeros((self.n_assets, 0), dtype=np.float64)
            self._Sigma_F = np.zeros((0, 0), dtype=np.float64)
            self._d = np.zeros(self.n_assets, dtype=np.float64)
            self._dense_cov = 0.5 * (cov + cov.T)
        else:
            raise ValueError(
                "Provide either `factor_loadings` (low-rank factor model) or `prior_cov`."
            )

    @property
    def prior_cov(self) -> np.ndarray:
        """Materialize full (N, N) prior covariance matrix."""
        if not self._is_low_rank:
            assert self._dense_cov is not None
            return self._dense_cov.copy()
        cov = self._B @ self._Sigma_F @ self._B.T + np.diag(self._d)
        return 0.5 * (cov + cov.T)

    def _cov_matmul(self, mat: np.ndarray) -> np.ndarray:
        """Compute Sigma_0 @ mat using low-rank factor structure when available."""
        if not self._is_low_rank:
            assert self._dense_cov is not None
            return self._dense_cov @ mat
        if mat.ndim == 1:
            return self._B @ (self._Sigma_F @ (self._B.T @ mat)) + self._d * mat
        return self._B @ (self._Sigma_F @ (self._B.T @ mat)) + self._d[:, None] * mat

    def fit(
        self,
        A_ineq: np.ndarray | None = None,
        b_ineq: np.ndarray | None = None,
        C_eq: np.ndarray | None = None,
        d_eq: np.ndarray | None = None,
        confidence: float = 1.0,
        cov_scale_views: Mapping[int, float] | None = None,
        update_covariance: bool = False,
        cov_reduction_strength: float = 0.5,
    ) -> FactorEntropyResult:
        """
        Compute KL-minimal posterior Gaussian parameters satisfying C_eq @ mu == d_eq
        and A_ineq @ mu <= b_ineq, blended with prior using `confidence` in [0, 1].
        """
        c = float(np.clip(confidence, 0.0, 1.0))
        prior_cov_full = self.prior_cov

        k_eq = len(d_eq) if (C_eq is not None and d_eq is not None) else 0
        k_ineq = len(b_ineq) if (A_ineq is not None and b_ineq is not None) else 0

        if k_eq + k_ineq == 0:
            return FactorEntropyResult(
                posterior_mean=self.prior_mean.copy(),
                posterior_cov=prior_cov_full,
                prior_mean=self.prior_mean.copy(),
                prior_cov=prior_cov_full.copy(),
                kl_divergence=0.0,
                dual_multipliers=np.zeros(0, dtype=np.float64),
                confidence=c,
                success=True,
                message="No views supplied; returned prior.",
            )

        g_blocks: list[np.ndarray] = []
        h_blocks: list[np.ndarray] = []
        if k_eq > 0 and C_eq is not None and d_eq is not None:
            g_blocks.append(np.asarray(C_eq, dtype=np.float64))
            h_blocks.append(np.asarray(d_eq, dtype=np.float64).reshape(-1))
        if k_ineq > 0 and A_ineq is not None and b_ineq is not None:
            g_blocks.append(np.asarray(A_ineq, dtype=np.float64))
            h_blocks.append(np.asarray(b_ineq, dtype=np.float64).reshape(-1))

        G = np.vstack(g_blocks)  # (V, N)
        h = np.concatenate(h_blocks)  # (V,)
        n_views = G.shape[0]

        # Dual QP: min_{gamma} 0.5 * gamma^T H gamma + gamma^T q, s.t. gamma[k_eq:] >= 0
        Sigma_GT = self._cov_matmul(G.T)  # (N, V)
        H = G @ Sigma_GT
        H = 0.5 * (H + H.T) + 1e-10 * np.eye(n_views, dtype=np.float64)
        q = h - G @ self.prior_mean

        bounds: list[tuple[float | None, float | None]] = [(None, None)] * k_eq + [
            (0.0, None)
        ] * k_ineq

        def dual_obj(gamma: np.ndarray) -> tuple[float, np.ndarray]:
            h_gamma = H @ gamma
            val = 0.5 * float(gamma @ h_gamma) + float(gamma @ q)
            grad = h_gamma + q
            return val, grad

        opt = minimize(
            fun=dual_obj,
            x0=np.zeros(n_views, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 1000},
        )
        gamma_star = np.asarray(opt.x, dtype=np.float64)
        mu_post_full = self.prior_mean - Sigma_GT @ gamma_star
        kl_div = max(0.0, 0.5 * float(gamma_star @ (H @ gamma_star)))

        cov_post_full = prior_cov_full.copy()
        if update_covariance:
            # Tighten posterior dispersion along active view subspace
            active_idx = [
                i for i in range(n_views) if (i < k_eq or gamma_star[i] > 1e-8)
            ]
            if active_idx:
                G_act = G[active_idx]
                S_Gact = self._cov_matmul(G_act.T)
                H_act = G_act @ S_Gact
                H_act = 0.5 * (H_act + H_act.T) + 1e-8 * np.eye(
                    len(active_idx), dtype=np.float64
                )
                strength = float(np.clip(cov_reduction_strength, 0.0, 0.95))
                reduction = S_Gact @ np.linalg.solve(H_act, S_Gact.T)
                cov_cand = 0.5 * (
                    (cov_post_full - strength * reduction)
                    + (cov_post_full - strength * reduction).T
                )
                eigvals, eigvecs = np.linalg.eigh(cov_cand)
                eigvals = np.maximum(eigvals, 1e-8)
                cov_post_full = (eigvecs * eigvals) @ eigvecs.T
                cov_post_full = 0.5 * (cov_post_full + cov_post_full.T)

        if cov_scale_views:
            # Diagonal variance view adjustment preserving correlation structure.
            vols = np.sqrt(np.maximum(np.diag(cov_post_full), 1e-12))
            corr = cov_post_full / np.outer(vols, vols)
            new_vols = vols.copy()
            for idx, mult in cov_scale_views.items():
                if 0 <= int(idx) < self.n_assets and mult > 0.0:
                    new_vols[int(idx)] = vols[int(idx)] * float(np.sqrt(mult))
            cov_post_full = corr * np.outer(new_vols, new_vols)
            cov_post_full = 0.5 * (cov_post_full + cov_post_full.T)

        mu_blended = (1.0 - c) * self.prior_mean + c * mu_post_full
        cov_blended = (1.0 - c) * prior_cov_full + c * cov_post_full
        cov_blended = 0.5 * (cov_blended + cov_blended.T)

        return FactorEntropyResult(
            posterior_mean=mu_blended,
            posterior_cov=cov_blended,
            prior_mean=self.prior_mean.copy(),
            prior_cov=prior_cov_full.copy(),
            kl_divergence=kl_div,
            dual_multipliers=gamma_star,
            confidence=c,
            success=bool(opt.success),
            message=str(opt.message),
        )
