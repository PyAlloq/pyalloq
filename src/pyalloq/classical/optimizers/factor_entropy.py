"""Meucci's Factor Entropy Pooling (FEP) portfolio allocator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.features import FeatureRole
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from pyalloq_simulation.views.factor_pooler import (
    FactorEntropyPooler,
    FeatureRankingViewBuilder,
    RankingView,
)

from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    extract_cross_sectional_snapshot,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


class FactorEntropyPoolingAllocator(BaseAllocator):
    """
    Meucci, Ardia & Colasante (2014) Factor Entropy Pooling (FEP) allocator.

    Fits a low-rank PCA factor prior over asset returns, converts cross-sectional
    features into Sharpe-ratio ordering half-spaces (`FeatureRankingViewBuilder`),
    solves the exact KL/Bregman dual projection (`FactorEntropyPooler`), and
    delegates the posterior moments to a pluggable `inner_allocator` (default
    `MarkowitzAllocator(objective=ObjectiveFunction.MAX_RETURN)`).
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        n_factors: int = 5,
        ranking_views: Sequence[RankingView] | None = None,
        ranking_mode: Literal["adjacent", "quantiles"] = "quantiles",
        n_quantiles: int = 5,
        min_sharpe_spread: float = 0.05,
        confidence: float = 0.75,
        feature_directions: Mapping[str, int] | None = None,
        feature_hurdles: Mapping[str, float] | None = None,
        update_covariance: bool = False,
        A_ineq: np.ndarray | None = None,
        b_ineq: np.ndarray | None = None,
        C_eq: np.ndarray | None = None,
        d_eq: np.ndarray | None = None,
        inner_allocator: BaseAllocator | None = None,
        risk_aversion: float = 2.5,
        l2_gamma: float = 1e-3,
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
        if n_factors < 1:
            raise ValueError("`n_factors` must be >= 1.")
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("`confidence` must be in [0, 1].")

        self.n_factors = int(n_factors)
        self.ranking_views = list(ranking_views) if ranking_views is not None else None
        self.ranking_mode = ranking_mode
        self.n_quantiles = int(n_quantiles)
        self.min_sharpe_spread = float(min_sharpe_spread)
        self.confidence = float(confidence)
        self.feature_directions = (
            dict(feature_directions) if feature_directions is not None else None
        )
        self.feature_hurdles = (
            dict(feature_hurdles) if feature_hurdles is not None else None
        )
        self.update_covariance = bool(update_covariance)
        self.A_ineq = A_ineq
        self.b_ineq = b_ineq
        self.C_eq = C_eq
        self.d_eq = d_eq
        self.risk_aversion = float(risk_aversion)
        self.l2_gamma = float(l2_gamma)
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
        self.inner_allocator = inner_allocator

    def _build_low_rank_prior(
        self,
        returns: pd.DataFrame,
        ann_factor: float,
        expected_returns: pd.Series | None,
        cov_matrix: pd.DataFrame | None,
        active_assets: list[str],
    ) -> tuple[FactorEntropyPooler, np.ndarray]:
        R = returns[active_assets].to_numpy(dtype=np.float64)
        t_len, n_assets = R.shape

        if expected_returns is not None:
            prior_mean = (
                expected_returns.reindex(active_assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        else:
            prior_mean = np.mean(R, axis=0) * ann_factor

        if cov_matrix is not None:
            cov_sub = (
                cov_matrix.reindex(index=active_assets, columns=active_assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            cov_sub = 0.5 * (cov_sub + cov_sub.T) + 1e-8 * np.eye(n_assets)
            pooler = FactorEntropyPooler(prior_mean=prior_mean, prior_cov=cov_sub)
            vols = np.sqrt(np.maximum(np.diag(cov_sub), 1e-8))
            return pooler, vols

        if t_len < 2:
            cov_eye = 1e-4 * np.eye(n_assets, dtype=np.float64)
            pooler = FactorEntropyPooler(prior_mean=prior_mean, prior_cov=cov_eye)
            return pooler, np.sqrt(np.diag(cov_eye))

        R_c = R - np.mean(R, axis=0, keepdims=True)
        _, singular_vals, vt = np.linalg.svd(
            R_c / np.sqrt(max(t_len - 1, 1)), full_matrices=False
        )
        k_eff = min(self.n_factors, len(singular_vals), max(n_assets - 1, 1))
        B = vt[:k_eff].T  # (N, K)
        factor_vars = (singular_vals[:k_eff] ** 2) * ann_factor
        Sigma_F = np.diag(np.maximum(factor_vars, 1e-10))

        total_var = np.var(R_c, axis=0, ddof=1) * ann_factor
        explained_var = np.sum((B**2) * factor_vars[None, :], axis=1)
        idio_var = np.maximum(total_var - explained_var, 1e-7)

        pooler = FactorEntropyPooler(
            prior_mean=prior_mean,
            factor_loadings=B,
            factor_cov=Sigma_F,
            idiosyncratic_var=idio_var,
        )
        vols = np.sqrt(np.maximum(total_var, 1e-8))
        return pooler, vols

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

        if data.prices is not None and len(data.prices) >= 2:
            returns_df = (
                data.prices.reindex(columns=active_assets)
                .astype(np.float64)
                .pct_change()
                .dropna()
            )
            ann_factor = self._resolve_annualization_factor(returns_df)
        else:
            returns_df = pd.DataFrame(columns=active_assets, dtype=np.float64)
            ann_factor = 252.0

        pooler, asset_vols = self._build_low_rank_prior(
            returns_df,
            ann_factor=ann_factor,
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            active_assets=active_assets,
        )

        # Build ranking hyperplanes and optional hurdle half-spaces from decision features
        a_blocks: list[np.ndarray] = []
        b_blocks: list[np.ndarray] = []

        if snap.feature_names:
            score_map = {
                name: snap.X_decision[:, k] for k, name in enumerate(snap.feature_names)
            }
            views = self.ranking_views
            if views is None:
                views = [
                    RankingView(
                        feature_name=name,
                        mode=self.ranking_mode,
                        n_quantiles=self.n_quantiles,
                        min_sharpe_spread=self.min_sharpe_spread,
                    )
                    for name in snap.feature_names
                ]
            else:
                views = [v for v in views if v.feature_name in score_map]

            if views:
                builder = FeatureRankingViewBuilder(
                    asset_names=active_assets,
                    asset_vols=asset_vols,
                    feature_scores=score_map,
                )
                a_rank, b_rank = builder.build(views)
                if a_rank is not None and b_rank is not None:
                    a_blocks.append(a_rank)
                    b_blocks.append(b_rank)

            if self.feature_hurdles:
                for name, tau in self.feature_hurdles.items():
                    if name in score_map:
                        row = -score_map[name] / float(max(n_active, 1))
                        a_blocks.append(row[None, :])
                        b_blocks.append(np.array([-float(tau)], dtype=np.float64))

        if self.A_ineq is not None and self.b_ineq is not None:
            a_blocks.append(np.asarray(self.A_ineq, dtype=np.float64))
            b_blocks.append(np.asarray(self.b_ineq, dtype=np.float64).reshape(-1))

        A_all = np.vstack(a_blocks) if a_blocks else None
        b_all = np.concatenate(b_blocks) if b_blocks else None

        fep_res = pooler.fit(
            A_ineq=A_all,
            b_ineq=b_all,
            C_eq=self.C_eq,
            d_eq=self.d_eq,
            confidence=self.confidence,
            update_covariance=self.update_covariance,
        )

        post_mu = pd.Series(fep_res.posterior_mean, index=active_assets, dtype=float)
        post_cov = pd.DataFrame(
            fep_res.posterior_cov,
            index=active_assets,
            columns=active_assets,
            dtype=float,
        )

        inner = self.inner_allocator or MarkowitzAllocator(
            tickers=active_assets,
            objective=ObjectiveFunction.MAX_RETURN,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
            max_leverage=self.max_leverage,
            max_turnover=self.max_turnover,
            sector_mapper=self.sector_mapper,
            sector_lower=self.sector_lower,
            sector_upper=self.sector_upper,
            l2_gamma=self.l2_gamma,
        )

        # Pass risk_aversion through data clone if scalar default hasn't been overridden
        inner_data = data
        if self.inner_allocator is None:
            inner_data = MarketData(
                assets=active_assets,
                prices=data.prices[active_assets],
                cross_sectional=data.cross_sectional,
                risk_free_rate=data.risk_free_rate,
                risk_aversion=self.risk_aversion,
            )

        sub_curr = (
            current_weights.reindex(active_assets)
            if current_weights is not None
            else None
        )
        inner_res = inner.allocate(
            inner_data,
            cov_matrix=post_cov,
            expected_returns=post_mu,
            current_weights=sub_curr,
        )
        weights = expand_active_weights(inner_res.weights, active_assets, snap.assets)
        exp_ret = float(
            np.dot(
                post_mu.to_numpy(dtype=np.float64),
                inner_res.weights.reindex(active_assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64),
            )
        )
        return OptimizationResult(
            weights=weights,
            status=inner_res.status,
            name="FactorEntropyPoolingAllocator",
            expected_return=exp_ret,
            metadata={
                "kl_divergence": float(fep_res.kl_divergence),
                "confidence": float(fep_res.confidence),
                "pooler_success": bool(fep_res.success),
                "n_views": int(A_all.shape[0]) if A_all is not None else 0,
                "prior_mean": pd.Series(fep_res.prior_mean, index=active_assets),
                "posterior_mean": post_mu,
                "inner_metadata": inner_res.metadata,
            },
        )
