"""Meucci's Scenario-Based Entropy Pooling Portfolio Allocator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData, ScenarioMarketData
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.features import FeatureRole
from pyalloq_core.interfaces import BaseAllocator, BaseScenarioGenerator
from pyalloq_core.results import OptimizationResult
from pyalloq_simulation.generators.factors import PCAFactorGenerator
from pyalloq_simulation.views.builder import ViewBuilder, ViewType
from pyalloq_simulation.views.pooler import EntropyPooler

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    solve_cvxpy_problem,
)
from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    extract_cross_sectional_snapshot,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


class EntropyPoolingAllocator(BaseAllocator):
    """
    Meucci (2008) Scenario-Based Entropy Pooling Portfolio Allocator.

    Pipeline (for N assets, K features, M scenarios):
    1. Build prior forward return scenarios R in R^{M x N} via a `BaseScenarioGenerator`
       (default `PCAFactorGenerator`; also supports `FHSGenerator`, `GaussianGenerator`,
       or empirical block/i.i.d. bootstrap) with uniform prior probabilities p_m = 1/M.
    2. Extract today's standardized cross-sectional snapshot X_t in R^{N x K}
       (accepting 2D DataFrames, 3D `MarketData.features`, or `data.cross_sectional`)
       aligned to `feature_directions`.
    3. Compute zero-cost long-short feature-portfolio scenario returns F = (R @ X_t) / N
       in R^{M x K} and enforce inequality half-spaces E_q[f_k] >= tau_k (plus optional
       `ViewBuilder` views) via `EntropyPooler` Lagrange dual optimization.
    4. Blend posterior scenario probabilities q_c = (1 - c) p + c q* and solve for
       weights w in R^N via posterior-weighted CVaR (`"weighted_cvar"`), posterior-
       weighted Mean-Variance (`"weighted_mv"`), or a custom `inner_allocator`.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        n_scenarios: int = 1000,
        horizon: int = 1,
        scenario_generator: BaseScenarioGenerator | None = None,
        scenario_mode: Literal["generator", "bootstrap"] = "generator",
        solver: Literal["weighted_cvar", "weighted_mv"] = "weighted_cvar",
        cvar_beta: float = 0.95,
        risk_aversion: float = 2.5,
        confidence: float = 1.0,
        feature_directions: Mapping[str, int] | None = None,
        feature_hurdles: Mapping[str, float] | None = None,
        hurdle_sharpe: float = 0.10,
        views: Sequence[ViewType] | None = None,
        inner_allocator: BaseAllocator | None = None,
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
        seed: int = 42,
    ) -> None:
        super().__init__(tickers or [])
        if n_scenarios < 20:
            raise ValueError("`n_scenarios` must be >= 20.")
        if horizon < 1:
            raise ValueError("`horizon` must be >= 1.")
        if scenario_mode not in ("generator", "bootstrap"):
            raise ValueError("`scenario_mode` must be 'generator' or 'bootstrap'.")
        if solver not in ("weighted_cvar", "weighted_mv"):
            raise ValueError("`solver` must be 'weighted_cvar' or 'weighted_mv'.")
        if not (0.0 < cvar_beta < 1.0):
            raise ValueError("`cvar_beta` must be strictly in (0, 1).")
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("`confidence` must be in [0, 1].")

        self.n_scenarios = int(n_scenarios)
        self.horizon = int(horizon)
        self.scenario_generator = scenario_generator
        self.scenario_mode = scenario_mode
        self.solver = solver
        self.cvar_beta = float(cvar_beta)
        self.risk_aversion = float(risk_aversion)
        self.confidence = float(confidence)
        self.feature_directions = (
            dict(feature_directions) if feature_directions is not None else None
        )
        self.feature_hurdles = (
            dict(feature_hurdles) if feature_hurdles is not None else None
        )
        self.hurdle_sharpe = float(hurdle_sharpe)
        self.views = list(views) if views is not None else None
        self.inner_allocator = inner_allocator
        self.l2_gamma = float(max(0.0, l2_gamma))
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

    def _build_scenarios(
        self,
        data: MarketData,
        active_assets: list[str],
        scenarios: ScenarioMarketData | None,
    ) -> tuple[np.ndarray, ScenarioMarketData]:
        if scenarios is not None:
            cum_ret = scenarios.get_cumulative_returns().astype(np.float64)
            col_pos = {name: i for i, name in enumerate(scenarios.asset_names)}
            idx = [col_pos[a] for a in active_assets]
            return cum_ret[:, idx], scenarios

        sub_data = MarketData(
            assets=active_assets,
            prices=data.prices[active_assets],
            cross_sectional=data.cross_sectional,
            risk_free_rate=data.risk_free_rate,
            risk_aversion=data.risk_aversion,
        )
        returns_df = sub_data.get_returns()
        if returns_df.empty:
            raise ValueError(
                "EntropyPoolingAllocator requires at least 2 price rows or explicit `scenarios`."
            )

        if self.scenario_mode == "bootstrap":
            rng = np.random.default_rng(self.seed)
            r_hist = returns_df.to_numpy(dtype=np.float64)
            t_hist = r_hist.shape[0]
            draw_idx = rng.integers(0, t_hist, size=(self.n_scenarios, self.horizon))
            r_paths = r_hist[draw_idx]  # (M, H, N)
            p0 = sub_data.prices.iloc[-1].to_numpy(dtype=np.float64)
            p_paths = p0[None, None, :] * np.cumprod(1.0 + r_paths, axis=1)
            scen = ScenarioMarketData(
                prices=p_paths,
                returns=r_paths,
                asset_names=active_assets,
                initial_prices=p0,
            )
            return scen.get_cumulative_returns().astype(np.float64), scen

        gen = self.scenario_generator or PCAFactorGenerator(
            n_components=min(5, len(active_assets)),
            impute_missing=False,
        )
        gen.fit(sub_data)
        scen = gen.generate(n_paths=self.n_scenarios, horizon=self.horizon)
        return scen.get_cumulative_returns().astype(np.float64), scen

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        features: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
        scenarios: ScenarioMarketData | None = None,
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

        R_scen, scen_obj = self._build_scenarios(data, active_assets, scenarios)
        m_paths = R_scen.shape[0]
        prior_probs = np.full(m_paths, 1.0 / float(m_paths), dtype=np.float64)

        a_blocks: list[np.ndarray] = []
        b_blocks: list[np.ndarray] = []
        c_blocks: list[np.ndarray] = []
        d_blocks: list[np.ndarray] = []

        hurdle_map: dict[str, float] = {}
        f_scen = np.zeros((m_paths, 0), dtype=np.float64)

        if snap.feature_names:
            f_scen = (R_scen @ snap.X_decision) / float(max(n_active, 1))  # (M, K)
            for k, name in enumerate(snap.feature_names):
                col = f_scen[:, k]
                col_mean = float(np.mean(col))
                col_std = float(np.std(col, ddof=1)) if m_paths > 1 else 0.0
                if self.feature_hurdles is not None and name in self.feature_hurdles:
                    raw_tau = float(self.feature_hurdles[name])
                else:
                    raw_tau = col_mean + self.hurdle_sharpe * col_std

                # Clamp strictly inside feasible scenario hull so dual L-BFGS-B is well-posed
                upper_safe = float(np.quantile(col, 0.98))
                lower_safe = float(np.quantile(col, 0.02))
                tau_k = float(np.clip(raw_tau, lower_safe, upper_safe))
                hurdle_map[name] = tau_k

                # E_q[f_k] >= tau_k  <=>  (-f_k)^T q <= -tau_k
                a_blocks.append((-col)[None, :])
                b_blocks.append(np.array([-tau_k], dtype=np.float64))

        if self.views:
            vb = ViewBuilder(scen_obj)
            va, vb_rhs, vc, vd = vb.build(self.views)
            if va is not None and vb_rhs is not None:
                a_blocks.append(va)
                b_blocks.append(vb_rhs)
            if vc is not None and vd is not None:
                c_blocks.append(vc)
                d_blocks.append(vd)

        A_ineq = np.vstack(a_blocks) if a_blocks else None
        b_ineq = np.concatenate(b_blocks) if b_blocks else None
        C_eq = np.vstack(c_blocks) if c_blocks else None
        d_eq = np.concatenate(d_blocks) if d_blocks else None

        pooler = EntropyPooler(n_scenarios=m_paths, prior=prior_probs)
        ep_res = pooler.fit(
            A_ineq=A_ineq,
            b_ineq=b_ineq,
            C_eq=C_eq,
            d_eq=d_eq,
        )
        q_star = np.asarray(ep_res.weights, dtype=np.float64)
        q_blend = (1.0 - self.confidence) * prior_probs + self.confidence * q_star
        q_blend = np.maximum(q_blend, 0.0)
        q_sum = float(np.sum(q_blend))
        q_blend = q_blend / q_sum if q_sum > 1e-12 else prior_probs.copy()

        mu_q = R_scen.T @ q_blend
        centered = R_scen - mu_q[None, :]
        sigma_q = centered.T @ (q_blend[:, None] * centered)
        sigma_q = 0.5 * (sigma_q + sigma_q.T) + 1e-8 * np.eye(
            n_active, dtype=np.float64
        )

        status = "OPTIMAL"
        if self.inner_allocator is not None:
            ann_scale = float(252.0 / max(self.horizon, 1))
            post_mu_s = pd.Series(mu_q * ann_scale, index=active_assets, dtype=float)
            post_cov_df = pd.DataFrame(
                sigma_q * ann_scale,
                index=active_assets,
                columns=active_assets,
                dtype=float,
            )
            sub_curr = (
                current_weights.reindex(active_assets)
                if current_weights is not None
                else None
            )
            inner_res = self.inner_allocator.allocate(
                data,
                cov_matrix=post_cov_df,
                expected_returns=post_mu_s,
                current_weights=sub_curr,
            )
            w_active = (
                inner_res.weights.reindex(active_assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            status = inner_res.status
        elif self.solver == "weighted_mv":
            w_var = cp.Variable(n_active)
            cons = build_cvxpy_constraints(
                w_var,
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
            obj_mv = cp.Maximize(
                mu_q @ w_var
                - 0.5 * self.risk_aversion * cp.quad_form(w_var, cp.psd_wrap(sigma_q))
                - self.l2_gamma * cp.sum_squares(w_var)
            )
            prob_mv = cp.Problem(obj_mv, cons)
            status = solve_cvxpy_problem(prob_mv)
            if w_var.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
                w_active = np.asarray(w_var.value, dtype=np.float64)
            else:
                w_active = (
                    np.zeros(n_active, dtype=np.float64)
                    if self.market_neutral
                    else np.full(n_active, 1.0 / n_active, dtype=np.float64)
                )
        else:  # weighted_cvar
            w_var = cp.Variable(n_active)
            alpha_var = cp.Variable()
            u_var = cp.Variable(m_paths, nonneg=True)
            cons = build_cvxpy_constraints(
                w_var,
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
            cons.append(u_var >= -(R_scen @ w_var) - alpha_var)
            cvar_expr = alpha_var + (q_blend @ u_var) / (1.0 - self.cvar_beta)
            obj_cvar = cp.Maximize(
                mu_q @ w_var
                - self.risk_aversion * cvar_expr
                - self.l2_gamma * cp.sum_squares(w_var)
            )
            prob_cvar = cp.Problem(obj_cvar, cons)
            status = solve_cvxpy_problem(prob_cvar)
            if w_var.value is not None and status in ("OPTIMAL", "OPTIMAL_INACCURATE"):
                w_active = np.asarray(w_var.value, dtype=np.float64)
            else:
                # Fallback to weighted MV via MarkowitzAllocator
                ann_scale = float(252.0 / max(self.horizon, 1))
                mw = MarkowitzAllocator(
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
                mw_res = mw.allocate(
                    data,
                    cov_matrix=pd.DataFrame(
                        sigma_q * ann_scale, index=active_assets, columns=active_assets
                    ),
                    expected_returns=pd.Series(mu_q * ann_scale, index=active_assets),
                    current_weights=current_weights,
                )
                w_active = (
                    mw_res.weights.reindex(active_assets)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                status = mw_res.status

        q_pos = np.maximum(q_blend, 1e-16)
        ess = float(np.exp(-np.sum(q_blend * np.log(q_pos))))

        f_prior_means = (
            pd.Series(np.mean(f_scen, axis=0), index=snap.feature_names, dtype=float)
            if snap.feature_names
            else pd.Series(dtype=float)
        )
        f_post_means = (
            pd.Series(f_scen.T @ q_blend, index=snap.feature_names, dtype=float)
            if snap.feature_names
            else pd.Series(dtype=float)
        )

        weights = expand_active_weights(w_active, active_assets, snap.assets)
        port_ret = float(mu_q @ w_active)
        port_vol = float(np.sqrt(max(float(w_active @ sigma_q @ w_active), 0.0)))
        return OptimizationResult(
            weights=weights,
            status=status,
            name="EntropyPoolingAllocator",
            expected_return=port_ret,
            volatility=port_vol,
            metadata={
                "kl_divergence": float(ep_res.kl_divergence),
                "effective_sample_size": ess,
                "n_scenarios": int(m_paths),
                "confidence": self.confidence,
                "pooler_success": bool(ep_res.success),
                "posterior_probs": q_blend,
                "feature_prior_means": f_prior_means,
                "feature_posterior_means": f_post_means,
                "feature_hurdles": hurdle_map,
                "snapshot_source": snap.source,
            },
        )
