"""Meucci's Geometric / Ellipsoidal Robust Portfolio Allocator (SOCP)."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from scipy.stats import chi2

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    solve_cvxpy_problem,
)
from pyalloq.classical.optimizers._feature_panel import (
    expand_active_weights,
    resolve_active_assets,
)


class EllipsoidalRobustAllocator(BaseAllocator):
    """
    Meucci (2005) Ellipsoidal / Geometric Robust Portfolio Optimizer.

    Models estimation error around (mu_hat, Sigma_hat) as a location-dispersion
    ellipsoid and maximizes worst-case performance on the boundary via an exact
    Second-Order Cone Program (SOCP) in CVXPY:

        max_w  mu_hat^T w - kappa_mu ||S_mu^{1/2} w||_2
               - 0.5 * gamma * (1 + kappa_sigma) * w^T Sigma_hat w
    """

    requires_cov: ClassVar[bool] = True
    requires_returns: ClassVar[bool] = True

    def __init__(
        self,
        tickers: list[str] | None = None,
        objective: Literal[
            "mean_variance", "max_sharpe", "min_variance"
        ] = "mean_variance",
        risk_aversion: float | None = None,
        kappa_mu: float | None = None,
        confidence_level: float = 0.90,
        ellipsoid_scale: float = 0.25,
        kappa_sigma: float = 0.0,
        uncertainty_cov_mode: Literal["sample", "diagonal", "identity"] = "sample",
        l2_gamma: float = 0.0,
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
    ) -> None:
        super().__init__(tickers or [])
        if objective not in ("mean_variance", "max_sharpe", "min_variance"):
            raise ValueError(
                "`objective` must be 'mean_variance', 'max_sharpe', or 'min_variance'."
            )
        if not (0.0 < confidence_level < 1.0):
            raise ValueError("`confidence_level` must be strictly in (0, 1).")
        if kappa_mu is not None and kappa_mu < 0.0:
            raise ValueError("`kappa_mu` must be non-negative.")
        if kappa_sigma < 0.0:
            raise ValueError("`kappa_sigma` must be non-negative.")
        if uncertainty_cov_mode not in ("sample", "diagonal", "identity"):
            raise ValueError(
                "`uncertainty_cov_mode` must be 'sample', 'diagonal', or 'identity'."
            )

        self.objective = objective
        self.risk_aversion = risk_aversion
        self.kappa_mu = kappa_mu
        self.confidence_level = float(confidence_level)
        self.ellipsoid_scale = float(max(0.0, ellipsoid_scale))
        self.kappa_sigma = float(kappa_sigma)
        self.uncertainty_cov_mode = uncertainty_cov_mode
        self.l2_gamma = float(max(0.0, l2_gamma))
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def _uncertainty_factor(self, sigma: np.ndarray, t_obs: int) -> np.ndarray:
        n = sigma.shape[0]
        denom = float(max(t_obs, 1))
        if self.uncertainty_cov_mode == "sample":
            s_mu = sigma / denom
        elif self.uncertainty_cov_mode == "diagonal":
            s_mu = np.diag(np.maximum(np.diag(sigma), 1e-10)) / denom
        else:
            avg_var = float(np.mean(np.maximum(np.diag(sigma), 1e-10)))
            s_mu = (avg_var / denom) * np.eye(n, dtype=np.float64)

        s_mu = 0.5 * (s_mu + s_mu.T)
        eigvals, eigvecs = np.linalg.eigh(s_mu)
        eigvals = np.maximum(eigvals, 0.0)
        return np.asarray(
            eigvecs * np.sqrt(eigvals), dtype=np.float64
        )  # L s.t. L L^T = S_mu

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if cov_matrix is None or expected_returns is None:
            prep_mu, prep_cov = self._prepare_inputs(
                data.prices, expected_returns=expected_returns, cov_matrix=cov_matrix
            )
            if expected_returns is None:
                expected_returns = prep_mu
            if cov_matrix is None:
                cov_matrix = prep_cov

        all_assets, active_assets, _ = resolve_active_assets(
            data, cov_matrix=cov_matrix, tickers=self.tickers
        )
        n = len(active_assets)

        mu = (
            expected_returns.reindex(active_assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        sigma = (
            cov_matrix.reindex(index=active_assets, columns=active_assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        sigma = 0.5 * (sigma + sigma.T) + 1e-8 * np.eye(n, dtype=np.float64)
        sigma_wc = (1.0 + self.kappa_sigma) * sigma
        sigma_psd = cp.psd_wrap(sigma_wc)

        t_obs = (
            max(len(data.prices) - 1, 2)
            if data is not None and data.prices is not None
            else 60
        )
        l_mu = self._uncertainty_factor(sigma, t_obs=t_obs)

        if self.kappa_mu is not None:
            kappa_mu_val = float(self.kappa_mu)
        else:
            kappa_mu_val = self.ellipsoid_scale * float(
                np.sqrt(max(chi2.ppf(self.confidence_level, df=n), 0.0))
            )

        if self.risk_aversion is not None:
            gamma = float(self.risk_aversion)
        elif data is not None and isinstance(data.risk_aversion, pd.Series):
            gamma = float(data.risk_aversion.iloc[-1])
        elif data is not None:
            gamma = float(data.risk_aversion)
        else:
            gamma = 2.0
        gamma = max(gamma, 1e-4)

        if data is not None and isinstance(data.risk_free_rate, pd.Series):
            rf = float(data.risk_free_rate.iloc[-1])
        elif data is not None:
            rf = float(data.risk_free_rate)
        else:
            rf = 0.0

        status = "UNKNOWN"
        w_val: np.ndarray | None = None

        if self.objective == "max_sharpe":
            y = cp.Variable(n)
            tau = cp.Variable(nonneg=True)
            excess_mu = mu - rf
            cons_hs = build_cvxpy_constraints(
                y,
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
                scale_var=tau,
            )
            cons_hs.append(excess_mu @ y - kappa_mu_val * cp.norm2(l_mu.T @ y) >= 1.0)
            obj_hs = cp.Minimize(
                cp.quad_form(y, sigma_psd) + self.l2_gamma * cp.sum_squares(y)
            )
            prob_hs = cp.Problem(obj_hs, cons_hs)
            status = solve_cvxpy_problem(prob_hs)
            if (
                status in ("OPTIMAL", "OPTIMAL_INACCURATE")
                and y.value is not None
                and tau.value is not None
                and float(tau.value) > 1e-9
            ):
                w_val = np.asarray(y.value, dtype=np.float64) / float(tau.value)

        if w_val is None:
            w = cp.Variable(n)
            cons = build_cvxpy_constraints(
                w,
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
            obj: cp.Minimize | cp.Maximize
            if self.objective == "min_variance":
                obj = cp.Minimize(
                    0.5 * cp.quad_form(w, sigma_psd) + self.l2_gamma * cp.sum_squares(w)
                )
            else:
                obj = cp.Maximize(
                    mu @ w
                    - kappa_mu_val * cp.norm2(l_mu.T @ w)
                    - 0.5 * gamma * cp.quad_form(w, sigma_psd)
                    - self.l2_gamma * cp.sum_squares(w)
                )
            prob = cp.Problem(obj, cons)
            status = solve_cvxpy_problem(prob)
            if w.value is not None:
                w_val = np.asarray(w.value, dtype=np.float64)

        if w_val is None:
            w_val = (
                np.zeros(n, dtype=np.float64)
                if self.market_neutral
                else np.full(n, 1.0 / n, dtype=np.float64)
            )

        nom_ret = float(mu @ w_val)
        ell_pen = float(kappa_mu_val * np.linalg.norm(l_mu.T @ w_val))
        wc_ret = nom_ret - ell_pen
        wc_vol = float(np.sqrt(max(float(w_val @ sigma_wc @ w_val), 0.0)))
        nom_vol = float(np.sqrt(max(float(w_val @ sigma @ w_val), 0.0)))

        weights = expand_active_weights(w_val, active_assets, all_assets)
        return OptimizationResult(
            weights=weights,
            status=status,
            name="EllipsoidalRobustAllocator",
            expected_return=wc_ret,
            volatility=wc_vol,
            sharpe_ratio=(wc_ret - rf) / wc_vol if wc_vol > 1e-12 else None,
            metadata={
                "objective": self.objective,
                "kappa_mu": kappa_mu_val,
                "kappa_sigma": self.kappa_sigma,
                "uncertainty_cov_mode": self.uncertainty_cov_mode,
                "nominal_return": nom_ret,
                "worst_case_return": wc_ret,
                "ellipsoid_penalty": ell_pen,
                "nominal_vol": nom_vol,
                "worst_case_vol": wc_vol,
            },
        )
