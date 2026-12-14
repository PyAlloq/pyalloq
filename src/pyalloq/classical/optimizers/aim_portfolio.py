"""Multi-speed Aim Portfolio dynamic trading allocator (Garleanu & Pedersen, JF 2013)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from scipy.linalg import solve_discrete_are

from pyalloq.classical.optimizers._constraints import project_weights_onto_constraints


def _build_default_multi_speed_signals(
    prices: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build three causal price-based signals with distinct decay horizons (5d, 21d, 63d)."""
    log_p = pd.DataFrame(
        np.log(prices.clip(lower=1e-8).to_numpy(dtype=np.float64)),
        index=prices.index,
        columns=prices.columns,
    )
    return {
        "sig_fast_5d": log_p - log_p.shift(5),
        "sig_med_21d": log_p - log_p.shift(21),
        "sig_slow_63d": log_p - log_p.shift(63),
    }


def _estimate_daily_ar1_persistence(signal_df: pd.DataFrame) -> float:
    """Estimate causal AR(1) daily persistence pooled across assets in [0.05, 0.995]."""
    arr = signal_df.to_numpy(dtype=np.float64)
    if arr.shape[0] < 4:
        return 0.85
    x_prev = arr[:-1].ravel()
    x_curr = arr[1:].ravel()
    mask = np.isfinite(x_prev) & np.isfinite(x_curr)
    if int(np.sum(mask)) < 5:
        return 0.85
    xp = x_prev[mask] - np.mean(x_prev[mask])
    xc = x_curr[mask] - np.mean(x_curr[mask])
    denom = float(np.dot(xp, xp))
    if denom <= 1e-12:
        return 0.85
    phi = float(np.dot(xp, xc) / denom)
    return float(np.clip(phi, 0.05, 0.995))


class GarleanuPedersenAllocator(BaseAllocator):
    """Multi-Speed Dynamic Aim Portfolio Optimizer (Gârleanu & Pedersen, *JF* 2013).

    Combines alpha signals with heterogeneous half-lives under quadratic market
    impact ``Lambda`` and quadratic risk ``gamma * Sigma`` by solving the exact
    discrete-time Algebraic Riccati Equation:

        w_t = (I - M) w_{t-1} + M * aim_t,   aim_t = sum_k B_aim,k f_{k, t}

    Automatically trades faster toward persistent slow-decaying signals and
    attenuates fast-decaying signals relative to trading friction and
    ``rebalance_dt_days``.
    """

    requires_cov: ClassVar[bool] = True
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        signal_keys: Sequence[str] | None = None,
        half_lives_days: Mapping[str, float] | None = None,
        rebalance_dt_days: float = 1.0,
        risk_aversion: float = 2.0,
        impact_lambda: float = 1e-2,
        use_amihud_impact: bool = False,
        discount_factor: float = 0.99,
        loading_mode: Literal["pooled", "per_asset"] = "pooled",
        loading_ridge_alpha: float = 10.0,
        lookback: int | None = 252,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        fully_invested: bool = True,
        max_leverage: float | None = None,
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        if rebalance_dt_days <= 0.0:
            raise ValueError("`rebalance_dt_days` must be > 0.")
        if risk_aversion <= 0.0 or impact_lambda <= 0.0:
            raise ValueError("`risk_aversion` and `impact_lambda` must be > 0.")
        if not (0.0 < discount_factor < 1.0):
            raise ValueError("`discount_factor` must lie in (0, 1).")
        if loading_mode not in ("pooled", "per_asset"):
            raise ValueError("`loading_mode` must be 'pooled' or 'per_asset'.")
        if loading_ridge_alpha <= 0.0:
            raise ValueError("`loading_ridge_alpha` must be > 0.")

        super().__init__(tickers or [])
        self.signal_keys = tuple(signal_keys) if signal_keys is not None else None
        self.half_lives_days = (
            {str(k): float(v) for k, v in half_lives_days.items()}
            if half_lives_days is not None
            else {}
        )
        self.rebalance_dt_days = float(rebalance_dt_days)
        self.risk_aversion = float(risk_aversion)
        self.impact_lambda = float(impact_lambda)
        self.use_amihud_impact = bool(use_amihud_impact)
        self.discount_factor = float(discount_factor)
        self.loading_mode: Literal["pooled", "per_asset"] = loading_mode
        self.loading_ridge_alpha = float(loading_ridge_alpha)
        self.lookback = int(lookback) if lookback is not None else None
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.fully_invested = bool(fully_invested)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def _resolve_signal_panels(
        self,
        data: MarketData,
        prices_win: pd.DataFrame,
        assets: list[str],
    ) -> dict[str, pd.DataFrame]:
        idx = prices_win.index
        if self.signal_keys is not None:
            panels: dict[str, pd.DataFrame] = {}
            for key in self.signal_keys:
                if key not in data.features:
                    raise ValueError(
                        f"Signal feature '{key}' not found in MarketData.features."
                    )
                panels[key] = data.features[key].reindex(index=idx, columns=assets)
            return panels
        return _build_default_multi_speed_signals(prices_win)

    def _estimate_alpha_vectors(
        self,
        panels: dict[str, pd.DataFrame],
        prices_win: pd.DataFrame,
        step_days: int,
    ) -> dict[str, np.ndarray]:
        """Causal purged ridge regression estimating per-signal expected return alpha_{k,t}."""
        keys = list(panels.keys())
        k_len = len(keys)
        t_len, n_assets = prices_win.shape
        fwd_ret = (prices_win.shift(-step_days) / prices_win.clip(lower=1e-12)) - 1.0
        valid_end = max(0, t_len - step_days)

        # Standardize each signal causally on [0, valid_end) and store latest observation
        z_mats: list[np.ndarray] = []
        latest_vec = np.zeros((k_len, n_assets), dtype=np.float64)
        for k_idx, key in enumerate(keys):
            raw = panels[key].to_numpy(dtype=np.float64)
            train_slice = raw[:valid_end]
            mu = (
                float(np.nanmean(train_slice))
                if np.any(np.isfinite(train_slice))
                else 0.0
            )
            sd = (
                float(np.nanstd(train_slice))
                if np.any(np.isfinite(train_slice))
                else 1.0
            )
            sd = sd if sd > 1e-12 else 1.0
            norm_all = np.nan_to_num((raw - mu) / sd, nan=0.0)
            norm_all = np.clip(norm_all, -5.0, 5.0)
            z_mats.append(norm_all)
            latest_vec[k_idx] = norm_all[-1]

        alphas: dict[str, np.ndarray] = {
            key: np.zeros(n_assets, dtype=np.float64) for key in keys
        }
        if valid_end < 5:
            return alphas

        y_train = fwd_ret.iloc[:valid_end].to_numpy(dtype=np.float64)  # (T_v, N)
        # X_cube: (T_v, N, K)
        x_cube = np.stack([z[:valid_end] for z in z_mats], axis=-1)

        if self.loading_mode == "pooled":
            x_flat = x_cube.reshape(-1, k_len)
            y_flat = y_train.ravel()
            mask = np.isfinite(y_flat) & np.all(np.isfinite(x_flat), axis=1)
            if int(np.sum(mask)) >= k_len + 2:
                xm = x_flat[mask]
                ym = y_flat[mask]
                gram = xm.T @ xm + self.loading_ridge_alpha * np.eye(
                    k_len, dtype=np.float64
                )
                beta = np.linalg.solve(gram, xm.T @ ym)
                for k_idx, key in enumerate(keys):
                    alphas[key] = beta[k_idx] * latest_vec[k_idx]
        else:
            for i in range(n_assets):
                xi = x_cube[:, i, :]
                yi = y_train[:, i]
                mask = np.isfinite(yi) & np.all(np.isfinite(xi), axis=1)
                if int(np.sum(mask)) >= k_len + 2:
                    xm = xi[mask]
                    ym = yi[mask]
                    gram = xm.T @ xm + self.loading_ridge_alpha * np.eye(
                        k_len, dtype=np.float64
                    )
                    beta_i = np.linalg.solve(gram, xm.T @ ym)
                    for k_idx, key in enumerate(keys):
                        alphas[key][i] = beta_i[k_idx] * latest_vec[k_idx, i]

        return alphas

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if cov_matrix is None:
            _, cov_matrix = self._prepare_inputs(
                data.prices, expected_returns=expected_returns
            )

        assets = list(cov_matrix.columns)
        n_assets = len(assets)
        current_weights: pd.Series | None = kwargs.get("current_weights")

        prices_win = (
            data.prices.iloc[-self.lookback :] if self.lookback else data.prices
        )
        prices_win = prices_win.reindex(columns=assets).ffill().bfill()
        panels = self._resolve_signal_panels(data, prices_win, assets)

        step_days = max(1, round(self.rebalance_dt_days))
        step_scale = self.rebalance_dt_days / 252.0
        sigma_ann = np.asarray(cov_matrix.values, dtype=np.float64)
        sigma_ann = 0.5 * (sigma_ann + sigma_ann.T)
        sigma_step = sigma_ann * step_scale

        diag_var = np.clip(np.diag(sigma_step), 1e-8, None)
        q_mat = self.risk_aversion * sigma_step + 1e-8 * np.eye(
            n_assets, dtype=np.float64
        )

        lam_diag = self.impact_lambda * diag_var
        if self.use_amihud_impact and "liquidity_amihud" in data.features:
            ami_df = data.features["liquidity_amihud"].reindex(
                index=prices_win.index, columns=assets
            )
            ami_last = pd.to_numeric(ami_df.iloc[-1], errors="coerce").to_numpy(
                dtype=np.float64
            )
            valid_ami = ami_last[np.isfinite(ami_last) & (ami_last > 0.0)]
            if len(valid_ami) > 0:
                med = max(float(np.median(valid_ami)), 1e-12)
                mult = np.where(
                    np.isfinite(ami_last) & (ami_last > 0.0),
                    np.clip(ami_last / med, 0.25, 4.0),
                    1.0,
                )
                lam_diag = lam_diag * mult
        r_mat = np.diag(np.clip(lam_diag, 1e-9, None))

        rho = self.discount_factor
        p_tilde = solve_discrete_are(
            np.sqrt(rho) * np.eye(n_assets, dtype=np.float64),
            np.eye(n_assets, dtype=np.float64),
            q_mat,
            r_mat,
        )
        p_tilde = 0.5 * (p_tilde + p_tilde.T)
        k_mat = p_tilde + r_mat
        i_minus_m = np.linalg.solve(k_mat, r_mat)
        m_rate = np.eye(n_assets, dtype=np.float64) - i_minus_m

        step_persistences: dict[str, float] = {}
        for key, panel_df in panels.items():
            if key in self.half_lives_days:
                hl = max(0.1, float(self.half_lives_days[key]))
                phi_daily = float(np.exp(-np.log(2.0) / hl))
            else:
                phi_daily = _estimate_daily_ar1_persistence(panel_df)
            step_persistences[key] = float(
                np.clip(phi_daily**self.rebalance_dt_days, 1e-4, 0.998)
            )

        alphas = self._estimate_alpha_vectors(panels, prices_win, step_days)
        total_rhs = np.zeros(n_assets, dtype=np.float64)
        eye_n = np.eye(n_assets, dtype=np.float64)
        for key, alpha_k in alphas.items():
            phi_k = step_persistences[key]
            a_xk = np.linalg.solve(
                eye_n - rho * phi_k * i_minus_m.T,
                i_minus_m.T @ alpha_k,
            )
            total_rhs += alpha_k + rho * phi_k * a_xk

        aim_w = np.linalg.solve(p_tilde + 1e-9 * eye_n, total_rhs)
        if current_weights is not None:
            w_prev = (
                current_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            )
        elif self.fully_invested and not self.market_neutral:
            w_prev = np.full(n_assets, 1.0 / max(1, n_assets), dtype=np.float64)
        else:
            w_prev = np.zeros(n_assets, dtype=np.float64)

        raw_w = i_minus_m @ w_prev + m_rate @ aim_w

        proj_w, proj_status = project_weights_onto_constraints(
            raw_w,
            assets,
            data,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
            fully_invested=self.fully_invested,
            max_leverage=self.max_leverage,
            max_turnover=self.max_turnover,
            current_weights=current_weights,
            sector_mapper=self.sector_mapper,
            sector_lower=self.sector_lower,
            sector_upper=self.sector_upper,
        )

        return OptimizationResult(
            name="GarleanuPedersen",
            weights=pd.Series(proj_w, index=assets),
            status=proj_status or "OPTIMAL_AIM_PORTFOLIO",
            metadata={
                "signal_keys": list(panels.keys()),
                "step_persistences": step_persistences,
                "rebalance_dt_days": self.rebalance_dt_days,
                "trading_rate_trace": float(np.trace(m_rate) / max(1, n_assets)),
                "aim_weights": {
                    a: float(v) for a, v in zip(assets, aim_w, strict=True)
                },
                "loading_mode": self.loading_mode,
            },
        )


__all__ = ["GarleanuPedersenAllocator"]
