"""Cointegration residual stationarity and Ornstein-Uhlenbeck mean-reversion features."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.transformers.stationarity import adf_test_stat


class CointegrationOUTransformer(BaseFeatureTransformer):
    """Rolling Engle-Granger basket cointegration and Ornstein-Uhlenbeck Z-score / half-life.

    For each asset ``i`` at bar ``t``, regresses ``log(P_i)`` causally on the
    leave-one-out equal-weight log-price basket over ``[t - window + 1, t]``, then
    fits an AR(1) / Ornstein-Uhlenbeck process to the residual spread to extract:
    - ``ou_zscore``: standardized deviation from the OU equilibrium mean
    - ``ou_half_life``: mean-reversion half-life in bars
    - ``eg_adf_stat``: Engle-Granger residual ADF t-statistic
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        window: int = 60,
        *,
        max_half_life: float = 252.0,
        min_obs: int = 20,
        step: int = 1,
        prefix: str = "",
    ) -> None:
        self.window = max(12, int(window))
        self.max_half_life = max(5.0, float(max_half_life))
        self.min_obs = max(10, int(min_obs))
        self.step = max(1, int(step))
        self.prefix = prefix

        self.requires = ()
        self.produces = (
            f"{self.prefix}ou_zscore",
            f"{self.prefix}ou_half_life",
            f"{self.prefix}eg_adf_stat",
        )

    def transform(self, data: MarketData) -> MarketData:
        prices = data.prices
        idx = prices.index
        assets = list(prices.columns)
        t_len, n_assets = prices.shape

        log_p = np.where(
            prices.to_numpy(dtype=np.float64) > 0.0,
            np.log(np.clip(prices.to_numpy(dtype=np.float64), 1e-12, None)),
            np.nan,
        )

        z_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        hl_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        adf_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)

        w = self.window
        ln2 = math.log(2.0)

        for j in range(n_assets):
            y_all = log_p[:, j]
            if n_assets > 1:
                others = np.delete(log_p, j, axis=1)
                # Leave-one-out basket using finite peers at each timestamp
                finite_counts = np.sum(np.isfinite(others), axis=1)
                b_all = np.where(
                    finite_counts > 0,
                    np.nansum(others, axis=1) / np.maximum(finite_counts, 1),
                    np.nan,
                )
            else:
                b_all = np.linspace(0.0, 1.0, t_len, dtype=np.float64)

            for t in range(self.min_obs - 1, t_len, self.step):
                start = max(0, t - w + 1)
                y_win = y_all[start : t + 1]
                b_win = b_all[start : t + 1]
                mask = np.isfinite(y_win) & np.isfinite(b_win)
                if int(np.sum(mask)) < self.min_obs:
                    continue
                yw = y_win[mask]
                bw = b_win[mask]

                x_mat = np.column_stack([np.ones(len(bw), dtype=np.float64), bw])
                xtx = x_mat.T @ x_mat + 1e-10 * np.eye(2, dtype=np.float64)
                beta = np.linalg.solve(xtx, x_mat.T @ yw)
                spread = yw - x_mat @ beta

                if len(spread) < 6 or np.std(spread) < 1e-10:
                    continue

                # Fit AR(1): e_s = c + phi * e_{s-1} + eta_s
                e_lag = spread[:-1]
                e_cur = spread[1:]
                x_ar = np.column_stack([np.ones(len(e_lag), dtype=np.float64), e_lag])
                ar_xtx = x_ar.T @ x_ar + 1e-10 * np.eye(2, dtype=np.float64)
                ar_beta = np.linalg.solve(ar_xtx, x_ar.T @ e_cur)
                c_val = float(ar_beta[0])
                phi = float(ar_beta[1])

                if phi <= 1e-4:
                    half_life = 0.5
                    mu_ou = float(np.mean(spread))
                elif phi >= 0.9999:
                    half_life = self.max_half_life
                    mu_ou = float(np.mean(spread))
                else:
                    half_life = float(
                        np.clip(-ln2 / math.log(phi), 0.5, self.max_half_life)
                    )
                    mu_ou = (
                        c_val / (1.0 - phi) if phi < 0.98 else float(np.mean(spread))
                    )

                sigma_ou = float(np.std(spread)) + 1e-8
                z_score = float(np.clip((spread[-1] - mu_ou) / sigma_ou, -6.0, 6.0))
                adf_stat, _ = adf_test_stat(spread, max_lags=1)

                z_mat[t, j] = z_score
                hl_mat[t, j] = half_life
                adf_mat[t, j] = adf_stat

        k_z = f"{self.prefix}ou_zscore"
        k_hl = f"{self.prefix}ou_half_life"
        k_adf = f"{self.prefix}eg_adf_stat"

        z_df = pd.DataFrame(z_mat, index=idx, columns=assets, dtype=np.float64)
        hl_df = pd.DataFrame(hl_mat, index=idx, columns=assets, dtype=np.float64)
        adf_df = pd.DataFrame(adf_mat, index=idx, columns=assets, dtype=np.float64)
        if self.step > 1:
            z_df = z_df.ffill()
            hl_df = hl_df.ffill()
            adf_df = adf_df.ffill()

        return self._attach(data, features={k_z: z_df, k_hl: hl_df, k_adf: adf_df})


__all__ = ["CointegrationOUTransformer"]
