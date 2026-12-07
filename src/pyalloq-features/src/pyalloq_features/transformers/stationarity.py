"""Stationarity and Fixed-Width Window Fractional Differentiation (FFD) transformers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext


def adf_test_stat(series: np.ndarray, max_lags: int = 1) -> tuple[float, float]:
    """Compute pure-NumPy Augmented Dickey-Fuller (with constant) t-stat and 5% critical value.

    Estimates:
        dy_t = alpha + gamma * y_{t-1} + sum_{l=1}^{p} delta_l * dy_{t-l} + eps_t

    Returns ``(t_stat, crit_5pct)`` using the MacKinnon (1994) constant-only 5%
    response surface: ``-2.86154 - 2.8903 / n - 4.234 / n^2``.
    """
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    p = max(0, int(max_lags))
    if len(arr) < p + 8 or np.std(arr) < 1e-12:
        return 0.0, -2.86154

    dy = np.diff(arr)
    n_eff = len(dy) - p
    if n_eff < p + 5:
        return 0.0, -2.86154

    y_lag = arr[p:-1]
    target = dy[p:]

    cols: list[np.ndarray] = [np.ones(n_eff, dtype=np.float64), y_lag]
    for lag in range(1, p + 1):
        cols.append(dy[p - lag : len(dy) - lag])
    x_mat = np.column_stack(cols)

    k_params = x_mat.shape[1]
    dof = n_eff - k_params
    if dof <= 2:
        return 0.0, -2.86154

    try:
        xtx = x_mat.T @ x_mat
        xtx_inv = np.linalg.pinv(xtx + 1e-12 * np.eye(k_params, dtype=np.float64))
        beta = xtx_inv @ (x_mat.T @ target)
        resid = target - x_mat @ beta
        sigma2 = float((resid @ resid) / dof)
        se_gamma = float(np.sqrt(max(sigma2 * float(xtx_inv[1, 1]), 1e-18)))
        t_stat = float(beta[1] / se_gamma)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return 0.0, -2.86154

    crit_5pct = -2.86154 - (2.8903 / n_eff) - (4.234 / (n_eff * n_eff))
    if not np.isfinite(t_stat):
        return 0.0, crit_5pct
    return t_stat, float(crit_5pct)


def ffd_weights(
    d: float,
    threshold: float = 1e-4,
    max_width: int = 250,
) -> np.ndarray:
    """Compute de Prado Fixed-Width Window Fractional Differentiation weights.

    Returns weights ``[w_0, w_1, ..., w_{W-1}]`` ordered from lag 0 to lag ``W-1``.
    """
    d_val = float(d)
    thresh = max(1e-12, float(threshold))
    max_w = max(1, int(max_width))

    weights: list[float] = [1.0]
    for k in range(1, max_w):
        w_k = -weights[-1] * ((d_val - k + 1.0) / float(k))
        if abs(w_k) < thresh:
            break
        weights.append(w_k)
    return np.asarray(weights, dtype=np.float64)


def _apply_ffd_1d(series: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply strictly causal FFD convolution along a 1D array."""
    n_obs = len(series)
    width = len(weights)
    out = np.full(n_obs, np.nan, dtype=np.float64)
    if width == 0 or n_obs < width:
        return out

    # Reverse weights so dot(window, w_rev) computes sum_{k=0}^{W-1} w_k * x_{t-k}
    w_rev = weights[::-1]
    windows = np.lib.stride_tricks.sliding_window_view(series, window_shape=width)
    valid = np.all(np.isfinite(windows), axis=1)
    if np.any(valid):
        vals = windows[valid] @ w_rev
        out_slice = out[width - 1 :]
        out_slice[valid] = vals
    return out


class FractionalDiffTransformer(BaseFeatureTransformer):
    """Fixed-Width Window Fractional Differentiation (de Prado Ch. 5).

    Preserves maximum price memory while achieving ADF stationarity.
    Supports either a fixed causal order ``d`` (``requires_fit=False``) or
    fold-calibrated minimum ``d*`` per asset via ``auto_calibrate=True``
    (``requires_fit=True``).
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA

    def __init__(
        self,
        d: float = 0.4,
        *,
        auto_calibrate: bool = False,
        d_grid: Sequence[float] | None = None,
        weight_threshold: float = 1e-4,
        max_width: int = 250,
        use_log: bool = True,
        adf_lags: int = 1,
        source: str = "prices",
        out_col: str = "fracdiff_price",
    ) -> None:
        self.d = float(d)
        self.auto_calibrate = bool(auto_calibrate)
        self.d_grid: tuple[float, ...] = (
            tuple(float(v) for v in d_grid)
            if d_grid is not None
            else tuple(float(v) for v in np.linspace(0.0, 1.0, 21))
        )
        self.weight_threshold = float(weight_threshold)
        self.max_width = int(max(2, max_width))
        self.use_log = bool(use_log)
        self.adf_lags = int(max(0, adf_lags))
        self.source = source
        self.out_col = out_col

        self.requires_fit = self.auto_calibrate
        self.is_fitted = not self.auto_calibrate
        self.requires = () if source == "prices" else (source,)
        self.produces = (self.out_col,)
        self.calibrated_d_: dict[str, float] = {}

    def _source_frame(self, data: MarketData) -> pd.DataFrame:
        df = data.prices if self.source == "prices" else data.features[self.source]
        arr = df.to_numpy(dtype=np.float64)
        if self.use_log:
            arr = np.where(arr > 0.0, np.log(np.clip(arr, 1e-12, None)), np.nan)
        return pd.DataFrame(arr, index=df.index, columns=df.columns, dtype=np.float64)

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> FractionalDiffTransformer:
        if not self.auto_calibrate:
            self.is_fitted = True
            return self

        src_df = self._source_frame(data)
        calibrated: dict[str, float] = {}
        sorted_grid = sorted(self.d_grid)

        for ticker in src_df.columns:
            arr = src_df[ticker].to_numpy(dtype=np.float64)
            chosen_d = sorted_grid[-1] if sorted_grid else self.d
            for cand_d in sorted_grid:
                w = ffd_weights(
                    cand_d, threshold=self.weight_threshold, max_width=self.max_width
                )
                diffed = _apply_ffd_1d(arr, w)
                t_stat, crit_5pct = adf_test_stat(diffed, max_lags=self.adf_lags)
                if t_stat < crit_5pct:
                    chosen_d = cand_d
                    break
            calibrated[str(ticker)] = float(chosen_d)

        self.calibrated_d_ = calibrated
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        src_df = self._source_frame(data)
        out_df = pd.DataFrame(
            np.nan, index=src_df.index, columns=src_df.columns, dtype=np.float64
        )
        for ticker in src_df.columns:
            d_eff = (
                self.calibrated_d_.get(str(ticker), self.d)
                if self.auto_calibrate
                else self.d
            )
            w = ffd_weights(
                d_eff, threshold=self.weight_threshold, max_width=self.max_width
            )
            arr = src_df[ticker].to_numpy(dtype=np.float64)
            out_df[ticker] = _apply_ffd_1d(arr, w)

        return self._attach(data, features={self.out_col: out_df})


__all__ = ["FractionalDiffTransformer", "adf_test_stat", "ffd_weights"]
