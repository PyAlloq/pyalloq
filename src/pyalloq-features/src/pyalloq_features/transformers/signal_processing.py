"""Causal signal-processing transformers: MiniRocket, Entropy, MODWT/HP, IBS, TSMOM."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Literal, cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext


def _canonical_minirocket_kernels() -> np.ndarray:
    """Return all 84 canonical MiniRocket length-9 kernels with weights in {-1, +2}."""
    kernels = np.full((84, 9), -1.0, dtype=np.float64)
    for idx, combo in enumerate(itertools.combinations(range(9), 3)):
        kernels[idx, list(combo)] = 2.0
    return kernels


_ALL_MINIROCKET_KERNELS = _canonical_minirocket_kernels()


class CausalMiniRocketTransformer(BaseFeatureTransformer):
    """Strictly causal 1D dilated MiniRocket PPV transformer.

    Uses a deterministic subset (up to all 84) of the canonical length-9 zero-sum
    MiniRocket kernels and strictly backward causal dilated indexing (``t - (8-m)*d``),
    emitting bounded PPV (Proportion of Positive Values in ``[0, 1]``) summaries.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA

    def __init__(
        self,
        dilations: Sequence[int] = (1, 2, 4),
        ppv_window: int = 21,
        *,
        n_kernels: int = 12,
        bias_mode: Literal["rolling_median", "fitted"] = "rolling_median",
        bias_window: int = 63,
        emit_individual: bool = False,
        use_returns: bool = True,
        prefix: str = "minirocket",
    ) -> None:
        self.dilations = tuple(max(1, int(d)) for d in dilations)
        self.ppv_window = max(2, int(ppv_window))
        self.n_kernels = int(np.clip(n_kernels, 1, 84))
        self.bias_mode: Literal["rolling_median", "fitted"] = bias_mode
        self.bias_window = max(5, int(bias_window))
        self.emit_individual = bool(emit_individual)
        self.use_returns = bool(use_returns)
        self.prefix = prefix

        self.requires_fit = bias_mode == "fitted"
        self.is_fitted = not self.requires_fit

        kernel_indices = np.linspace(0, 83, self.n_kernels, dtype=int)
        self._kernel_indices = tuple(int(i) for i in kernel_indices)
        self._kernels = _ALL_MINIROCKET_KERNELS[kernel_indices]  # (K, 9)

        summary_keys = [
            f"{self.prefix}_ppv_mean",
            f"{self.prefix}_ppv_std",
            f"{self.prefix}_ppv_max",
            f"{self.prefix}_ppv_min",
        ]
        if self.emit_individual:
            for k_i in range(self.n_kernels):
                for d in self.dilations:
                    summary_keys.append(f"{self.prefix}_k{k_i}_d{d}")
        self.requires = ()
        self.produces = tuple(summary_keys)
        self.fitted_biases_: dict[tuple[str, int, int], float] = {}

    @staticmethod
    def _causal_dilated_conv(
        series: np.ndarray, kernel: np.ndarray, dilation: int
    ) -> np.ndarray:
        """Compute strictly causal 1D dilated convolution ``sum_m w_m x_{t - (8-m)d}``."""
        n_obs = len(series)
        out = np.full(n_obs, np.nan, dtype=np.float64)
        receptive_field = 8 * dilation
        if n_obs <= receptive_field:
            return out

        acc = np.zeros(n_obs - receptive_field, dtype=np.float64)
        valid = np.ones(n_obs - receptive_field, dtype=bool)
        for m in range(9):
            lag = (8 - m) * dilation
            start = receptive_field - lag
            end = n_obs - lag
            seg = series[start:end]
            valid &= np.isfinite(seg)
            acc += float(kernel[m]) * np.where(np.isfinite(seg), seg, 0.0)
        acc[~valid] = np.nan
        out[receptive_field:] = acc
        return out

    def _input_matrix(
        self, data: MarketData, context: ComputeContext | None
    ) -> pd.DataFrame:
        if self.use_returns:
            if context is not None:
                return context.simple_returns(data).fillna(0.0)
            return data.prices.pct_change(fill_method=None).fillna(0.0)
        return cast(pd.DataFrame, np.log(data.prices.clip(lower=1e-12)))

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> CausalMiniRocketTransformer:
        if not self.requires_fit:
            self.is_fitted = True
            return self

        x_df = self._input_matrix(data, context)
        biases: dict[tuple[str, int, int], float] = {}
        for ticker in x_df.columns:
            arr = x_df[ticker].to_numpy(dtype=np.float64)
            for k_i in range(self.n_kernels):
                kern = self._kernels[k_i]
                for d in self.dilations:
                    resp = self._causal_dilated_conv(arr, kern, d)
                    clean = resp[np.isfinite(resp)]
                    biases[(str(ticker), k_i, d)] = (
                        float(np.median(clean)) if len(clean) > 0 else 0.0
                    )
        self.fitted_biases_ = biases
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        self._check_is_fitted()
        x_df = self._input_matrix(data, context)
        idx = x_df.index
        assets = list(x_df.columns)
        t_len = len(idx)
        n_assets = len(assets)
        n_channels = self.n_kernels * len(self.dilations)
        min_p = max(2, self.ppv_window // 3)

        ppv_cube = np.full((t_len, n_assets, n_channels), np.nan, dtype=np.float64)
        indiv_frames: dict[str, pd.DataFrame] = {}

        ch_idx = 0
        for k_i in range(self.n_kernels):
            kern = self._kernels[k_i]
            for d in self.dilations:
                ch_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
                for j, ticker in enumerate(assets):
                    arr = x_df[ticker].to_numpy(dtype=np.float64)
                    resp = self._causal_dilated_conv(arr, kern, d)
                    resp_s = pd.Series(resp, index=idx)
                    if self.bias_mode == "fitted":
                        bias_val = self.fitted_biases_.get((str(ticker), k_i, d), 0.0)
                        above = (resp_s > bias_val).where(resp_s.notna()).astype(float)
                    else:
                        roll_med = resp_s.rolling(
                            window=self.bias_window,
                            min_periods=max(3, self.bias_window // 3),
                        ).median()
                        above = (
                            (resp_s > roll_med)
                            .where(resp_s.notna() & roll_med.notna())
                            .astype(float)
                        )
                    ppv = above.rolling(
                        window=self.ppv_window, min_periods=min_p
                    ).mean()
                    ch_mat[:, j] = ppv.to_numpy(dtype=np.float64)

                ppv_cube[:, :, ch_idx] = ch_mat
                if self.emit_individual:
                    indiv_frames[f"{self.prefix}_k{k_i}_d{d}"] = pd.DataFrame(
                        ch_mat, index=idx, columns=assets, dtype=np.float64
                    )
                ch_idx += 1

        # Aggregate across channels safely even when some dilation channels are still warming up
        has_any = np.any(np.isfinite(ppv_cube), axis=2)
        ppv_mean = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        ppv_std = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        ppv_max = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        ppv_min = np.full((t_len, n_assets), np.nan, dtype=np.float64)

        if np.any(has_any):
            r_idx, c_idx = np.where(has_any)
            valid_slices = ppv_cube[r_idx, c_idx, :]
            ppv_mean[r_idx, c_idx] = np.nanmean(valid_slices, axis=1)
            ppv_std[r_idx, c_idx] = np.nanstd(valid_slices, axis=1)
            ppv_max[r_idx, c_idx] = np.nanmax(valid_slices, axis=1)
            ppv_min[r_idx, c_idx] = np.nanmin(valid_slices, axis=1)

        out_features: dict[str, pd.DataFrame] = {
            f"{self.prefix}_ppv_mean": pd.DataFrame(
                ppv_mean, index=idx, columns=assets, dtype=np.float64
            ),
            f"{self.prefix}_ppv_std": pd.DataFrame(
                ppv_std, index=idx, columns=assets, dtype=np.float64
            ),
            f"{self.prefix}_ppv_max": pd.DataFrame(
                ppv_max, index=idx, columns=assets, dtype=np.float64
            ),
            f"{self.prefix}_ppv_min": pd.DataFrame(
                ppv_min, index=idx, columns=assets, dtype=np.float64
            ),
        }
        out_features.update(indiv_frames)
        return self._attach(data, features=out_features)


class EntropyTransformer(BaseFeatureTransformer):
    """Causal rolling Approximate Entropy, Sample Entropy, and Permutation Entropy."""

    scope = FeatureScope.ASSET
    role = FeatureRole.REGIME
    requires_fit = False

    def __init__(
        self,
        window: int = 30,
        *,
        m: int = 2,
        r_scale: float = 0.2,
        perm_order: int = 3,
        include_apen: bool = True,
        include_sampen: bool = True,
        include_perm: bool = True,
        use_returns: bool = True,
    ) -> None:
        self.window = max(8, int(window))
        self.m = max(1, int(m))
        self.r_scale = max(1e-3, float(r_scale))
        self.perm_order = max(2, int(perm_order))
        self.include_apen = bool(include_apen)
        self.include_sampen = bool(include_sampen)
        self.include_perm = bool(include_perm)
        self.use_returns = bool(use_returns)

        produced: list[str] = []
        if self.include_apen:
            produced.append("entropy_apen")
        if self.include_sampen:
            produced.append("entropy_sampen")
        if self.include_perm:
            produced.append("entropy_perm")
        self.requires = ()
        self.produces = tuple(produced)

    @staticmethod
    def _apen_sampen_window(
        win: np.ndarray, m: int, r_scale: float
    ) -> tuple[float, float]:
        n = len(win)
        if n <= m + 2:
            return 0.0, 0.0
        sd = float(np.std(win))
        if sd < 1e-12:
            return 0.0, 0.0
        r = r_scale * sd

        # Embed length m+1 templates once: (N - m, m + 1)
        emb_m1 = np.lib.stride_tricks.sliding_window_view(win, window_shape=m + 1)
        n_m1 = emb_m1.shape[0]
        # Length m templates: include the extra final m-length slice (n - m + 1 templates)
        emb_m = np.lib.stride_tricks.sliding_window_view(win, window_shape=m)

        dist_m = np.max(np.abs(emb_m[:, None, :] - emb_m[None, :, :]), axis=2) <= r
        dist_m1 = np.max(np.abs(emb_m1[:, None, :] - emb_m1[None, :, :]), axis=2) <= r

        # ApEn includes self-matches
        c_m = np.mean(dist_m, axis=1)
        c_m1 = np.mean(dist_m1, axis=1)
        phi_m = float(np.mean(np.log(np.clip(c_m, 1e-12, None))))
        phi_m1 = float(np.mean(np.log(np.clip(c_m1, 1e-12, None))))
        apen = float(np.clip(phi_m - phi_m1, 0.0, 5.0))

        # SampEn excludes self-matches over common n_m1 templates
        b_matches = float(np.sum(dist_m[:n_m1, :n_m1]) - n_m1)
        a_matches = float(np.sum(dist_m1) - n_m1)
        if b_matches <= 0.0:
            sampen = 0.0
        else:
            ratio = (a_matches + 1e-6) / (b_matches + 1e-6)
            sampen = float(np.clip(-math.log(max(ratio, 1e-12)), 0.0, 5.0))
        return apen, sampen

    @staticmethod
    def _perm_entropy_window(win: np.ndarray, order: int) -> float:
        n = len(win)
        if n < order + 2:
            return 0.0
        emb = np.lib.stride_tricks.sliding_window_view(win, window_shape=order)
        # Small deterministic tie-break ensures constant segments map to one canonical pattern
        ranks = np.argsort(emb, axis=1, kind="mergesort")
        _, counts = np.unique(ranks, axis=0, return_counts=True)
        probs = counts.astype(np.float64) / float(len(ranks))
        ent = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, None))))
        max_ent = math.log(float(math.factorial(order)))
        return float(np.clip(ent / max_ent if max_ent > 1e-12 else 0.0, 0.0, 1.0))

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        prices = data.prices
        idx = prices.index
        assets = list(prices.columns)
        if self.use_returns:
            src_df = (
                context.simple_returns(data)
                if context is not None
                else prices.pct_change(fill_method=None)
            )
        else:
            src_df = cast(pd.DataFrame, np.log(prices.clip(lower=1e-12)))

        t_len, n_assets = src_df.shape
        apen_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        samp_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        perm_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        src_np = src_df.to_numpy(dtype=np.float64)
        w = self.window

        for j in range(n_assets):
            col = src_np[:, j]
            for t in range(w - 1, t_len):
                win = col[t - w + 1 : t + 1]
                win_clean = win[np.isfinite(win)]
                if len(win_clean) < max(self.m + 3, self.perm_order + 2):
                    continue
                if self.include_apen or self.include_sampen:
                    ap, se = self._apen_sampen_window(win_clean, self.m, self.r_scale)
                    apen_mat[t, j] = ap
                    samp_mat[t, j] = se
                if self.include_perm:
                    perm_mat[t, j] = self._perm_entropy_window(
                        win_clean, self.perm_order
                    )

        out: dict[str, pd.DataFrame] = {}
        if self.include_apen:
            out["entropy_apen"] = pd.DataFrame(
                apen_mat, index=idx, columns=assets, dtype=np.float64
            )
        if self.include_sampen:
            out["entropy_sampen"] = pd.DataFrame(
                samp_mat, index=idx, columns=assets, dtype=np.float64
            )
        if self.include_perm:
            out["entropy_perm"] = pd.DataFrame(
                perm_mat, index=idx, columns=assets, dtype=np.float64
            )
        return self._attach(data, features=out)


def _modwt_filters(wavelet: Literal["haar", "db4"]) -> tuple[np.ndarray, np.ndarray]:
    if wavelet == "haar":
        g = np.array([0.5, 0.5], dtype=np.float64)
        h = np.array([0.5, -0.5], dtype=np.float64)
        return g, h
    if wavelet == "db4":
        s3 = math.sqrt(3.0)
        denom = 4.0 * math.sqrt(2.0)
        g_orth = np.array(
            [
                (1.0 + s3) / denom,
                (3.0 + s3) / denom,
                (3.0 - s3) / denom,
                (1.0 - s3) / denom,
            ],
            dtype=np.float64,
        )
        g = g_orth / math.sqrt(2.0)
        h = np.array(
            [((-1.0) ** l_i) * g[3 - l_i] for l_i in range(4)], dtype=np.float64
        )
        return g, h
    raise ValueError(f"Unsupported wavelet '{wavelet}'. Choose 'haar' or 'db4'.")


def _one_sided_hp_weights(length: int, lamb: float) -> np.ndarray:
    """Compute last row of ``(I + lambda * D2^T D2)^{-1}`` for exact causal HP trend."""
    d2 = np.diff(np.eye(length, dtype=np.float64), n=2, axis=0)
    mat = np.eye(length, dtype=np.float64) + float(lamb) * (d2.T @ d2)
    e_last = np.zeros(length, dtype=np.float64)
    e_last[-1] = 1.0
    return np.linalg.solve(mat, e_last)


class CausalDenoisingTransformer(BaseFeatureTransformer):
    """Causal MODWT (à-trous) wavelet decomposition and one-sided Hodrick-Prescott filter."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        levels: int = 3,
        *,
        wavelet: Literal["haar", "db4"] = "haar",
        energy_window: int = 20,
        include_hp: bool = True,
        hp_lambda: float = 1600.0,
        hp_window: int = 60,
        use_log_prices: bool = True,
    ) -> None:
        self.levels = max(1, int(levels))
        self.wavelet: Literal["haar", "db4"] = wavelet
        self.energy_window = max(2, int(energy_window))
        self.include_hp = bool(include_hp)
        self.hp_lambda = max(1.0, float(hp_lambda))
        self.hp_window = max(8, int(hp_window))
        self.use_log_prices = bool(use_log_prices)

        produced: list[str] = [
            "wavelet_smooth",
            *(f"wavelet_detail_energy_{j}" for j in range(1, self.levels + 1)),
        ]
        if self.include_hp:
            produced.extend(["hp_trend", "hp_cycle"])
        self.requires = ()
        self.produces = tuple(produced)

    @staticmethod
    def _causal_modwt_1d(
        x: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        levels: int,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        n_obs = len(x)
        filt_len = len(g)
        v_prev = x.copy()
        details: list[np.ndarray] = []

        for j in range(1, levels + 1):
            stride = 1 << (j - 1)
            max_lag = (filt_len - 1) * stride
            v_next = np.full(n_obs, np.nan, dtype=np.float64)
            w_next = np.full(n_obs, np.nan, dtype=np.float64)
            if n_obs > max_lag:
                acc_v = np.zeros(n_obs - max_lag, dtype=np.float64)
                acc_w = np.zeros(n_obs - max_lag, dtype=np.float64)
                valid = np.ones(n_obs - max_lag, dtype=bool)
                for l_i in range(filt_len):
                    lag = l_i * stride
                    seg = v_prev[max_lag - lag : n_obs - lag]
                    seg_ok = np.isfinite(seg)
                    valid &= seg_ok
                    seg_clean = np.where(seg_ok, seg, 0.0)
                    acc_v += float(g[l_i]) * seg_clean
                    acc_w += float(h[l_i]) * seg_clean
                acc_v[~valid] = np.nan
                acc_w[~valid] = np.nan
                v_next[max_lag:] = acc_v
                w_next[max_lag:] = acc_w
            details.append(w_next)
            v_prev = v_next
        return v_prev, details

    @staticmethod
    def _one_sided_hp_1d(x: np.ndarray, hp_window: int, hp_lambda: float) -> np.ndarray:
        n_obs = len(x)
        trend = np.full(n_obs, np.nan, dtype=np.float64)
        if n_obs == 0:
            return trend

        w_full = min(hp_window, n_obs)
        full_weights = _one_sided_hp_weights(w_full, hp_lambda) if w_full >= 4 else None

        # Burn-in prefix for t < w_full - 1
        for t in range(min(w_full - 1, n_obs)):
            if not np.isfinite(x[t]):
                continue
            win = x[: t + 1]
            if not np.all(np.isfinite(win)):
                continue
            if len(win) < 4:
                trend[t] = x[t]
            else:
                w_burn = _one_sided_hp_weights(len(win), hp_lambda)
                trend[t] = float(w_burn @ win)

        if full_weights is not None and n_obs >= w_full:
            windows = np.lib.stride_tricks.sliding_window_view(x, window_shape=w_full)
            valid = np.all(np.isfinite(windows), axis=1)
            if np.any(valid):
                trend_slice = trend[w_full - 1 :]
                trend_slice[valid] = windows[valid] @ full_weights
        return trend

    def transform(self, data: MarketData) -> MarketData:
        prices = data.prices
        idx = prices.index
        assets = list(prices.columns)
        src_np = prices.to_numpy(dtype=np.float64)
        if self.use_log_prices:
            src_np = np.where(
                src_np > 0.0, np.log(np.clip(src_np, 1e-12, None)), np.nan
            )

        t_len, n_assets = src_np.shape
        g_filt, h_filt = _modwt_filters(self.wavelet)
        smooth_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        detail_mats = [
            np.full((t_len, n_assets), np.nan, dtype=np.float64)
            for _ in range(self.levels)
        ]
        hp_trend_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)

        for j in range(n_assets):
            col = src_np[:, j]
            sm, dets = self._causal_modwt_1d(col, g_filt, h_filt, self.levels)
            smooth_mat[:, j] = sm
            for lv in range(self.levels):
                detail_mats[lv][:, j] = dets[lv] ** 2
            if self.include_hp:
                hp_trend_mat[:, j] = self._one_sided_hp_1d(
                    col, self.hp_window, self.hp_lambda
                )

        out: dict[str, pd.DataFrame] = {
            "wavelet_smooth": pd.DataFrame(
                smooth_mat, index=idx, columns=assets, dtype=np.float64
            )
        }
        min_p = max(2, self.energy_window // 3)
        for lv in range(self.levels):
            det_df = pd.DataFrame(
                detail_mats[lv], index=idx, columns=assets, dtype=np.float64
            )
            out[f"wavelet_detail_energy_{lv + 1}"] = det_df.rolling(
                window=self.energy_window, min_periods=min_p
            ).mean()

        if self.include_hp:
            trend_df = pd.DataFrame(
                hp_trend_mat, index=idx, columns=assets, dtype=np.float64
            )
            src_df = pd.DataFrame(src_np, index=idx, columns=assets, dtype=np.float64)
            out["hp_trend"] = trend_df
            out["hp_cycle"] = src_df - trend_df

        return self._attach(data, features=out)


class IBSAndTSMOMTransformer(BaseFeatureTransformer):
    """Internal Bar Strength (IBS) and Multi-Horizon Volatility-Scaled TSMOM."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        horizons: Sequence[int] = (21, 63, 126, 252),
        *,
        vol_window: int = 21,
        high_key: str = "high",
        low_key: str = "low",
        include_ibs: bool = True,
        clip_z: float = 3.0,
    ) -> None:
        self.horizons = tuple(max(1, int(h)) for h in horizons)
        self.vol_window = max(2, int(vol_window))
        self.high_key = high_key
        self.low_key = low_key
        self.include_ibs = bool(include_ibs)
        self.clip_z = float(max(0.5, clip_z))

        produced: list[str] = []
        if self.include_ibs:
            produced.append("ibs")
        produced.extend(f"tsmom_{h}d" for h in self.horizons)
        self.requires = ()
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        prices = data.prices
        idx = prices.index
        assets = list(prices.columns)
        out: dict[str, pd.DataFrame] = {}

        if self.include_ibs:
            if self.high_key in data.features and self.low_key in data.features:
                high_p = data.features[self.high_key].reindex(index=idx, columns=assets)
                low_p = data.features[self.low_key].reindex(index=idx, columns=assets)
            else:
                high_p = prices.rolling(window=2, min_periods=1).max()
                low_p = prices.rolling(window=2, min_periods=1).min()
            rng = (high_p - low_p).clip(lower=1e-12)
            out["ibs"] = ((prices - low_p) / rng).clip(0.0, 1.0)

        ann_vol = (
            context.rolling_vol(data, window=self.vol_window, annualize=1.0)
            if context is not None
            else prices.pct_change(fill_method=None)
            .rolling(window=self.vol_window, min_periods=max(2, self.vol_window // 3))
            .std()
        ).clip(lower=1e-6)

        for h in self.horizons:
            raw_mom = prices / prices.shift(h) - 1.0
            scaled_mom = raw_mom / (ann_vol * math.sqrt(float(h)) + 1e-8)
            out[f"tsmom_{h}d"] = scaled_mom.clip(-self.clip_z, self.clip_z)

        return self._attach(data, features=out)


__all__ = [
    "CausalDenoisingTransformer",
    "CausalMiniRocketTransformer",
    "EntropyTransformer",
    "IBSAndTSMOMTransformer",
]
