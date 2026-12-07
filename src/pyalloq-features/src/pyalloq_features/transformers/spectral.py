"""Systemic fragility & random-matrix spectral features: Absorption Ratio & Marchenko-Pastur."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext


class AbsorptionRatioTransformer(BaseFeatureTransformer):
    """Kritzman et al. (2011) PCA Absorption Ratio and standardized AR Shift.

    Measures systemic fragility as the fraction of total asset correlation variance
    explained by the top ``k = ceil(top_fraction * N)`` principal eigenvectors.
    """

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    requires_fit = False

    def __init__(
        self,
        window: int = 60,
        *,
        top_fraction: float = 0.2,
        fast_span: int = 15,
        slow_span: int = 60,
        update_every: int = 5,
        out_col: str = "absorption_ratio",
    ) -> None:
        self.window = max(5, int(window))
        self.top_fraction = float(np.clip(top_fraction, 0.05, 0.95))
        self.fast_span = max(2, int(fast_span))
        self.slow_span = max(self.fast_span + 1, int(slow_span))
        self.update_every = max(1, int(update_every))
        self.out_col = out_col
        self.requires = ()
        self.produces = (self.out_col,)

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        ctx = context if context is not None else ComputeContext()
        corr_map = ctx.rolling_shrunk_corr(
            data, window=self.window, step=self.update_every
        )
        idx = data.prices.index
        n_assets = len(data.prices.columns)
        ts_to_pos = {pd.Timestamp(ts): pos for pos, ts in enumerate(idx)}
        ar_vals = np.full(len(idx), np.nan, dtype=np.float64)

        if corr_map and n_assets > 0:
            k = max(1, math.ceil(self.top_fraction * n_assets))
            for ts, corr in corr_map.items():
                pos = ts_to_pos.get(ts)
                if pos is None:
                    continue
                evals = np.linalg.eigvalsh(corr)[::-1]
                evals = np.clip(evals, 0.0, None)
                total = float(np.sum(evals))
                ar_vals[pos] = (
                    float(np.sum(evals[:k]) / total) if total > 1e-12 else 1.0
                )

        ar_series = pd.Series(ar_vals, index=idx, dtype=np.float64)

        # Causal forward-fill only (no bfill!)
        ar_ff = ar_series.ffill()
        ar_fast = ar_ff.ewm(span=self.fast_span, min_periods=2).mean()
        ar_slow = ar_ff.ewm(span=self.slow_span, min_periods=2).mean()
        ar_std = ar_ff.rolling(
            window=self.slow_span, min_periods=max(2, self.slow_span // 3)
        ).std()
        ar_shift = (ar_fast - ar_slow) / (ar_std + 1e-8)

        out_df = pd.DataFrame(
            {
                "absorption_ratio": ar_ff,
                "ar_shift": ar_shift,
            },
            index=idx,
            dtype=np.float64,
        )
        return self._attach(data, features={self.out_col: out_df})


class MarchenkoPasturExcessTransformer(BaseFeatureTransformer):
    """Random Matrix Theory Marchenko-Pastur eigenvalue excess & spectral entropy.

    Compares empirical correlation eigenvalues against the random-matrix noise bulk
    upper bound ``lambda_+ = (1 + sqrt(N / window))^2``.
    """

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    requires_fit = False

    def __init__(
        self,
        window: int = 60,
        *,
        update_every: int = 5,
        out_col: str = "mp_eigen_excess",
    ) -> None:
        self.window = max(5, int(window))
        self.update_every = max(1, int(update_every))
        self.out_col = out_col
        self.requires = ()
        self.produces = (self.out_col,)

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        ctx = context if context is not None else ComputeContext()
        corr_map = ctx.rolling_shrunk_corr(
            data, window=self.window, step=self.update_every
        )
        idx = data.prices.index
        n_assets = len(data.prices.columns)
        q = float(max(1, n_assets)) / float(self.window)
        lambda_plus = (1.0 + math.sqrt(q)) ** 2

        ts_to_pos = {pd.Timestamp(ts): pos for pos, ts in enumerate(idx)}
        excess_arr = np.full(len(idx), np.nan, dtype=np.float64)
        frac_arr = np.full(len(idx), np.nan, dtype=np.float64)
        ent_arr = np.full(len(idx), np.nan, dtype=np.float64)

        if corr_map and n_assets > 0:
            log_n = math.log(float(n_assets)) if n_assets > 1 else 1.0
            for ts, corr in corr_map.items():
                pos = ts_to_pos.get(ts)
                if pos is None:
                    continue
                evals = np.linalg.eigvalsh(corr)[::-1]
                evals = np.clip(evals, 1e-12, None)
                total = float(np.sum(evals))
                probs = evals / max(total, 1e-12)
                spec_ent = (
                    float(-np.sum(probs * np.log(probs)) / log_n)
                    if n_assets > 1
                    else 0.0
                )
                excess_arr[pos] = float(evals[0] / max(lambda_plus, 1e-12))
                frac_arr[pos] = float(np.mean(evals > lambda_plus))
                ent_arr[pos] = float(np.clip(spec_ent, 0.0, 1.0))

        excess_s = pd.Series(excess_arr, index=idx, dtype=np.float64)
        frac_s = pd.Series(frac_arr, index=idx, dtype=np.float64)
        ent_s = pd.Series(ent_arr, index=idx, dtype=np.float64)

        out_df = pd.DataFrame(
            {
                "mp_eigen_excess": excess_s.ffill(),
                "mp_signal_fraction": frac_s.ffill(),
                "spectral_entropy": ent_s.ffill(),
            },
            index=idx,
            dtype=np.float64,
        )
        return self._attach(data, features={self.out_col: out_df})


__all__ = ["AbsorptionRatioTransformer", "MarchenkoPasturExcessTransformer"]
