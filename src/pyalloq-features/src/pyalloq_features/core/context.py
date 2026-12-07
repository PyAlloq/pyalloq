"""Transient per-run memoization context for pyalloq-features pipelines."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from sklearn.covariance import LedoitWolf

T = TypeVar("T")


class ComputeContext:
    """Transient scratchpad caching shared causal intermediates during one pipeline run.

    Never persisted on ``MarketData``; created fresh per ``fit`` / ``transform`` /
    backtest fold and discarded afterwards so no cross-fold state can leak.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[Any, ...], Any] = {}

    def get_or_compute(self, key: tuple[Any, ...], fn: Callable[[], T]) -> T:
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]  # type: ignore[no-any-return]

    def clear(self) -> None:
        self._cache.clear()

    def simple_returns(self, data: MarketData) -> pd.DataFrame:
        def _compute() -> pd.DataFrame:
            return data.prices.pct_change(fill_method=None)

        return self.get_or_compute(("simple_returns", id(data.prices)), _compute)

    def log_returns(self, data: MarketData) -> pd.DataFrame:
        def _compute() -> pd.DataFrame:
            clipped = data.prices.clip(lower=1e-12)
            log_df = cast(pd.DataFrame, np.log(clipped))
            return log_df.diff()

        return self.get_or_compute(("log_returns", id(data.prices)), _compute)

    def rolling_vol(
        self,
        data: MarketData,
        window: int = 21,
        annualize: float = 252.0,
    ) -> pd.DataFrame:
        w = max(2, int(window))
        ann = float(annualize)

        def _compute() -> pd.DataFrame:
            rets = self.simple_returns(data)
            return rets.rolling(window=w, min_periods=max(2, w // 3)).std() * np.sqrt(
                ann
            )

        return self.get_or_compute(("rolling_vol", id(data.prices), w, ann), _compute)

    def rolling_shrunk_corr(
        self,
        data: MarketData,
        window: int = 60,
        step: int = 1,
    ) -> dict[pd.Timestamp, np.ndarray]:
        """Compute causal rolling Ledoit-Wolf correlation matrices every ``step`` bars."""
        w = max(5, int(window))
        s = max(1, int(step))

        def _compute() -> dict[pd.Timestamp, np.ndarray]:
            rets = self.simple_returns(data)
            idx = rets.index
            n_obs, n_assets = rets.shape
            out: dict[pd.Timestamp, np.ndarray] = {}
            if n_obs < w or n_assets == 0:
                return out
            rets_np = rets.to_numpy(dtype=np.float64)
            for t in range(w - 1, n_obs, s):
                win = rets_np[t - w + 1 : t + 1]
                valid_rows = np.all(np.isfinite(win), axis=1)
                win_clean = win[valid_rows]
                if len(win_clean) < 3 or n_assets == 1:
                    corr = np.eye(n_assets, dtype=np.float64)
                else:
                    std = np.std(win_clean, axis=0, ddof=1)
                    std_safe = np.where(std > 1e-10, std, 1.0)
                    z = (win_clean - np.mean(win_clean, axis=0)) / std_safe
                    try:
                        corr = LedoitWolf().fit(z).covariance_.astype(np.float64)
                        d = np.sqrt(np.clip(np.diag(corr), 1e-12, None))
                        corr = corr / np.outer(d, d)
                        np.fill_diagonal(corr, 1.0)
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        corr = np.eye(n_assets, dtype=np.float64)
                out[pd.Timestamp(idx[t])] = corr
            return out

        return self.get_or_compute(
            ("rolling_shrunk_corr", id(data.prices), w, s), _compute
        )


__all__ = ["ComputeContext"]
