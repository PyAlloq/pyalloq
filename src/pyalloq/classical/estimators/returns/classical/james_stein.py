from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.enums import DataFrequency
from pyalloq_core.interfaces import BaseReturnEstimator
from pyalloq_core.utils import resolve_annualization_factor


class JamesSteinReturnEstimator(BaseReturnEstimator):
    def __init__(
        self,
        frequency: DataFrequency | str | float | None = None,
    ) -> None:
        self.frequency = frequency

    def estimate(
        self,
        data: MarketData,
        **kwargs: Any,
    ) -> pd.Series:
        returns = data.prices.pct_change().dropna()
        scale_factor = resolve_annualization_factor(returns, self.frequency)
        per_mu = returns.mean()
        hist_mu = per_mu * scale_factor

        N = len(hist_mu)
        T = len(returns)
        if N < 3 or T < 2:
            return hist_mu

        # Compute shrinkage in periodic (un-annualized) units with sample size T
        # so the shrinkage weight is invariant to annualization frequency.
        per_mu_array = per_mu.to_numpy(dtype=np.float64)
        grand_mean = float(np.mean(per_mu_array))
        target = np.full(N, grand_mean, dtype=np.float64)

        per_cov = returns.cov().to_numpy(dtype=np.float64)
        inv_cov = np.linalg.pinv(per_cov)

        diff = per_mu_array - target
        denom = float(T * (diff.T @ inv_cov @ diff))

        w = (N - 2) / denom if (np.isfinite(denom) and denom > 0.0) else 1.0
        w = min(max(w, 0.0), 1.0)

        shrunk_per_mu = (1.0 - w) * per_mu_array + w * target

        return pd.Series(shrunk_per_mu * scale_factor, index=data.prices.columns)
