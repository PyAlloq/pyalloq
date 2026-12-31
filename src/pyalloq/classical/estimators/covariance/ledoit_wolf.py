from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseCovarianceEstimator
from pyalloq_core.utils import (
    compute_clean_returns,
    nearest_psd,
    resolve_annualization_factor,
)
from sklearn.covariance import LedoitWolf  # type: ignore[import-untyped]


class LedoitWolfShrinkage(BaseCovarianceEstimator):
    def __init__(self, annualization_factor: float | None = None) -> None:
        self.annualization_factor = annualization_factor

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        returns = compute_clean_returns(
            data.prices, warn_missing=True, context="LedoitWolfShrinkage"
        )
        if len(returns) < 2:
            raise ValueError(
                "LedoitWolfShrinkage requires at least 2 valid return observations."
            )
        scale = resolve_annualization_factor(returns, self.annualization_factor)
        n_assets = returns.shape[1]

        if returns.isna().any().any():
            complete = returns.dropna()
            if len(complete) >= max(20, 2 * n_assets) and len(complete) >= int(
                0.75 * len(returns)
            ):
                lw = LedoitWolf().fit(complete.values)
                shrunk_cov = lw.covariance_ * scale
            else:
                # Pairwise sample covariance shrunk gently toward scaled identity + PSD projection
                pair_cov = returns.cov().to_numpy(dtype=np.float64)
                diag = np.diag(pair_cov)
                pos_diag = diag[np.isfinite(diag) & (diag > 0.0)]
                fallback_var = float(np.median(pos_diag)) if len(pos_diag) > 0 else 1e-6
                pair_cov = np.nan_to_num(pair_cov, nan=0.0, posinf=0.0, neginf=0.0)
                for i in range(n_assets):
                    if not np.isfinite(diag[i]) or diag[i] <= 0.0:
                        pair_cov[i, i] = fallback_var
                psd = nearest_psd(pair_cov)
                mu_var = float(np.trace(psd)) / max(n_assets, 1)
                shrink = min(0.5, max(0.05, float(n_assets) / max(len(returns), 1)))
                shrunk_cov = (
                    (1.0 - shrink) * psd + shrink * mu_var * np.eye(n_assets)
                ) * scale
        else:
            lw = LedoitWolf().fit(returns.values)
            shrunk_cov = lw.covariance_ * scale

        return pd.DataFrame(
            shrunk_cov, index=data.prices.columns, columns=data.prices.columns
        )
