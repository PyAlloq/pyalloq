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


class EmpiricalCovariance(BaseCovarianceEstimator):
    def __init__(self, annualization_factor: float | None = None) -> None:
        self.annualization_factor = annualization_factor

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        returns = compute_clean_returns(
            data.prices, warn_missing=True, context="EmpiricalCovariance"
        )
        if len(returns) < 2:
            raise ValueError(
                "EmpiricalCovariance requires at least 2 valid return observations."
            )
        scale = resolve_annualization_factor(returns, self.annualization_factor)
        cov_df = returns.cov() * scale
        if returns.isna().any().any():
            vals = cov_df.to_numpy(dtype=np.float64)
            diag = np.diag(vals)
            pos_diag = diag[np.isfinite(diag) & (diag > 0.0)]
            fallback_var = float(np.median(pos_diag)) if len(pos_diag) > 0 else 1e-6
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            for i in range(vals.shape[0]):
                if not np.isfinite(diag[i]) or diag[i] <= 0.0:
                    vals[i, i] = fallback_var
            vals = nearest_psd(vals)
            return pd.DataFrame(vals, index=cov_df.index, columns=cov_df.columns)
        return cov_df
