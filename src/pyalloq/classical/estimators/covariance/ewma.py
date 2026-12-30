from typing import Any, cast

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseCovarianceEstimator
from pyalloq_core.utils import (
    compute_clean_returns,
    nearest_psd,
    resolve_annualization_factor,
)


class EWMACovariance(BaseCovarianceEstimator):
    def __init__(
        self,
        span: int = 60,
        annualization_factor: float | None = None,
    ) -> None:
        self.span = span
        self.annualization_factor = annualization_factor

    def estimate(
        self,
        data: MarketData,
        **kwargs: Any,
    ) -> pd.DataFrame:
        returns = compute_clean_returns(
            data.prices, warn_missing=True, context="EWMACovariance"
        )
        if len(returns) < 2:
            raise ValueError(
                "EWMACovariance requires at least 2 valid return observations."
            )
        scale = resolve_annualization_factor(returns, self.annualization_factor)

        ewma_cov_series = returns.ewm(span=self.span).cov()
        latest_date = returns.index[-1]
        latest_cov = ewma_cov_series.xs(latest_date, level=0)

        final_cov = latest_cov * scale
        if final_cov.isna().any().any():
            vals = nearest_psd(final_cov.to_numpy(dtype=float))
            return pd.DataFrame(vals, index=final_cov.index, columns=final_cov.columns)
        return cast(pd.DataFrame, final_cov)
