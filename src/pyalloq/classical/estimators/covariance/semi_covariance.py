from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseCovarianceEstimator
from pyalloq_core.utils import compute_clean_returns, resolve_annualization_factor


class SemiCovariance(BaseCovarianceEstimator):
    def __init__(
        self,
        benchmark_return: float = 0.0,
        annualization_factor: float | None = None,
    ) -> None:
        self.benchmark_return = benchmark_return
        self.annualization_factor = annualization_factor

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        prices = data.prices
        returns = compute_clean_returns(
            prices, warn_missing=True, context="SemiCovariance"
        )
        if len(returns) < 2:
            raise ValueError(
                "SemiCovariance requires at least 2 valid return observations."
            )
        scale = resolve_annualization_factor(returns, self.annualization_factor)

        daily_benchmark = self.benchmark_return / scale
        downside_returns = np.minimum(returns.fillna(0.0) - daily_benchmark, 0.0)

        T = len(returns)
        semi_cov = (downside_returns.T @ downside_returns) / T
        semi_cov = semi_cov * scale

        return pd.DataFrame(
            semi_cov,
            index=prices.columns,
            columns=prices.columns,
        )
