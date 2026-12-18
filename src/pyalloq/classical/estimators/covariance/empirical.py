from typing import Any

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseCovarianceEstimator
from pyalloq_core.utils import resolve_annualization_factor


class EmpiricalCovariance(BaseCovarianceEstimator):
    def __init__(self, annualization_factor: float | None = None) -> None:
        self.annualization_factor = annualization_factor

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        returns = data.prices.pct_change().dropna()
        scale = resolve_annualization_factor(returns, self.annualization_factor)
        cov_matrix = returns.cov() * scale

        return cov_matrix
