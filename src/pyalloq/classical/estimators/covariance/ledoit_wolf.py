from typing import Any

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseCovarianceEstimator
from pyalloq_core.utils import resolve_annualization_factor
from sklearn.covariance import LedoitWolf  # type: ignore[import-untyped]


class LedoitWolfShrinkage(BaseCovarianceEstimator):
    def __init__(self, annualization_factor: float | None = None) -> None:
        self.annualization_factor = annualization_factor

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        returns = data.prices.pct_change().dropna()
        scale = resolve_annualization_factor(returns, self.annualization_factor)

        lw = LedoitWolf().fit(returns.values)
        shrunk_cov = lw.covariance_ * scale

        return pd.DataFrame(
            shrunk_cov, index=data.prices.columns, columns=data.prices.columns
        )
