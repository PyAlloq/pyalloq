from typing import Any

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.enums import DataFrequency
from pyalloq_core.interfaces import BaseReturnEstimator
from pyalloq_core.utils import compute_clean_returns, resolve_annualization_factor


class EWMAReturnEstimator(BaseReturnEstimator):
    def __init__(
        self,
        span: int = 252,
        frequency: DataFrequency | str | float | None = None,
    ) -> None:
        self.span = span
        self.frequency = frequency

    def estimate(
        self,
        data: MarketData,
        **kwargs: Any,
    ) -> pd.Series:
        daily_returns = compute_clean_returns(
            data.prices, warn_missing=True, context="EWMAReturnEstimator"
        )
        if len(daily_returns) < 1:
            raise ValueError(
                "EWMAReturnEstimator requires at least 2 valid price rows."
            )
        scale_factor = resolve_annualization_factor(daily_returns, self.frequency)
        ewma_daily = daily_returns.ewm(span=self.span, adjust=False).mean()
        expected_returns = ewma_daily.iloc[-1].fillna(0.0) * scale_factor

        return expected_returns
