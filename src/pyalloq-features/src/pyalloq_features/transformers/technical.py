from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer

_logger = logging.getLogger(__name__)


class TechnicalIndicator(BaseFeatureTransformer):
    """
    Applies TA-Lib functions across the asset columns of a 2D DataFrame.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA

    def __init__(
        self,
        indicator: str,
        source: str = "prices",
        **kwargs: Any,
    ) -> None:
        try:
            import talib  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "TA-Lib is optional. Install with `pip install pyalloq-features[talib]`."
            ) from exc

        self.indicator_name = indicator.upper()
        self.source = source  # prices or a key in data.features
        self.kwargs = kwargs
        self._func = getattr(talib, self.indicator_name)

        params_str = "_".join([str(v) for v in self.kwargs.values()])
        self.out_col = (
            f"{self.indicator_name}_{params_str}" if params_str else self.indicator_name
        )
        self.requires = () if source == "prices" else (source,)
        self.produces = (self.out_col,)

    def transform(self, data: MarketData) -> MarketData:
        if self.source == "prices":
            df_source = data.prices
        else:
            df_source = data.features[self.source]

        df_out = pd.DataFrame(
            index=df_source.index, columns=df_source.columns, dtype=np.float64
        )

        for ticker in df_source.columns:
            asset_series = df_source[ticker].to_numpy()
            try:
                df_out[ticker] = self._func(asset_series, **self.kwargs)
            except Exception as exc:  # noqa: BLE001
                _logger.debug(
                    "TA-Lib %s failed for %s: %s", self.indicator_name, ticker, exc
                )

        return self._attach(data, features={self.out_col: df_out})
