from __future__ import annotations

from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer


class CrossSectionalRank(BaseFeatureTransformer):
    """
    Ranks a feature cross-sectionality across all available assets at timestamp T.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA

    def __init__(self, target_feature: str) -> None:
        self.target_feature = target_feature
        self.out_col = f"{target_feature}_cs_rank"
        self.requires = (target_feature,)
        self.produces = (self.out_col,)

    def transform(self, data: MarketData) -> MarketData:
        df_features = data.features[self.target_feature]
        cs_rank = df_features.rank(axis=1, pct=True)
        return self._attach(data, features={self.out_col: cs_rank})
