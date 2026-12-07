from __future__ import annotations

from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer


class RollingZScoreScaler(BaseFeatureTransformer):
    """Point-in-Time Z-Score normalization utilizing backward-looking statistics."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA

    def __init__(self, target_feature: str, window: int = 252) -> None:
        self.target_feature = target_feature
        self.window = window
        self.out_col = f"{target_feature}_zscore_{window}"
        self.requires = (target_feature,)
        self.produces = (self.out_col,)

    def transform(self, data: MarketData) -> MarketData:
        df_feature = data.features[self.target_feature]

        rolling_view = df_feature.rolling(
            window=self.window, min_periods=max(1, self.window // 2)
        )
        rolling_mean = rolling_view.mean()
        rolling_std = rolling_view.std()

        epsilon = 1e-8
        z_df = (df_feature - rolling_mean) / (rolling_std + epsilon)
        scope = data.infer_feature_scope(self.target_feature)
        meta = {
            self.out_col: self.build_metadata([self.out_col])[self.out_col].__class__(
                name=self.out_col,
                scope=scope,
                role=data.feature_metadata[self.target_feature].role
                if self.target_feature in data.feature_metadata
                else self.role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                dependencies=(self.target_feature,),
            )
        }
        return self._attach(data, features={self.out_col: z_df}, metadata=meta)
