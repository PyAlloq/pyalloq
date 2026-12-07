from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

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
        role = (
            data.feature_metadata[self.target_feature].role
            if self.target_feature in data.feature_metadata
            else self.role
        )
        meta = {
            self.out_col: FeatureMeta(
                name=self.out_col,
                scope=scope,
                role=role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                dependencies=(self.target_feature,),
            )
        }
        return self._attach(data, features={self.out_col: z_df}, metadata=meta)


class RollingRobustScaler(BaseFeatureTransformer):
    """Causal rolling median / MAD or IQR robust scaler."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        target_features: str | Sequence[str],
        window: int = 252,
        *,
        method: Literal["mad", "iqr"] = "mad",
        clip: float | None = 5.0,
        suffix: str | None = None,
        in_place: bool = False,
        eps: float = 1e-8,
    ) -> None:
        self.targets: tuple[str, ...] = (
            (target_features,)
            if isinstance(target_features, str)
            else tuple(target_features)
        )
        if not self.targets:
            raise ValueError(
                "RollingRobustScaler requires at least one target feature."
            )
        self.window = max(3, int(window))
        self.method: Literal["mad", "iqr"] = method
        self.clip = float(clip) if clip is not None else None
        self.suffix = suffix if suffix is not None else f"robust_{self.window}"
        self.in_place = bool(in_place)
        self.eps = max(1e-12, float(eps))

        self.requires = self.targets
        self.produces = (
            self.targets
            if self.in_place
            else tuple(f"{k}_{self.suffix}" for k in self.targets)
        )

    def transform(self, data: MarketData) -> MarketData:
        min_p = max(2, self.window // 3)
        out_features = {}
        out_meta: dict[str, FeatureMeta] = {}

        for src_key, out_key in zip(self.targets, self.produces, strict=True):
            df = data.features[src_key]
            med = df.rolling(window=self.window, min_periods=min_p).median()
            if self.method == "mad":
                scale = 1.4826 * (
                    (df - med)
                    .abs()
                    .rolling(window=self.window, min_periods=min_p)
                    .median()
                )
            elif self.method == "iqr":
                q75 = df.rolling(window=self.window, min_periods=min_p).quantile(0.75)
                q25 = df.rolling(window=self.window, min_periods=min_p).quantile(0.25)
                scale = (q75 - q25) / 1.3489795
            else:
                raise ValueError(f"Unsupported robust scaling method '{self.method}'.")

            scaled = (df - med) / (scale + self.eps)
            if self.clip is not None:
                scaled = scaled.clip(-self.clip, self.clip)

            scope = data.infer_feature_scope(src_key)
            role = (
                data.feature_metadata[src_key].role
                if src_key in data.feature_metadata
                else self.role
            )
            out_features[out_key] = scaled
            out_meta[out_key] = FeatureMeta(
                name=out_key,
                scope=scope,
                role=role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                dependencies=(src_key,),
            )

        return self._attach(data, features=out_features, metadata=out_meta)


__all__ = ["RollingRobustScaler", "RollingZScoreScaler"]
