"""Causal expanding/EWMA scalers and rolling quantile winsorizers."""

from __future__ import annotations

from collections.abc import Sequence

from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer


class ExpandingZScoreScaler(BaseFeatureTransformer):
    """Strictly causal expanding or exponentially-weighted Z-score scaler."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        target_features: str | Sequence[str],
        *,
        min_periods: int = 20,
        ewm_span: int | None = None,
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
                "ExpandingZScoreScaler requires at least one target feature."
            )
        self.min_periods = max(2, int(min_periods))
        self.ewm_span = int(ewm_span) if ewm_span is not None else None
        self.clip = float(clip) if clip is not None else None
        default_suffix = (
            f"ewm_z_{self.ewm_span}" if self.ewm_span is not None else "exp_z"
        )
        self.suffix = suffix if suffix is not None else default_suffix
        self.in_place = bool(in_place)
        self.eps = max(1e-12, float(eps))

        self.requires = self.targets
        self.produces = (
            self.targets
            if self.in_place
            else tuple(f"{k}_{self.suffix}" for k in self.targets)
        )

    def transform(self, data: MarketData) -> MarketData:
        out_features = {}
        out_meta: dict[str, FeatureMeta] = {}

        for src_key, out_key in zip(self.targets, self.produces, strict=True):
            df = data.features[src_key]
            if self.ewm_span is not None:
                ewm_view = df.ewm(span=self.ewm_span, min_periods=self.min_periods)
                mu = ewm_view.mean()
                sd = ewm_view.std()
            else:
                exp_view = df.expanding(min_periods=self.min_periods)
                mu = exp_view.mean()
                sd = exp_view.std()
            scaled = (df - mu) / (sd + self.eps)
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


class CausalWinsorizer(BaseFeatureTransformer):
    """Strictly causal rolling quantile winsorizer clipping tail outliers."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        target_features: str | Sequence[str],
        window: int = 252,
        *,
        lower_q: float = 0.01,
        upper_q: float = 0.99,
        suffix: str | None = None,
        in_place: bool = False,
    ) -> None:
        self.targets: tuple[str, ...] = (
            (target_features,)
            if isinstance(target_features, str)
            else tuple(target_features)
        )
        if not self.targets:
            raise ValueError("CausalWinsorizer requires at least one target feature.")
        self.window = max(5, int(window))
        self.lower_q = float(lower_q)
        self.upper_q = float(upper_q)
        if not (0.0 <= self.lower_q < self.upper_q <= 1.0):
            raise ValueError("Require 0 <= lower_q < upper_q <= 1.")
        self.suffix = suffix if suffix is not None else f"winsor_{self.window}"
        self.in_place = bool(in_place)

        self.requires = self.targets
        self.produces = (
            self.targets
            if self.in_place
            else tuple(f"{k}_{self.suffix}" for k in self.targets)
        )

    def transform(self, data: MarketData) -> MarketData:
        min_p = max(3, self.window // 3)
        out_features = {}
        out_meta: dict[str, FeatureMeta] = {}

        for src_key, out_key in zip(self.targets, self.produces, strict=True):
            df = data.features[src_key]
            q_low = df.rolling(window=self.window, min_periods=min_p).quantile(
                self.lower_q
            )
            q_high = df.rolling(window=self.window, min_periods=min_p).quantile(
                self.upper_q
            )
            clipped = df.clip(lower=q_low, upper=q_high)

            scope = data.infer_feature_scope(src_key)
            role = (
                data.feature_metadata[src_key].role
                if src_key in data.feature_metadata
                else self.role
            )
            out_features[out_key] = clipped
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


__all__ = ["CausalWinsorizer", "ExpandingZScoreScaler"]
