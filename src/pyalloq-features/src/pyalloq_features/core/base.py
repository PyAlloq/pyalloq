"""Declarative base contract for all pyalloq-features transformers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import replace

import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import (
    FeatureMeta,
    FeatureRole,
    FeatureScope,
    RelationalTensor,
)

from pyalloq_features.core.context import ComputeContext
from pyalloq_features.core.exceptions import UnfittedTransformerError


class BaseFeatureTransformer(ABC):
    """Abstract interface for all declarative, copy-on-write feature modules.

    Operates on :class:`MarketData` without mutating caller dictionaries in place.
    """

    requires: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    scope: FeatureScope = FeatureScope.ASSET
    role: FeatureRole = FeatureRole.ALPHA
    requires_fit: bool = False
    is_fitted: bool = False
    source: str = "pyalloq_features"
    frequency: str = "daily"

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> BaseFeatureTransformer:
        """Fit any stateful parameters strictly on ``data``."""
        self.is_fitted = True
        return self

    @abstractmethod
    def transform(self, data: MarketData) -> MarketData:
        """Apply transformation and return a new ``MarketData`` with appended features."""
        ...

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        """Execute transformation, optionally leveraging a shared ``ComputeContext``."""
        return self.transform(data)

    def fit_transform(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> MarketData:
        """Fit on ``data`` and return transformed ``MarketData``."""
        self.fit(data, context=context)
        return self.transform_with_context(data, context)

    def _check_is_fitted(self) -> None:
        if self.requires_fit and not self.is_fitted:
            raise UnfittedTransformerError(
                f"{self.__class__.__name__} requires fitting before transform()."
            )

    def build_metadata(
        self,
        produced_keys: Sequence[str] | None = None,
        *,
        overrides: Mapping[str, FeatureMeta] | None = None,
    ) -> dict[str, FeatureMeta]:
        keys = list(produced_keys) if produced_keys is not None else list(self.produces)
        meta: dict[str, FeatureMeta] = {}
        for k in keys:
            if overrides and k in overrides:
                meta[k] = overrides[k]
            else:
                meta[k] = FeatureMeta(
                    name=k,
                    scope=self.scope,
                    role=self.role,
                    source=self.source,
                    frequency=self.frequency,
                    is_causal=True,
                    requires_fit=self.requires_fit,
                    dependencies=tuple(self.requires),
                )
        return meta

    def _attach(
        self,
        data: MarketData,
        *,
        features: Mapping[str, pd.DataFrame] | None = None,
        future_features: Mapping[str, pd.DataFrame] | None = None,
        relational_features: Mapping[str, RelationalTensor] | None = None,
        metadata: Mapping[str, FeatureMeta] | None = None,
    ) -> MarketData:
        """Return a new ``MarketData`` (or subclass) with copy-on-write updated dicts."""
        new_features = dict(data.features)
        if features:
            new_features.update(features)

        new_future = dict(data.future_features)
        if future_features:
            new_future.update(future_features)

        new_rel = dict(data.relational_features)
        if relational_features:
            new_rel.update(relational_features)

        new_meta = dict(data.feature_metadata)
        if metadata:
            new_meta.update(metadata)
        else:
            auto_keys: list[str] = []
            if features:
                auto_keys.extend(features.keys())
            if relational_features:
                for rk in relational_features:
                    new_meta.setdefault(
                        rk,
                        FeatureMeta(
                            name=rk,
                            scope=FeatureScope.RELATIONAL,
                            role=FeatureRole.RELATIONAL,
                            source=self.source,
                            frequency=self.frequency,
                            is_causal=True,
                            requires_fit=self.requires_fit,
                            dependencies=tuple(self.requires),
                        ),
                    )
            if auto_keys:
                new_meta.update(self.build_metadata(auto_keys))

        return replace(
            data,
            features=new_features,
            future_features=new_future,
            relational_features=new_rel,
            feature_metadata=new_meta,
        )


__all__ = ["BaseFeatureTransformer"]
