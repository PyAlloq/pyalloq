"""Multi-frequency feature alignment merger combining multiple PIT aligners."""

from __future__ import annotations

from collections.abc import Sequence

from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext


class MultiFrequencyFeatureMerger(BaseFeatureTransformer):
    """Combines multiple PIT/schedule aligners in one step, checking key collisions."""

    scope = FeatureScope.MACRO
    role = FeatureRole.CONTEXT
    requires_fit = False

    def __init__(self, aligners: Sequence[BaseFeatureTransformer]) -> None:
        self.aligners = list(aligners)
        seen: set[str] = set()
        produced: list[str] = []
        for aligner in self.aligners:
            for key in aligner.produces:
                if key in seen:
                    raise ValueError(
                        f"Duplicate feature output key '{key}' in MultiFrequencyFeatureMerger."
                    )
                seen.add(key)
                produced.append(key)
        self.produces = tuple(produced)
        self.requires = ()

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        curr = data
        for aligner in self.aligners:
            curr = aligner.transform_with_context(curr, context)
        return curr


__all__ = ["MultiFrequencyFeatureMerger"]
