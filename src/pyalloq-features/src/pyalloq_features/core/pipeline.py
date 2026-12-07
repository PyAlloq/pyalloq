"""DAG-aware TemporalFeaturePipeline with phase splitting and consumer view projection."""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext
from pyalloq_features.core.exceptions import (
    CyclicDependencyError,
    InSampleFitError,
    MissingDependencyError,
    UnfittedTransformerError,
)

_BASE_INPUT_KEYS: frozenset[str] = frozenset({"prices", "returns"})


class TemporalFeaturePipeline:
    """DAG-aware feature pipeline supporting causal-online vs. fold-stateful splitting."""

    def __init__(
        self,
        steps: Sequence[BaseFeatureTransformer] | None = None,
        *,
        resolve_dag: bool = True,
    ) -> None:
        self.steps: list[BaseFeatureTransformer] = list(steps) if steps else []
        self.resolve_dag = bool(resolve_dag)

    def add(
        self,
        transformer: BaseFeatureTransformer,
        name: str | None = None,
    ) -> TemporalFeaturePipeline:
        if name is not None:
            transformer._pipeline_step_name = name  # type: ignore[attr-defined]
        self.steps.append(transformer)
        return self

    def resolve_order(
        self,
        available_keys: set[str] | None = None,
    ) -> list[BaseFeatureTransformer]:
        """Validate dependencies and return topologically ordered steps."""
        n = len(self.steps)
        if n == 0:
            return []

        if not self.resolve_dag:
            if available_keys is not None:
                known = set(available_keys) | set(_BASE_INPUT_KEYS)
                for step in self.steps:
                    missing = [r for r in step.requires if r not in known]
                    if missing:
                        raise MissingDependencyError(
                            f"{step.__class__.__name__} requires missing feature(s): {missing}"
                        )
                    known.update(step.produces)
            return list(self.steps)

        # Map each produced feature key to its producer step index (latest wins if overridden)
        producer_of: dict[str, int] = {}
        for idx, step in enumerate(self.steps):
            for key in step.produces:
                producer_of[key] = idx

        if available_keys is not None:
            known_or_produced = (
                set(available_keys) | set(_BASE_INPUT_KEYS) | set(producer_of.keys())
            )
            for step in self.steps:
                missing = [r for r in step.requires if r not in known_or_produced]
                if missing:
                    raise MissingDependencyError(
                        f"{step.__class__.__name__} requires missing feature(s): {missing}"
                    )

        adj: list[set[int]] = [set() for _ in range(n)]
        in_deg: list[int] = [0] * n
        for idx, step in enumerate(self.steps):
            for req in step.requires:
                if req in _BASE_INPUT_KEYS:
                    continue
                prod_idx = producer_of.get(req)
                if (
                    prod_idx is not None
                    and prod_idx != idx
                    and idx not in adj[prod_idx]
                ):
                    adj[prod_idx].add(idx)
                    in_deg[idx] += 1

        # Stable Kahn's algorithm: maintain original order via sorted queue / min-index scan
        ready: deque[int] = deque(i for i in range(n) if in_deg[i] == 0)
        ordered_indices: list[int] = []
        while ready:
            # Pick lowest original index among ready nodes for deterministic stable order
            ready_list = sorted(ready)
            cur = ready_list[0]
            ready = deque(ready_list[1:])
            ordered_indices.append(cur)
            for nxt in sorted(adj[cur]):
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    ready.append(nxt)

        if len(ordered_indices) != n:
            raise CyclicDependencyError(
                "Cyclic dependency detected among TemporalFeaturePipeline steps."
            )
        return [self.steps[i] for i in ordered_indices]

    def split_phases(
        self,
    ) -> tuple[TemporalFeaturePipeline, TemporalFeaturePipeline]:
        """Partition pipeline into `(online_prefix, stateful_suffix)` respecting DAG edges.

        Any step with ``requires_fit=True`` and any step transitively consuming its
        outputs are placed into ``stateful_suffix``; all remaining causal-online steps
        go into ``online_prefix``.
        """
        ordered = self.resolve_order()
        stateful_keys: set[str] = set()
        online_steps: list[BaseFeatureTransformer] = []
        stateful_steps: list[BaseFeatureTransformer] = []

        for step in ordered:
            depends_on_stateful = any(req in stateful_keys for req in step.requires)
            if step.requires_fit or depends_on_stateful:
                stateful_steps.append(step)
                stateful_keys.update(step.produces)
            else:
                online_steps.append(step)

        return (
            TemporalFeaturePipeline(online_steps, resolve_dag=self.resolve_dag),
            TemporalFeaturePipeline(stateful_steps, resolve_dag=self.resolve_dag),
        )

    @staticmethod
    def _available_keys(data: MarketData) -> set[str]:
        return (
            set(data.features.keys())
            | set(data.future_features.keys())
            | set(data.relational_features.keys())
            | set(_BASE_INPUT_KEYS)
        )

    def fit(self, data: MarketData) -> TemporalFeaturePipeline:
        ordered = self.resolve_order(self._available_keys(data))
        ctx = ComputeContext()
        curr = data
        for step in ordered:
            step.fit(curr, context=ctx)
            curr = step.transform_with_context(curr, ctx)
        return self

    def transform(self, data: MarketData) -> MarketData:
        ordered = self.resolve_order(self._available_keys(data))
        for step in ordered:
            if step.requires_fit and not step.is_fitted:
                raise UnfittedTransformerError(
                    f"Step '{step.__class__.__name__}' has requires_fit=True and is not fitted. "
                    "Call fit()/fit_transform() or use WalkForwardEngine(feature_pipeline=...)."
                )
        ctx = ComputeContext()
        curr = data
        for step in ordered:
            curr = step.transform_with_context(curr, ctx)
        return curr

    def fit_transform(self, data: MarketData) -> MarketData:
        ordered = self.resolve_order(self._available_keys(data))
        ctx = ComputeContext()
        curr = data
        for step in ordered:
            curr = step.fit_transform(curr, context=ctx)
        return curr

    def run(
        self,
        data: MarketData,
        *,
        allow_in_sample_fit: bool = False,
    ) -> MarketData:
        ordered = self.resolve_order(self._available_keys(data))
        unfitted = [s for s in ordered if s.requires_fit and not s.is_fitted]
        if unfitted:
            if not allow_in_sample_fit:
                names = [s.__class__.__name__ for s in unfitted]
                raise InSampleFitError(
                    f"Stateful transformer(s) {names} are unfitted. Calling run() globally "
                    "would leak across folds; use WalkForwardEngine(feature_pipeline=...), "
                    "call .fit_transform(train_data), or pass allow_in_sample_fit=True."
                )
            return self.fit_transform(data)

        ctx = ComputeContext()
        curr = data
        for step in ordered:
            curr = step.transform_with_context(curr, ctx)
        return curr

    def clone(self) -> TemporalFeaturePipeline:
        """Return a deep copy with ``is_fitted=False`` reset on all stateful steps."""
        cloned_steps: list[BaseFeatureTransformer] = []
        for step in self.steps:
            step_copy = copy.deepcopy(step)
            if step_copy.requires_fit:
                step_copy.is_fitted = False
            cloned_steps.append(step_copy)
        return TemporalFeaturePipeline(cloned_steps, resolve_dag=self.resolve_dag)

    @staticmethod
    def project_view(
        data: MarketData,
        *,
        roles: Sequence[FeatureRole] | None = None,
        scopes: Sequence[FeatureScope] | None = None,
        include_staleness: bool = True,
        include_unannotated: bool = True,
    ) -> MarketData:
        """Project ``MarketData`` to features matching the requested roles and scopes."""
        role_set = set(roles) if roles is not None else None
        if role_set is not None and include_staleness:
            role_set.add(FeatureRole.STALENESS)
        scope_set = set(scopes) if scopes is not None else None

        kept_features = {}
        kept_meta = {}
        for key, df_val in data.features.items():
            meta = data.feature_metadata.get(key)
            if meta is None:
                if not include_unannotated:
                    continue
                inferred_scope = data.infer_feature_scope(key)
                if scope_set is not None and inferred_scope not in scope_set:
                    continue
                kept_features[key] = df_val
                continue
            if role_set is not None and meta.role not in role_set:
                continue
            if scope_set is not None and meta.scope not in scope_set:
                continue
            kept_features[key] = df_val
            kept_meta[key] = meta

        kept_relational = {}
        if scope_set is None or FeatureScope.RELATIONAL in scope_set:
            for rkey, rval in data.relational_features.items():
                meta = data.feature_metadata.get(rkey)
                if meta is not None:
                    if role_set is not None and meta.role not in role_set:
                        continue
                    kept_meta[rkey] = meta
                elif not include_unannotated:
                    continue
                kept_relational[rkey] = rval

        return replace(
            data,
            features=kept_features,
            feature_metadata=kept_meta,
            relational_features=kept_relational,
        )

    @classmethod
    def view_for(
        cls,
        data: MarketData,
        target: Literal["classical", "dl", "rl", "agents"],
    ) -> MarketData:
        """Return a consumer-specific view over ``MarketData``."""
        if target == "classical":
            return cls.project_view(
                data,
                roles=(
                    FeatureRole.ALPHA,
                    FeatureRole.RISK,
                    FeatureRole.REGIME,
                    FeatureRole.LIQUIDITY,
                    FeatureRole.COST,
                    FeatureRole.RELATIONAL,
                ),
                include_staleness=False,
            )
        if target == "dl":
            return cls.project_view(
                data,
                roles=(
                    FeatureRole.ALPHA,
                    FeatureRole.RISK,
                    FeatureRole.REGIME,
                    FeatureRole.LIQUIDITY,
                    FeatureRole.COST,
                    FeatureRole.STALENESS,
                    FeatureRole.EVENT,
                    FeatureRole.CONTEXT,
                    FeatureRole.RELATIONAL,
                ),
                include_staleness=True,
            )
        if target == "rl":
            return cls.project_view(
                data,
                roles=(
                    FeatureRole.ALPHA,
                    FeatureRole.RISK,
                    FeatureRole.REGIME,
                    FeatureRole.LIQUIDITY,
                    FeatureRole.COST,
                    FeatureRole.STALENESS,
                ),
                scopes=(FeatureScope.ASSET, FeatureScope.MACRO),
                include_staleness=True,
            )
        if target == "agents":
            return cls.project_view(
                data,
                roles=(
                    FeatureRole.ALPHA,
                    FeatureRole.RISK,
                    FeatureRole.REGIME,
                    FeatureRole.EVENT,
                    FeatureRole.CONTEXT,
                    FeatureRole.STALENESS,
                ),
                scopes=(FeatureScope.ASSET, FeatureScope.MACRO),
                include_staleness=True,
            )
        raise ValueError(f"Unknown consumer target '{target}'.")


class FeaturePipeline(TemporalFeaturePipeline):
    """Backward-compatible alias for :class:`TemporalFeaturePipeline`."""


__all__ = ["FeaturePipeline", "TemporalFeaturePipeline"]
