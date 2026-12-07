from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope
from pyalloq_features.core import (
    BaseFeatureTransformer,
    ComputeContext,
    CyclicDependencyError,
    InSampleFitError,
    MissingDependencyError,
    TemporalFeaturePipeline,
    UnfittedTransformerError,
)


class _ReturnsProducer(BaseFeatureTransformer):
    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires = ()
    produces = ("ret_1d",)

    def __init__(self) -> None:
        self.calls = 0

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self, data: MarketData, context: ComputeContext | None = None
    ) -> MarketData:
        self.calls += 1
        rets = (
            context.simple_returns(data).fillna(0.0)
            if context is not None
            else data.prices.pct_change().fillna(0.0)
        )
        return self._attach(data, features={"ret_1d": rets})


class _ContextVolConsumer(BaseFeatureTransformer):
    scope = FeatureScope.ASSET
    role = FeatureRole.RISK
    requires = ("ret_1d",)
    produces = ("ctx_vol",)

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self, data: MarketData, context: ComputeContext | None = None
    ) -> MarketData:
        if context is not None:
            # Should hit memoized simple_returns inside context
            _ = context.simple_returns(data)
            vol = context.rolling_vol(data, window=5).fillna(0.0)
        else:
            vol = data.features["ret_1d"].rolling(5).std().fillna(0.0)
        return self._attach(data, features={"ctx_vol": vol})


class _StatefulMeanCenter(BaseFeatureTransformer):
    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires = ("ret_1d",)
    produces = ("ret_centered",)
    requires_fit = True

    def __init__(self) -> None:
        self.train_mean_: pd.Series | None = None

    def fit(
        self, data: MarketData, *, context: ComputeContext | None = None
    ) -> _StatefulMeanCenter:
        self.train_mean_ = data.features["ret_1d"].mean(axis=0)
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        assert self.train_mean_ is not None
        centered = data.features["ret_1d"] - self.train_mean_
        return self._attach(data, features={"ret_centered": centered})


class _DownstreamOfStateful(BaseFeatureTransformer):
    scope = FeatureScope.ASSET
    role = FeatureRole.CONTEXT
    requires = ("ret_centered",)
    produces = ("ret_centered_abs",)
    requires_fit = False

    def transform(self, data: MarketData) -> MarketData:
        return self._attach(
            data, features={"ret_centered_abs": data.features["ret_centered"].abs()}
        )


def _sample_md() -> MarketData:
    idx = pd.date_range("2025-01-01", periods=30, freq="B")
    rng = np.random.default_rng(7)
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=(30, 3)), axis=0)),
        index=idx,
        columns=["A", "B", "C"],
    )
    return MarketData(prices=prices)


def test_dag_topological_order_and_copy_on_write() -> None:
    md = _sample_md()
    orig_keys = set(md.features.keys())

    # Register consumer BEFORE producer -> topological sort resolves it
    pipe = TemporalFeaturePipeline([_ContextVolConsumer(), _ReturnsProducer()])
    ordered = pipe.resolve_order()
    assert isinstance(ordered[0], _ReturnsProducer)
    assert isinstance(ordered[1], _ContextVolConsumer)

    out = pipe.run(md)
    assert "ret_1d" in out.features
    assert "ctx_vol" in out.features
    # Original MarketData was NOT mutated
    assert set(md.features.keys()) == orig_keys


def test_missing_and_cyclic_dependencies_raise() -> None:
    md = _sample_md()

    pipe_missing = TemporalFeaturePipeline([_ContextVolConsumer()])
    with pytest.raises(MissingDependencyError):
        pipe_missing.run(md)

    class _CycleA(BaseFeatureTransformer):
        requires = ("b_feat",)
        produces = ("a_feat",)

        def transform(self, data: MarketData) -> MarketData:
            return data

    class _CycleB(BaseFeatureTransformer):
        requires = ("a_feat",)
        produces = ("b_feat",)

        def transform(self, data: MarketData) -> MarketData:
            return data

    pipe_cycle = TemporalFeaturePipeline([_CycleA(), _CycleB()])
    with pytest.raises(CyclicDependencyError):
        pipe_cycle.resolve_order()


def test_compute_context_memoization() -> None:
    md = _sample_md()
    ctx = ComputeContext()
    calls = 0

    def _expensive() -> int:
        nonlocal calls
        calls += 1
        return 42

    assert ctx.get_or_compute(("k", 1), _expensive) == 42
    assert ctx.get_or_compute(("k", 1), _expensive) == 42
    assert calls == 1

    r1 = ctx.simple_returns(md)
    r2 = ctx.simple_returns(md)
    assert r1 is r2


def test_stateful_guardrails_phase_splitting_clone_and_views() -> None:
    md = _sample_md()
    pipe = TemporalFeaturePipeline(
        [
            _DownstreamOfStateful(),  # depends on stateful output, even if registered out of order
            _StatefulMeanCenter(),
            _ContextVolConsumer(),
            _ReturnsProducer(),
        ]
    )

    # Running with unfitted stateful step raises InSampleFitError by default
    with pytest.raises(InSampleFitError):
        pipe.run(md)

    # Calling transform() directly on unfitted stateful pipeline raises UnfittedTransformerError
    with pytest.raises(UnfittedTransformerError):
        pipe.transform(md)

    # split_phases separates online prefix from stateful suffix (including transitive dependent)
    online_pipe, stateful_pipe = pipe.split_phases()
    assert len(online_pipe.steps) == 2
    assert len(stateful_pipe.steps) == 2
    assert isinstance(stateful_pipe.steps[0], _StatefulMeanCenter)
    assert isinstance(stateful_pipe.steps[1], _DownstreamOfStateful)

    # Fit and clone resets fitted state
    online_md = online_pipe.run(md)
    fitted_stateful = stateful_pipe.clone()
    out_md = fitted_stateful.fit_transform(online_md)
    assert "ret_centered_abs" in out_md.features
    assert fitted_stateful.steps[0].is_fitted is True

    fresh_clone = fitted_stateful.clone()
    assert fresh_clone.steps[0].is_fitted is False

    # Consumer view projection filters by role/scope
    rl_view = TemporalFeaturePipeline.view_for(out_md, "rl")
    assert "ret_1d" in rl_view.features
    assert "ctx_vol" in rl_view.features
    assert "ret_centered_abs" not in rl_view.features  # CONTEXT excluded from RL

    agents_view = TemporalFeaturePipeline.view_for(out_md, "agents")
    assert "ret_centered_abs" in agents_view.features  # CONTEXT included for agents
    assert "ctx_vol" in agents_view.features
