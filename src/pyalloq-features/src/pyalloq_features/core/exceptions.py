"""Exceptions for pyalloq-features pipelines, dependency graphs, and causality checks."""

from __future__ import annotations


class FeaturePipelineError(Exception):
    """Base exception for all pyalloq-features pipeline and transformer errors."""


class MissingDependencyError(FeaturePipelineError):
    """Raised when a transformer requires an upstream feature that is not produced."""


class CyclicDependencyError(FeaturePipelineError):
    """Raised when transformer requires/produces declarations form a cycle."""


class CausalityViolationError(FeaturePipelineError):
    """Raised when a causal invariant or point-in-time boundary is violated."""


class InSampleFitError(FeaturePipelineError):
    """Raised when `.run()` encounters an unfitted stateful transformer without explicit opt-in."""


class UnfittedTransformerError(FeaturePipelineError):
    """Raised when `.transform()` is called on a stateful transformer before `.fit()`."""


__all__ = [
    "CausalityViolationError",
    "CyclicDependencyError",
    "FeaturePipelineError",
    "InSampleFitError",
    "MissingDependencyError",
    "UnfittedTransformerError",
]
