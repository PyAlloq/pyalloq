"""Frozen value-object configurations for ``pyalloq-agents``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

from pyalloq_core.clock import DecisionClock

ReasoningEffortLevel = Literal["none", "low", "medium", "high"]


@dataclass(frozen=True, slots=True)
class UsageLimits:
    """Hard per-run request, token, and USD spend caps."""

    max_requests: int | None = 500
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_cost_usd: float | None = None

    def __post_init__(self) -> None:
        for attr in (
            "max_requests",
            "max_input_tokens",
            "max_output_tokens",
            "max_total_tokens",
        ):
            val = getattr(self, attr)
            if val is not None and val < 0:
                raise ValueError(f"{attr} must be >= 0.")
        if self.max_cost_usd is not None and self.max_cost_usd < 0.0:
            raise ValueError("max_cost_usd must be >= 0.0.")


@dataclass(frozen=True, slots=True)
class FallbackPolicy:
    """Controls fail-safe degradation vs strict error propagation."""

    strict: bool = False
    max_fallback_rate: float = 0.20
    warn_on_fallback_breach: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.max_fallback_rate <= 1.0):
            raise ValueError("max_fallback_rate must be in [0.0, 1.0].")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """HTTP/SDK transient retry policy with bounded exponential backoff + jitter."""

    max_retries: int = 2
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 15.0
    jitter_fraction: float = 0.25
    connect_timeout_seconds: float = 10.0
    read_timeout_seconds: float = 60.0
    retryable_status_codes: tuple[int, ...] = (408, 409, 429, 500, 502, 503, 504)


@dataclass(frozen=True, slots=True)
class RateLimitConfig:
    """Token-bucket rate limit configuration per provider."""

    requests_per_second: float = 10.0
    burst_capacity: int = 20

    def __post_init__(self) -> None:
        if self.requests_per_second <= 0.0:
            raise ValueError("requests_per_second must be positive.")
        if self.burst_capacity < 1:
            raise ValueError("burst_capacity must be >= 1.")


@dataclass(frozen=True, slots=True)
class CircuitBreakerConfig:
    """Per-provider circuit breaker thresholds."""

    failure_threshold: int = 5
    recovery_timeout_seconds: float = 30.0


@dataclass(frozen=True, slots=True)
class ReasoningEffortConfig:
    """Controls provider reasoning effort with empirical cost/accuracy guardrails.

    References:
        Chen & Wang (2026), *The Price of Thought* (arXiv:2609.30705): raising
        reasoning effort across financial tasks produced no reliable net benefit
        while inflating token bills.
    """

    effort: ReasoningEffortLevel = "none"
    warn_on_high: bool = True

    def __post_init__(self) -> None:
        if self.effort == "high" and self.warn_on_high:
            warnings.warn(
                "ReasoningEffortConfig(effort='high'): empirical audits (The Price of "
                "Thought, arXiv:2609.30705) show high test-time reasoning depth rarely "
                "improves post-cost portfolio Sharpe vs. coordination and schema rigor.",
                UserWarning,
                stacklevel=2,
            )


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """Per-1M-token USD pricing for a model."""

    input_usd_per_1m: float
    output_usd_per_1m: float


DEFAULT_MODEL_PRICING: dict[str, ModelPrice] = {
    "gpt-4o": ModelPrice(2.50, 10.00),
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    "gpt-4.1": ModelPrice(2.00, 8.00),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60),
    "gemini-2.5-pro": ModelPrice(1.25, 10.00),
    "gemini-2.5-flash": ModelPrice(0.15, 0.60),
    "mistral-large-latest": ModelPrice(2.00, 6.00),
    "mistral-small-latest": ModelPrice(0.10, 0.30),
    "anthropic/claude-3.5-sonnet": ModelPrice(3.00, 15.00),
    "meta-llama/llama-3.3-70b-instruct": ModelPrice(0.12, 0.30),
    "qwen/qwen-2.5-72b-instruct": ModelPrice(0.15, 0.40),
}


@dataclass(frozen=True, slots=True)
class PricingTable:
    """Configurable token pricing lookup with graceful unknown-model fallback."""

    prices: dict[str, ModelPrice] = field(
        default_factory=lambda: dict(DEFAULT_MODEL_PRICING)
    )

    def lookup(self, model_id: str) -> ModelPrice | None:
        """Resolve exact or suffix-matched pricing for ``model_id``."""
        if model_id in self.prices:
            return self.prices[model_id]
        lowered = model_id.lower()
        for key, price in self.prices.items():
            if lowered == key.lower() or lowered.endswith(f"/{key.lower()}"):
                return price
        return None

    def estimate_usd(
        self, model_id: str, input_tokens: int, output_tokens: int
    ) -> float | None:
        """Estimate USD cost for token counts, returning ``None`` if unknown."""
        price = self.lookup(model_id)
        if price is None:
            return None
        return (max(0, input_tokens) / 1_000_000.0) * price.input_usd_per_1m + (
            max(0, output_tokens) / 1_000_000.0
        ) * price.output_usd_per_1m


__all__ = [
    "DEFAULT_MODEL_PRICING",
    "CircuitBreakerConfig",
    "DecisionClock",
    "FallbackPolicy",
    "ModelPrice",
    "PricingTable",
    "RateLimitConfig",
    "ReasoningEffortConfig",
    "ReasoningEffortLevel",
    "RetryPolicy",
    "UsageLimits",
]
