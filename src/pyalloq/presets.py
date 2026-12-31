"""Curated strategy presets, pipeline factory, and discoverable catalog."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq.classical import (
    CDaRAllocator,
    CustomWeightAllocator,
    EqualWeightAllocator,
    InverseVolatilityAllocator,
    JamesSteinReturnEstimator,
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    MaxDiversificationAllocator,
    MeanCVaRAllocator,
    MultiPeriodMPCAllocator,
    RandomAllocator,
    RiskParityAllocator,
    WassersteinDROAllocator,
)
from pyalloq.ml import HERCAllocator, HRPAllocator, NCOAllocator

SkillLevel = Literal["beginner", "intermediate", "advanced"]
StrategyLike = (
    str
    | BaseAllocator
    | StrategyPipeline
    | Mapping[str, float]
    | pd.Series
    | pd.DataFrame
)


@dataclass(frozen=True)
class StrategyInfo:
    """Metadata and factory entry for a named PyAlloq strategy preset."""

    name: str
    label: str
    level: SkillLevel
    best_for: str
    summary: str
    needs_return_forecast: bool
    allocator_name: str
    builder: Callable[..., StrategyPipeline]


def _build_equal_weight(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=EqualWeightAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=None,
    )


def _build_random(seed: int | None = 42, **kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=RandomAllocator(seed=seed, **kwargs),
        returns_estimator=None,
        cov_estimator=None,
    )


def _build_inverse_vol(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=InverseVolatilityAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_risk_parity(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=RiskParityAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_hrp(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=HRPAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_min_vol(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=MarkowitzAllocator(
            objective=ObjectiveFunction.MIN_VOLATILITY, **kwargs
        ),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_max_sharpe(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=MarkowitzAllocator(objective=ObjectiveFunction.MAX_SHARPE, **kwargs),
        returns_estimator=JamesSteinReturnEstimator(),
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_max_diversification(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=MaxDiversificationAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_herc(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=HERCAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_nco(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=NCOAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_min_cvar(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=MeanCVaRAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_min_cdar(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=CDaRAllocator(**kwargs),
        returns_estimator=None,
        cov_estimator=None,
    )


def _build_multi_period(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=MultiPeriodMPCAllocator(**kwargs),
        returns_estimator=JamesSteinReturnEstimator(),
        cov_estimator=LedoitWolfShrinkage(),
    )


def _build_wasserstein_dro(**kwargs: Any) -> StrategyPipeline:
    return StrategyPipeline(
        allocator=WassersteinDROAllocator(**kwargs),
        returns_estimator=JamesSteinReturnEstimator(),
        cov_estimator=LedoitWolfShrinkage(),
    )


STRATEGY_REGISTRY: dict[str, StrategyInfo] = {
    "equal_weight": StrategyInfo(
        name="equal_weight",
        label="Equal Weight (1/N)",
        level="beginner",
        best_for="Simple baseline benchmark",
        summary="Splits capital evenly across every asset (1/N).",
        needs_return_forecast=False,
        allocator_name="EqualWeightAllocator",
        builder=_build_equal_weight,
    ),
    "random": StrategyInfo(
        name="random",
        label="Random (Dirichlet)",
        level="beginner",
        best_for="Naive dartboard sanity-check baseline",
        summary="Draws random long-only weights summing to 1 from a uniform Dirichlet distribution.",
        needs_return_forecast=False,
        allocator_name="RandomAllocator",
        builder=_build_random,
    ),
    "inverse_vol": StrategyInfo(
        name="inverse_vol",
        label="Inverse Volatility",
        level="beginner",
        best_for="Fast volatility-balanced baseline",
        summary="Sizes each asset inversely to its standalone volatility.",
        needs_return_forecast=False,
        allocator_name="InverseVolatilityAllocator",
        builder=_build_inverse_vol,
    ),
    "risk_parity": StrategyInfo(
        name="risk_parity",
        label="Risk Parity",
        level="beginner",
        best_for="Balanced risk across stocks, bonds & commodities",
        summary="Equalizes each asset's risk contribution using shrunk covariance.",
        needs_return_forecast=False,
        allocator_name="RiskParityAllocator",
        builder=_build_risk_parity,
    ),
    "hrp": StrategyInfo(
        name="hrp",
        label="Hierarchical Risk Parity (HRP)",
        level="beginner",
        best_for="Correlated asset groups without noisy matrix inversion",
        summary="Clusters correlated assets hierarchically and allocates by inverse cluster variance.",
        needs_return_forecast=False,
        allocator_name="HRPAllocator",
        builder=_build_hrp,
    ),
    "min_vol": StrategyInfo(
        name="min_vol",
        label="Minimum Volatility",
        level="beginner",
        best_for="Lowering overall portfolio swings",
        summary="Minimizes portfolio variance with Ledoit-Wolf shrinkage.",
        needs_return_forecast=False,
        allocator_name="MarkowitzAllocator",
        builder=_build_min_vol,
    ),
    "max_sharpe": StrategyInfo(
        name="max_sharpe",
        label="Max Sharpe (Shrunk)",
        level="intermediate",
        best_for="Return-per-unit-risk optimization with shrinkage",
        summary="Maximizes Sharpe ratio using James-Stein returns and Ledoit-Wolf covariance (holds 100% cash if all expected returns <= risk-free rate).",
        needs_return_forecast=True,
        allocator_name="MarkowitzAllocator",
        builder=_build_max_sharpe,
    ),
    "max_diversification": StrategyInfo(
        name="max_diversification",
        label="Maximum Diversification",
        level="intermediate",
        best_for="Maximizing diversification ratio across assets",
        summary="Maximizes the ratio of weighted asset volatilities to portfolio volatility.",
        needs_return_forecast=False,
        allocator_name="MaxDiversificationAllocator",
        builder=_build_max_diversification,
    ),
    "herc": StrategyInfo(
        name="herc",
        label="Hierarchical Equal Risk Contribution",
        level="intermediate",
        best_for="Tree-clustered portfolios with Gap-Index cluster selection",
        summary="Implements Raffinot (2019) HERC: Gap-Index clustering, dendrogram tree allocation, and within-cluster naive risk parity.",
        needs_return_forecast=False,
        allocator_name="HERCAllocator",
        builder=_build_herc,
    ),
    "nco": StrategyInfo(
        name="nco",
        label="Nested Clustered Optimization",
        level="intermediate",
        best_for="Reducing estimation error in clustered universes",
        summary="Solves inner cluster portfolios first, then optimizes across clusters.",
        needs_return_forecast=False,
        allocator_name="NCOAllocator",
        builder=_build_nco,
    ),
    "min_cvar": StrategyInfo(
        name="min_cvar",
        label="Minimum CVaR (Tail Risk)",
        level="intermediate",
        best_for="Limiting severe left-tail losses",
        summary="Minimizes expected shortfall (average loss in the worst 5% of days).",
        needs_return_forecast=False,
        allocator_name="MeanCVaRAllocator",
        builder=_build_min_cvar,
    ),
    "min_cdar": StrategyInfo(
        name="min_cdar",
        label="Minimum CDaR (Drawdown Risk)",
        level="intermediate",
        best_for="Limiting deep peak-to-trough drawdowns",
        summary="Minimizes Conditional Drawdown-at-Risk over worst drawdown episodes.",
        needs_return_forecast=False,
        allocator_name="CDaRAllocator",
        builder=_build_min_cdar,
    ),
    "multi_period": StrategyInfo(
        name="multi_period",
        label="Multi-Period MPC",
        level="advanced",
        best_for="Controlling turnover & trading costs across horizons",
        summary="Plans trades across multiple periods under transaction cost penalties.",
        needs_return_forecast=True,
        allocator_name="MultiPeriodMPCAllocator",
        builder=_build_multi_period,
    ),
    "wasserstein_dro": StrategyInfo(
        name="wasserstein_dro",
        label="Wasserstein DRO",
        level="advanced",
        best_for="Robustness against distribution shifts & forecast error",
        summary="Optimizes worst-case expected utility within a Wasserstein ambiguity ball.",
        needs_return_forecast=True,
        allocator_name="WassersteinDROAllocator",
        builder=_build_wasserstein_dro,
    ),
}


def make_pipeline(
    strategy: StrategyLike = "risk_parity",
    **allocator_kwargs: Any,
) -> StrategyPipeline:
    """
    Resolve a strategy name, ``BaseAllocator``, ``StrategyPipeline``, or custom
    weights (mapping, ``pd.Series``, or ``pd.DataFrame`` schedule) into a
    ready-to-run ``StrategyPipeline`` with sensible shrunk estimator defaults.
    """
    if isinstance(strategy, StrategyPipeline):
        if allocator_kwargs:
            raise ValueError(
                "allocator_kwargs cannot be passed when `strategy` is already a StrategyPipeline."
            )
        return strategy

    if isinstance(strategy, BaseAllocator):
        if allocator_kwargs:
            raise ValueError(
                "allocator_kwargs cannot be passed when `strategy` is an instantiated BaseAllocator."
            )
        cov_est = (
            LedoitWolfShrinkage() if getattr(strategy, "requires_cov", True) else None
        )
        return StrategyPipeline(allocator=strategy, cov_estimator=cov_est)

    if isinstance(strategy, (Mapping, pd.Series, pd.DataFrame)):
        return StrategyPipeline(
            allocator=CustomWeightAllocator(strategy, **allocator_kwargs),
            returns_estimator=None,
            cov_estimator=None,
        )

    if not isinstance(strategy, str):
        raise TypeError(
            "strategy must be a preset name (str), BaseAllocator, StrategyPipeline, "
            "or custom weights (Mapping, Series, or DataFrame)."
        )

    key = strategy.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in STRATEGY_REGISTRY:
        valid = ", ".join(STRATEGY_REGISTRY.keys())
        raise ValueError(
            f"Unknown strategy preset {strategy!r}. Available presets: {valid}"
        )

    return STRATEGY_REGISTRY[key].builder(**allocator_kwargs)


def list_strategies(level: SkillLevel | None = None) -> pd.DataFrame:
    """
    Return a readable table of built-in PyAlloq strategy presets.

    Parameters
    ----------
    level:
        Optional filter: ``"beginner"``, ``"intermediate"``, or ``"advanced"``.
    """
    valid_levels = ("beginner", "intermediate", "advanced")
    if level is not None and level not in valid_levels:
        raise ValueError(
            f"Unknown level {level!r}. Expected one of {valid_levels} or None."
        )

    rows = []
    for info in STRATEGY_REGISTRY.values():
        if level is not None and info.level != level:
            continue
        rows.append(
            {
                "strategy": info.name,
                "level": info.level,
                "best_for": info.best_for,
                "needs_return_forecast": info.needs_return_forecast,
                "allocator": info.allocator_name,
            }
        )
    return pd.DataFrame(rows)


catalog = list_strategies

__all__ = [
    "STRATEGY_REGISTRY",
    "SkillLevel",
    "StrategyInfo",
    "StrategyLike",
    "catalog",
    "list_strategies",
    "make_pipeline",
]
