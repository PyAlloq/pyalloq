import inspect
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd

from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import (
    BaseAllocator,
    BaseCovarianceEstimator,
    BaseReturnEstimator,
)
from pyalloq_core.results import OptimizationFailedError, OptimizationResult
from pyalloq_core.state import PortfolioState

SolverFailurePolicy = Literal["raise", "hold", "cash", "equal_weight"]
_VALID_FAILURE_POLICIES = frozenset({"raise", "hold", "cash", "equal_weight"})


def _accepts_kwarg(fn: Any, param_name: str) -> bool:
    """Return True if ``fn`` accepts ``param_name`` explicitly or via ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == param_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class StrategyPipeline:
    def __init__(
        self,
        allocator: BaseAllocator,
        returns_estimator: BaseReturnEstimator | None = None,
        cov_estimator: BaseCovarianceEstimator | None = None,
        allocator_kwargs: dict[str, Any] | None = None,
        on_solver_failure: SolverFailurePolicy = "raise",
    ) -> None:
        if on_solver_failure not in _VALID_FAILURE_POLICIES:
            raise ValueError(
                f"Invalid on_solver_failure={on_solver_failure!r}. "
                f"Expected one of {sorted(_VALID_FAILURE_POLICIES)}."
            )
        self.allocator = allocator
        needs_returns = bool(getattr(allocator, "requires_returns", True))
        needs_cov = bool(getattr(allocator, "requires_cov", True))

        self.returns_estimator: BaseReturnEstimator | None
        if returns_estimator is None and needs_returns:
            from pyalloq.classical.estimators.returns.classical.ewma import (
                EWMAReturnEstimator,
            )

            self.returns_estimator = EWMAReturnEstimator()
        else:
            self.returns_estimator = returns_estimator

        self.cov_estimator: BaseCovarianceEstimator | None
        if cov_estimator is None and needs_cov:
            from pyalloq.classical.estimators.covariance.empirical import (
                EmpiricalCovariance,
            )

            self.cov_estimator = EmpiricalCovariance()
        else:
            self.cov_estimator = cov_estimator
        self.allocator_kwargs = allocator_kwargs or {}
        self.on_solver_failure: SolverFailurePolicy = on_solver_failure
        self.last_result: OptimizationResult | None = None

    def _supports_portfolio_state(self) -> bool:
        """Return True if the active allocator's ``allocate`` method accepts ``portfolio_state``."""
        return _accepts_kwarg(self.allocator.allocate, "portfolio_state")

    def generate_result(
        self,
        data: MarketData,
        current_weights: pd.Series | None = None,
        portfolio_state: PortfolioState | None = None,
    ) -> OptimizationResult:
        expected_returns = (
            self.returns_estimator.estimate(data)
            if self.returns_estimator is not None
            else None
        )
        cov_matrix = (
            self.cov_estimator.estimate(data)
            if self.cov_estimator is not None
            else None
        )

        call_kwargs = dict(self.allocator_kwargs)
        if current_weights is not None and "current_weights" not in call_kwargs:
            call_kwargs["current_weights"] = current_weights
        if (
            portfolio_state is not None
            and "portfolio_state" not in call_kwargs
            and self._supports_portfolio_state()
        ):
            call_kwargs["portfolio_state"] = portfolio_state

        result = self.allocator.allocate(
            data,
            cov_matrix=cov_matrix,
            expected_returns=expected_returns,
            **call_kwargs,
        )
        self.last_result = result
        return result

    def generate_weights(
        self,
        data: MarketData,
        current_weights: pd.Series | None = None,
        portfolio_state: PortfolioState | None = None,
    ) -> pd.Series:
        result = self.generate_result(
            data,
            current_weights=current_weights,
            portfolio_state=portfolio_state,
        )

        if result.is_failed:
            alloc_name = self.allocator.__class__.__name__
            as_of = (
                portfolio_state.as_of
                if portfolio_state is not None
                else (data.prices.index[-1] if not data.prices.empty else None)
            )
            msg = (
                f"Optimization failed for {alloc_name} "
                f"(status={result.status!r}, as_of={as_of})."
            )
            policy = self.on_solver_failure
            if policy == "raise":
                raise OptimizationFailedError(
                    msg,
                    status=result.status,
                    allocator_name=alloc_name,
                    result=result,
                    as_of=as_of,
                )
            warnings.warn(
                f"{msg} Applying fallback policy={policy!r}.",
                UserWarning,
                stacklevel=2,
            )
            cols = data.prices.columns
            if policy == "hold":
                if current_weights is not None:
                    return current_weights.reindex(cols, fill_value=0.0).astype(float)
                return pd.Series(0.0, index=cols, dtype=float)
            if policy == "equal_weight":
                if not data.prices.empty:
                    latest = data.prices.iloc[-1].to_numpy(dtype=np.float64)
                    valid = np.isfinite(latest) & (latest > 0.0)
                    if np.any(valid):
                        vals = np.where(valid, 1.0 / float(np.sum(valid)), 0.0)
                        return pd.Series(vals, index=cols, dtype=float)
                if len(cols) > 0:
                    return pd.Series(1.0 / len(cols), index=cols, dtype=float)
                return pd.Series(dtype=float)
            return pd.Series(0.0, index=cols, dtype=float)

        return (
            result.clean_weights()
            if hasattr(result, "clean_weights")
            else result.weights
        )
