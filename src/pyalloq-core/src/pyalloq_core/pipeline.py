import inspect
from typing import Any

import pandas as pd

from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import (
    BaseAllocator,
    BaseCovarianceEstimator,
    BaseReturnEstimator,
)
from pyalloq_core.state import PortfolioState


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
    ) -> None:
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

    def _supports_portfolio_state(self) -> bool:
        """Return True if the active allocator's ``allocate`` method accepts ``portfolio_state``."""
        return _accepts_kwarg(self.allocator.allocate, "portfolio_state")

    def generate_weights(
        self,
        data: MarketData,
        current_weights: pd.Series | None = None,
        portfolio_state: PortfolioState | None = None,
    ) -> pd.Series:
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

        return (
            result.clean_weights()
            if hasattr(result, "clean_weights")
            else result.weights
        )
