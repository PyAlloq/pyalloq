import warnings
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.enums import CovariateKey
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from pyalloq_core.utils import compute_clean_returns


class EqualWeightAllocator(BaseAllocator):
    def __init__(self, tickers: list[str] | None = None) -> None:
        super().__init__(tickers or [])

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        N = len(data.prices.columns)
        weights = pd.Series(1.0 / N, index=data.prices.columns)

        return OptimizationResult(
            weights=weights,
            status="OPTIMAL_EQUAL_WEIGHT",
            metadata={"strategy": "1/N Equal Weight"},
        )


class InverseVolatilityAllocator(BaseAllocator):
    """
    Allocates weights inversely proportional to each asset's standalone volatility:
        w_i = (1 / sigma_i) / sum_j (1 / sigma_j).
    Ignores cross-asset correlations, serving as a fast analytical baseline for Risk Parity.
    """

    def __init__(self, tickers: list[str] | None = None) -> None:
        super().__init__(tickers or [])

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if cov_matrix is not None:
            assets = list(cov_matrix.columns)
            vols = np.sqrt(np.maximum(np.diag(cov_matrix.values), 1e-12))
        else:
            assets = list(data.prices.columns)
            rets = compute_clean_returns(data.prices)
            vols = np.maximum(rets.std().fillna(1.0).to_numpy(dtype=float), 1e-12)

        inv_vols = 1.0 / vols
        weights_arr = inv_vols / float(np.sum(inv_vols))
        weights = pd.Series(weights_arr, index=assets)

        return OptimizationResult(
            name="InverseVolatility",
            weights=weights,
            status="OPTIMAL_INVERSE_VOLATILITY",
            metadata={"strategy": "Inverse Volatility (1/sigma)"},
        )


class MarketCapWeightAllocator(BaseAllocator):
    """
    Allocates weights proportional to asset market capitalizations (`market_cap` in
    `data.cross_sectional` or `market_caps` passed via kwargs). Falls back to 1/N if unavailable.
    """

    def __init__(self, tickers: list[str] | None = None) -> None:
        super().__init__(tickers or [])

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        assets = list(data.prices.columns)
        mcaps: pd.Series | None = kwargs.get("market_caps")
        source = "kwargs"
        if (
            mcaps is None
            and data.features
            and CovariateKey.MARKET_CAP.value in data.features
        ):
            mcap_df = data.features[CovariateKey.MARKET_CAP.value]
            if not mcap_df.empty:
                mcaps = mcap_df.iloc[-1]
                source = "features"
        if (
            mcaps is None
            and data.cross_sectional is not None
            and "market_cap" in data.cross_sectional.columns
        ):
            mcaps = data.cross_sectional["market_cap"]
            source = "cross_sectional"
            if len(data.prices) > 1:
                warnings.warn(
                    "MarketCapWeightAllocator is using static cross_sectional['market_cap'] "
                    "across historical dates, which may introduce lookahead bias in backtests. "
                    "Supply time-varying point-in-time data in features['market_cap'] instead.",
                    UserWarning,
                    stacklevel=2,
                )

        if mcaps is None:
            weights = pd.Series(1.0 / len(assets), index=assets)
            return OptimizationResult(
                name="MarketCapWeight",
                weights=weights,
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={"strategy": "Market Cap Weight (fallback 1/N)"},
            )

        aligned = mcaps.reindex(assets).fillna(0.0).clip(lower=0.0).astype(float)
        total_mcap = float(aligned.sum())
        if total_mcap <= 1e-12:
            weights = pd.Series(1.0 / len(assets), index=assets)
        else:
            weights = aligned / total_mcap

        return OptimizationResult(
            name="MarketCapWeight",
            weights=weights,
            status="OPTIMAL_MARKET_CAP",
            metadata={"strategy": "Market Cap Weighted", "source": source},
        )


class RandomAllocator(BaseAllocator):
    """
    Generate random weights that sum to 1 using Dirichlet distribution.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self, tickers: list[str] | None = None, seed: int | None = None
    ) -> None:
        super().__init__(tickers or [])
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        tickers = data.prices.columns
        weights = pd.Series(
            self._rng.dirichlet(np.ones(len(tickers))),
            index=tickers,
        )

        return OptimizationResult(
            weights=weights,
            status="OPTIMAL_RANDOM",
            metadata={"strategy": "Random (Dirichlet)", "seed": self.seed},
        )


class CustomWeightAllocator(BaseAllocator):
    """
    Allocates user-specified portfolio weights directly without running an optimizer.

    Supports static weights (``dict`` / ``Mapping``, ``pd.Series``, ``OptimizationResult``,
    or 1D positional sequence / ``np.ndarray``) and time-varying weight schedules
    (``pd.DataFrame`` indexed by dates with ticker columns). For schedules, lookup is
    strictly point-in-time: at each rebalance date ``as_of``, the most recent row with
    ``index <= as_of`` is selected.

    By default, ``normalize=False`` preserves cash (``sum(w) < 1``), leverage
    (``sum(w) > 1``), and short weights (``w_i < 0``). Set ``normalize=True`` to rescale
    aligned weights to sum to ``1.0``.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        weights: (
            Mapping[str, float]
            | pd.Series
            | pd.DataFrame
            | OptimizationResult
            | Sequence[float]
            | np.ndarray
        ),
        tickers: list[str] | None = None,
        *,
        normalize: bool = False,
        strict: bool = False,
        name: str = "CustomWeight",
    ) -> None:
        self.normalize = bool(normalize)
        self.strict = bool(strict)
        self.name = str(name)
        self._static_weights: dict[str, float] | None = None
        self._positional_weights: tuple[float, ...] | None = None
        self._weight_schedule: pd.DataFrame | None = None

        raw_weights: Any = (
            weights.weights if isinstance(weights, OptimizationResult) else weights
        )

        if isinstance(raw_weights, pd.DataFrame):
            if raw_weights.empty:
                raise ValueError("weights DataFrame must be non-empty.")
            sched = raw_weights.copy().astype(float)
            if np.isinf(sched.to_numpy(dtype=np.float64)).any():
                raise ValueError("weights must contain only finite values.")
            sched = sched.fillna(0.0)
            if not isinstance(sched.index, pd.DatetimeIndex) and (
                sched.index.dtype == object or pd.api.types.is_string_dtype(sched.index)
            ):
                sched.index = pd.to_datetime(sched.index)
            sched = sched.sort_index()
            sched.columns = pd.Index([str(c) for c in sched.columns])
            self._weight_schedule = sched
            super().__init__(
                [str(t) for t in tickers]
                if tickers is not None
                else list(sched.columns)
            )
        elif isinstance(raw_weights, (Mapping, pd.Series)):
            if len(raw_weights) == 0:
                raise ValueError("weights must be non-empty.")
            parsed: dict[str, float] = {}
            for k, v in raw_weights.items():
                val = float(v)
                if not np.isfinite(val):
                    raise ValueError("weights must contain only finite values.")
                parsed[str(k)] = val
            self._static_weights = parsed
            super().__init__(
                [str(t) for t in tickers]
                if tickers is not None
                else list(parsed.keys())
            )
        elif isinstance(raw_weights, (str, bytes)):
            raise TypeError(
                "weights must be a mapping, Series, DataFrame, OptimizationResult, "
                "or 1D sequence of floats, not str/bytes."
            )
        elif isinstance(raw_weights, (Sequence, np.ndarray)):
            arr = np.asarray(raw_weights, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(
                    "Positional weights must be a non-empty 1D sequence of floats."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError("weights must contain only finite values.")
            if tickers is not None:
                if len(tickers) != arr.size:
                    raise ValueError(
                        f"tickers length ({len(tickers)}) must match weights length ({arr.size})."
                    )
                ticker_names = [str(t) for t in tickers]
                self._static_weights = {
                    t: float(w) for t, w in zip(ticker_names, arr, strict=True)
                }
                super().__init__(ticker_names)
            else:
                self._positional_weights = tuple(float(x) for x in arr)
                super().__init__([])
        else:
            raise TypeError(
                "weights must be a mapping, Series, DataFrame, OptimizationResult, "
                "or 1D sequence of floats."
            )

    @property
    def weights(self) -> pd.Series | pd.DataFrame | tuple[float, ...]:
        """Read-only view of the configured custom weights or schedule."""
        if self._weight_schedule is not None:
            return self._weight_schedule.copy()
        if self._static_weights is not None:
            return pd.Series(self._static_weights, dtype=float)
        assert self._positional_weights is not None
        return self._positional_weights

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        assets = list(data.prices.columns)
        extra_meta: dict[str, Any] = {}

        if self._weight_schedule is not None:
            if data.prices.empty:
                return OptimizationResult(
                    name=self.name,
                    weights=pd.Series(0.0, index=assets, dtype=float),
                    status="OPTIMAL_CUSTOM_WEIGHT",
                    metadata={
                        "strategy": "Custom Weight",
                        "schedule_as_of": None,
                        "cash_fallback": True,
                    },
                )
            as_of = data.prices.index[-1]
            eligible = self._weight_schedule.loc[self._weight_schedule.index <= as_of]
            if eligible.empty:
                if self.strict:
                    raise ValueError(
                        f"No custom weights defined on or before {as_of!r}."
                    )
                return OptimizationResult(
                    name=self.name,
                    weights=pd.Series(0.0, index=assets, dtype=float),
                    status="OPTIMAL_CUSTOM_WEIGHT",
                    metadata={
                        "strategy": "Custom Weight",
                        "normalized": self.normalize,
                        "gross_exposure": 0.0,
                        "net_exposure": 0.0,
                        "schedule_as_of": None,
                        "cash_fallback": True,
                    },
                )
            if self.strict:
                unknown = [c for c in self._weight_schedule.columns if c not in assets]
                if unknown:
                    raise ValueError(
                        f"Unknown ticker(s) in custom weights not found in MarketData: "
                        f"{unknown}. Available: {assets}"
                    )
            row = eligible.iloc[-1]
            extra_meta["schedule_as_of"] = str(eligible.index[-1])
            aligned = row.reindex(assets).fillna(0.0).astype(float)
        elif self._static_weights is not None:
            if self.strict:
                unknown = [k for k in self._static_weights if k not in assets]
                if unknown:
                    raise ValueError(
                        f"Unknown ticker(s) in custom weights not found in MarketData: "
                        f"{unknown}. Available: {assets}"
                    )
            aligned = (
                pd.Series(self._static_weights, dtype=float)
                .reindex(assets)
                .fillna(0.0)
                .astype(float)
            )
        else:
            assert self._positional_weights is not None
            if len(self._positional_weights) != len(assets):
                raise ValueError(
                    f"Positional weights length ({len(self._positional_weights)}) does not "
                    f"match number of assets ({len(assets)}: {assets})."
                )
            aligned = pd.Series(self._positional_weights, index=assets, dtype=float)

        if self.normalize:
            total = float(aligned.sum())
            gross = float(aligned.abs().sum())
            if abs(total) > 1e-12:
                aligned = aligned / total
            elif gross > 1e-12:
                raise ValueError(
                    "Cannot normalize custom weights whose net sum is zero."
                )

        return OptimizationResult(
            name=self.name,
            weights=aligned,
            status="OPTIMAL_CUSTOM_WEIGHT",
            metadata={
                "strategy": "Custom Weight",
                "normalized": self.normalize,
                "gross_exposure": float(aligned.abs().sum()),
                "net_exposure": float(aligned.sum()),
                **extra_meta,
            },
        )
