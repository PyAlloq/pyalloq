"""High-level Express API for PyAlloq (one-line loading, allocation, backtesting, and comparison)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pyalloq_backtest.attribution import PerformanceAttributor
from pyalloq_backtest.benchmark import (
    BacktestTracker,
    ComparisonResult,
    MultiStrategyComparator,
)
from pyalloq_backtest.costs import FlatBpsCostModel
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.data import MarketData
from pyalloq_core.discrete import DiscreteAllocationResult, DiscreteShareAllocator
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_core.results import BacktestResult, OptimizationResult
from pyalloq_core.utils import resolve_annualization_factor
from pyalloq_data_connector.yahoo_finance import YahooFinanceClient
from pyalloq_viz.tearsheets import AllocationTearSheet, ComparisonTearSheet

from pyalloq.presets import make_pipeline


def _coerce_market_data(data: MarketData | pd.DataFrame) -> MarketData:
    if isinstance(data, MarketData):
        return data
    if isinstance(data, pd.DataFrame):
        return MarketData.from_prices(data)
    raise TypeError(
        "data must be a MarketData instance or a pandas DataFrame of prices."
    )


def _resolve_lookback(data: MarketData, lookback: int | None) -> int:
    n_rows = len(data.prices)
    ann = resolve_annualization_factor(data.prices)
    min_rows = 12 if ann <= 12.0 else 25
    if n_rows < min_rows:
        raise ValueError(
            f"Backtesting requires at least {min_rows} price rows, got {n_rows}."
        )
    if lookback is None:
        if ann <= 12.0:
            return 60 if n_rows > 72 else max(12, n_rows // 3)
        if ann <= 52.0:
            return 52 if n_rows > 65 else max(16, n_rows // 3)
        return 252 if n_rows > 300 else max(20, n_rows // 3)
    eff = int(lookback)
    if eff < 5:
        raise ValueError(f"lookback must be >= 5, got {eff}.")
    if eff >= n_rows:
        raise ValueError(
            f"lookback ({eff}) must be smaller than the number of price rows ({n_rows}). "
            f"Pass a smaller lookback, e.g. lookback={max(10, n_rows // 3)}."
        )
    return eff


def _strategy_display_name(
    strategy: str | BaseAllocator | StrategyPipeline,
) -> str:
    if isinstance(strategy, str):
        return strategy
    if isinstance(strategy, StrategyPipeline):
        return type(strategy.allocator).__name__
    return type(strategy).__name__


def _resolve_factor_returns(
    data: MarketData,
    factor_returns: pd.DataFrame | None,
) -> pd.DataFrame | None:
    if factor_returns is not None:
        return factor_returns.drop(columns=["RF"], errors="ignore")
    for key in ("ff5_factors", "ff3_factors"):
        if key in data.features:
            return data.features[key].drop(columns=["RF"], errors="ignore")
    return None


def from_prices(
    prices: pd.DataFrame,
    *,
    risk_free_rate: float | pd.Series = 0.0,
    sectors: Mapping[str, str] | pd.Series | None = None,
) -> MarketData:
    """Wrap a wide price DataFrame (dates x tickers) into ``MarketData``."""
    return MarketData.from_prices(
        prices, risk_free_rate=risk_free_rate, sectors=sectors
    )


def from_csv(
    path: str | Path,
    *,
    date_col: str | int = 0,
    risk_free_rate: float | pd.Series = 0.0,
    sectors: Mapping[str, str] | pd.Series | None = None,
    **read_csv_kwargs: Any,
) -> MarketData:
    """Load a wide price CSV (dates as index, tickers as columns) into ``MarketData``."""
    return MarketData.from_csv(
        path,
        date_col=date_col,
        risk_free_rate=risk_free_rate,
        sectors=sectors,
        **read_csv_kwargs,
    )


def load_yahoo(
    tickers: Sequence[str],
    start: str | dt.date | dt.datetime = "2020-01-01",
    end: str | dt.date | dt.datetime | None = None,
) -> MarketData:
    """Download adjusted historical prices from Yahoo Finance into ``MarketData``."""
    end_val = end if end is not None else dt.datetime.now(tz=dt.UTC).date().isoformat()
    return YahooFinanceClient().get_market_data(list(tickers), start=start, end=end_val)


@dataclass
class QuickBacktestResult(BacktestResult):
    """``BacktestResult`` with convenience helpers for summaries, share orders, and plots."""

    pipeline: StrategyPipeline | None = None
    market_data: MarketData | None = None

    def summary(self) -> pd.DataFrame:
        """Return the performance summary tear sheet DataFrame."""
        return self.tear_sheet

    def to_shares(
        self,
        capital: float = 100_000.0,
        method: str = "greedy",
    ) -> DiscreteAllocationResult:
        """Convert the latest target weights into integer share orders."""
        if self.market_data is None:
            raise ValueError(
                "market_data is unavailable on this result; call pyalloq.to_shares(weights, data) instead."
            )
        latest_w = self.weights.dropna(how="all").iloc[-1]
        return to_shares(latest_w, self.market_data, capital=capital, method=method)

    def _build_tearsheet(self) -> AllocationTearSheet:
        return AllocationTearSheet(
            backtest_result=self,
            market_data=self.market_data,
            allocator_or_pipeline=self.pipeline,
        )

    def to_html(
        self,
        path: str | Path | None = None,
        theme: str = "alloq_dark",
        title: str | None = None,
    ) -> str:
        """Render a standalone interactive HTML tear sheet (and write to ``path`` if provided)."""
        return self._build_tearsheet().to_html(path=path, theme=theme, title=title)

    def plot(self, theme: str = "alloq_dark") -> Any:
        """Return an interactive Plotly Figure for Jupyter/Colab or ``.show()``."""
        return self._build_tearsheet().to_figure(theme=theme)


@dataclass
class QuickComparisonResult:
    """Wrapper around ``ComparisonResult`` with one-call summary, HTML export, and plotting."""

    comparison: ComparisonResult
    pipelines: dict[str, StrategyPipeline]
    market_data: MarketData
    factor_returns: pd.DataFrame | None = None

    @property
    def summary_table(self) -> pd.DataFrame:
        return self.comparison.summary_table

    @property
    def results(self) -> dict[str, BacktestResult]:
        return self.comparison.results

    def summary(self) -> pd.DataFrame:
        """Return the multi-strategy comparison table."""
        return self.comparison.summary_table

    def factor_exposures(
        self,
        strategy: str,
        *,
        active: bool = False,
    ) -> pd.DataFrame:
        """
        Return OLS + Newey-West HAC factor regression summary for ``strategy``.

        By default (``active=False``), regresses portfolio excess returns
        ``R_p - R_f`` against the attached factor returns (e.g., Fama-French 5 factors)
        to test whether performance is alpha or factor exposure.
        Pass ``active=True`` to inspect active-return (``R_p - R_bench``) exposures.
        """
        if strategy not in self.results:
            available = ", ".join(self.results.keys())
            raise KeyError(f"Unknown strategy {strategy!r}. Available: {available}")
        if active and strategy in self.comparison.attributions:
            return self.comparison.attributions[strategy].factor.factor_summary
        ann_factor = resolve_annualization_factor(self.market_data.prices)
        attributor = PerformanceAttributor(ann_factor=ann_factor)
        res = attributor.compute_factor_attribution(
            backtest_result=self.results[strategy],
            market_data=self.market_data,
            benchmark_returns=None,
            factor_returns=self.factor_returns,
        )
        return res.factor_summary

    def _build_tearsheet(self) -> ComparisonTearSheet:
        return ComparisonTearSheet(
            self.comparison,
            market_data=self.market_data,
        )

    def to_html(
        self,
        path: str | Path | None = None,
        theme: str = "alloq_dark",
        title: str | None = None,
    ) -> str:
        """Render a standalone interactive comparison HTML report."""
        return self._build_tearsheet().to_html(path=path, theme=theme, title=title)

    def plot(self, theme: str = "alloq_dark") -> Any:
        """Return an interactive Plotly Figure comparing all strategies."""
        return self._build_tearsheet().to_figure(theme=theme)


def allocate(
    data: MarketData | pd.DataFrame,
    strategy: str | BaseAllocator | StrategyPipeline = "risk_parity",
    **allocator_kwargs: Any,
) -> pd.Series:
    """
    Compute optimal portfolio weights in one call.

    Parameters
    ----------
    data:
        ``MarketData`` or a pandas DataFrame of historical prices.
    strategy:
        Preset name (see ``pyalloq.list_strategies()``), a ``BaseAllocator``,
        or a ``StrategyPipeline``.
    **allocator_kwargs:
        Optional keyword arguments forwarded to the preset's allocator constructor.
    """
    md = _coerce_market_data(data)
    pipeline = make_pipeline(strategy, **allocator_kwargs)
    return pipeline.generate_weights(md)


def to_shares(
    weights: pd.Series | OptimizationResult,
    data: MarketData | pd.DataFrame | pd.Series,
    capital: float = 100_000.0,
    method: str = "greedy",
) -> DiscreteAllocationResult:
    """Convert portfolio weights into executable integer share orders and leftover cash."""
    w = weights.weights if isinstance(weights, OptimizationResult) else weights
    alloc = DiscreteShareAllocator(total_portfolio_value=capital)
    return alloc.allocate(w, latest_prices=data, method=method)


def backtest(
    data: MarketData | pd.DataFrame,
    strategy: str | BaseAllocator | StrategyPipeline = "risk_parity",
    *,
    rebalance: str = "ME",
    lookback: int | None = None,
    cost_bps: float = 10.0,
    **allocator_kwargs: Any,
) -> QuickBacktestResult:
    """
    Run a zero-lookahead walk-forward backtest in one call.

    Parameters
    ----------
    data:
        ``MarketData`` or a pandas DataFrame of historical prices.
    strategy:
        Preset name (see ``pyalloq.list_strategies()``), a ``BaseAllocator``,
        or a ``StrategyPipeline``.
    rebalance:
        Pandas resample frequency string for rebalancing (default ``"ME"`` monthly).
    lookback:
        Rolling estimation window in price observations (rows), not returns
        (auto-sized for short histories). Because returns require price changes,
        ``lookback=120`` yields ``119`` periodic returns; pass ``121`` for ``120`` returns.
    cost_bps:
        Flat one-way transaction cost in basis points (default ``10.0`` bps).
    """
    md = _coerce_market_data(data)
    eff_lookback = _resolve_lookback(md, lookback)
    pipeline = make_pipeline(strategy, **allocator_kwargs)
    engine = WalkForwardEngine(
        pipeline=pipeline,
        splitter=RollingWindowSplitter(lookback_window=eff_lookback),
        cost_model=FlatBpsCostModel(bps=cost_bps),
        rebalance_freq=rebalance,
    )
    res = engine.run(md)
    return QuickBacktestResult(
        name=_strategy_display_name(strategy),
        returns=res.returns,
        weights=res.weights,
        tear_sheet=res.tear_sheet,
        target_weights=res.target_weights,
        turnover=res.turnover,
        costs=res.costs,
        gross_returns=res.gross_returns,
        paper_returns=res.paper_returns,
        cost_breakdown=res.cost_breakdown,
        metadata=dict(res.metadata),
        pipeline=pipeline,
        market_data=md,
    )


def compare(
    data: MarketData | pd.DataFrame,
    strategies: Sequence[str | BaseAllocator | StrategyPipeline]
    | Mapping[str, str | BaseAllocator | StrategyPipeline] = (
        "equal_weight",
        "risk_parity",
        "hrp",
        "min_vol",
    ),
    *,
    rebalance: str = "ME",
    lookback: int | None = None,
    cost_bps: float = 10.0,
    factor_returns: pd.DataFrame | None = None,
) -> QuickComparisonResult:
    """
    Benchmark multiple strategies side-by-side in a single call.

    Parameters
    ----------
    data:
        ``MarketData`` or a pandas DataFrame of historical prices.
    strategies:
        Sequence of preset names/allocators/pipelines, or a mapping of
        ``{display_name: strategy}``.
    rebalance:
        Rebalance frequency string (default ``"ME"``).
    lookback:
        Rolling estimation window in price observations (rows), not returns
        (auto-sized for short histories). Because returns require price changes,
        ``lookback=120`` yields ``119`` periodic returns; pass ``121`` for ``120`` returns.
    cost_bps:
        Flat one-way transaction cost in basis points (default ``10.0`` bps).
    factor_returns:
        Optional DataFrame of benchmark factor returns for factor attribution.
        If omitted, automatically uses ``ff5_factors`` or ``ff3_factors`` from
        ``data.features`` when present.
    """
    md = _coerce_market_data(data)
    eff_lookback = _resolve_lookback(md, lookback)
    resolved_factors = _resolve_factor_returns(md, factor_returns)

    pipelines: dict[str, StrategyPipeline] = {}
    if isinstance(strategies, Mapping):
        for label, item in strategies.items():
            pipelines[str(label)] = make_pipeline(item)
    else:
        for idx, item in enumerate(strategies):
            label = _strategy_display_name(item)
            if label in pipelines:
                label = f"{label}_{idx + 1}"
            pipelines[label] = make_pipeline(item)

    if not pipelines:
        raise ValueError("compare() requires at least one strategy.")

    comparator = MultiStrategyComparator(
        pipelines=pipelines,
        splitter=RollingWindowSplitter(lookback_window=eff_lookback),
        cost_model=FlatBpsCostModel(bps=cost_bps),
        rebalance_freq=rebalance,
        factor_returns=resolved_factors,
    )
    with BacktestTracker.session(reset=True, restore_on_exit=True):
        comparison = comparator.run(md)

    return QuickComparisonResult(
        comparison=comparison,
        pipelines=pipelines,
        market_data=md,
        factor_returns=resolved_factors,
    )


__all__ = [
    "QuickBacktestResult",
    "QuickComparisonResult",
    "allocate",
    "backtest",
    "compare",
    "from_csv",
    "from_prices",
    "load_yahoo",
    "to_shares",
]
