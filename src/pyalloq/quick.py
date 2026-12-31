"""High-level Express API for PyAlloq (one-line loading, allocation, backtesting, and comparison)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import numpy as np
import pandas as pd
from pyalloq_backtest.attribution import PerformanceAttributor
from pyalloq_backtest.benchmark import (
    ComparisonResult,
    MultiStrategyComparator,
)
from pyalloq_backtest.costs import FlatBpsCostModel
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.data import MarketData, ScenarioMarketData
from pyalloq_core.discrete import DiscreteAllocationResult, DiscreteShareAllocator
from pyalloq_core.pipeline import SolverFailurePolicy, StrategyPipeline
from pyalloq_core.results import BacktestResult, MonteCarloResult, OptimizationResult
from pyalloq_core.utils import resolve_annualization_factor
from pyalloq_data_connector.yahoo_finance import YahooFinanceClient
from pyalloq_simulation.generators.gaussian import GaussianGenerator
from pyalloq_viz.tearsheets import (
    AllocationTearSheet,
    ComparisonTearSheet,
    SimulationTearSheet,
)

from pyalloq.classical import CustomWeightAllocator
from pyalloq.presets import StrategyLike, make_pipeline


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


def _strategy_display_name(strategy: StrategyLike) -> str:
    if isinstance(strategy, str):
        return strategy
    if isinstance(strategy, CustomWeightAllocator):
        return strategy.name
    if isinstance(strategy, StrategyPipeline):
        if isinstance(strategy.allocator, CustomWeightAllocator):
            return strategy.allocator.name
        return type(strategy.allocator).__name__
    if isinstance(strategy, (Mapping, pd.Series, pd.DataFrame)):
        return "CustomWeight"
    return type(strategy).__name__


def _resolve_simulation_horizon(data: MarketData, horizon: int | None) -> int:
    if horizon is None:
        return max(1, round(resolve_annualization_factor(data.prices)))
    eff = int(horizon)
    if eff < 1:
        raise ValueError(f"horizon must be >= 1, got {eff}.")
    return eff


def _generate_scenarios(
    data: MarketData,
    *,
    horizon: int | None = None,
    n_paths: int = 500,
    seed: int | None = 42,
) -> ScenarioMarketData:
    eff_paths = int(n_paths)
    if eff_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {eff_paths}.")
    eff_horizon = _resolve_simulation_horizon(data, horizon)
    gen = GaussianGenerator(seed=seed)
    gen.fit(data)
    return gen.generate(n_paths=eff_paths, horizon=eff_horizon)


def _align_weights_series(
    weights: pd.Series | OptimizationResult | Mapping[str, float],
    assets: Sequence[str],
    *,
    allow_all_cash: bool = False,
) -> pd.Series:
    """Align weights to ``assets`` without rescaling cash or leverage exposures."""
    raw = (
        weights.weights
        if isinstance(weights, OptimizationResult)
        else pd.Series(weights, dtype=float)
    )
    aligned = raw.reindex(list(assets)).fillna(0.0).astype(float)
    if not np.all(np.isfinite(aligned.to_numpy(dtype=np.float64))):
        raise ValueError("weights must contain only finite values.")
    denom = float(aligned.abs().sum())
    if denom <= 1e-12:
        if allow_all_cash:
            return aligned
        raise ValueError("weights must contain at least one non-zero allocation.")
    return aligned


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
        """
        Convert the newest target weights into integer share orders at the latest close.

        Always prefers the newest non-empty row of ``self.target_weights`` rather than
        ``self.weights.iloc[-1]`` (which stores the prior held/drifted weights entering
        the final bar):

        - **Ending on a rebalance day** (e.g., month-end with ``rebalance="ME"``):
          returns orders matching the new target weights decided on that day, including
          under ``execution_lag >= 1``.
        - **Ending between rebalances**: when ``self.target_weights`` is forward-filled
          from the most recent rebalance while ``self.weights`` has drifted with market
          moves, returns orders matching the active **target weights** priced at the
          latest close so capital tracks the strategy's intended allocation rather than
          drifted holdings. (Note: ``WalkForwardEngine`` resolves calendar rebalance
          dates via ``resample(rebalance).last()``, which treats an incomplete final
          period's last trading day as a rebalance date and produces a fresh target on
          that day.)
        - **Fallback**: uses ``self.weights.dropna(how="all").iloc[-1]`` only when
          ``self.target_weights`` is ``None`` or has no valid rows; raises ``ValueError``
          if neither table contains any non-NaN rows.
        """
        if self.market_data is None:
            raise ValueError(
                "market_data is unavailable on this result; call pyalloq.to_shares(weights, data) instead."
            )
        latest_w: pd.Series | None = None
        if self.target_weights is not None and not self.target_weights.empty:
            valid_tw = self.target_weights.dropna(how="all")
            if len(valid_tw) > 0:
                latest_w = valid_tw.iloc[-1]
        if latest_w is None and not self.weights.empty:
            valid_w = self.weights.dropna(how="all")
            if len(valid_w) > 0:
                latest_w = valid_w.iloc[-1]
        if latest_w is None:
            raise ValueError(
                "No valid weights available on this result to convert to share orders."
            )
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
class QuickSimulationResult:
    """Wrapper around a forward Monte Carlo ``MonteCarloResult`` with summary and plotting."""

    name: str
    result: MonteCarloResult
    scenario_data: ScenarioMarketData
    weights: pd.Series
    market_data: MarketData | None = None
    horizon: int = 252
    n_paths: int = 500

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame of simulated terminal and path metrics."""
        stats = MultiStrategyComparator._summarize_monte_carlo(self.result)
        term_rets = (self.result.equity_curves.iloc[-1] - 1.0).to_numpy(
            dtype=np.float64
        )
        mdds = self.result.metrics_distribution["maximum_drawdown"].to_numpy(
            dtype=np.float64
        )
        prob_ruin_20pct = float(np.mean((mdds <= -0.20) | (term_rets <= -0.20)))
        rows = {
            "expected_return": stats["sim_mean_return"],
            "median_return": stats["sim_median_return"],
            "p10_return": stats["sim_p10_return"],
            "p90_return": stats["sim_p90_return"],
            "cvar_95": stats["sim_cvar_95"],
            "median_sharpe": stats["sim_median_sharpe"],
            "median_max_drawdown": stats["sim_median_mdd"],
            "prob_gain": stats["sim_prob_gain"],
            "prob_ruin_20pct": prob_ruin_20pct,
        }
        return pd.DataFrame({"Value": rows})

    def _build_tearsheet(self) -> SimulationTearSheet:
        return SimulationTearSheet(source=self.result)

    def to_html(
        self,
        path: str | Path | None = None,
        theme: str = "alloq_dark",
        title: str | None = None,
    ) -> str:
        """Render a standalone interactive simulation HTML tear sheet."""
        return self._build_tearsheet().to_html(path=path, theme=theme, title=title)

    def plot(self, theme: str = "alloq_dark") -> Any:
        """Return an interactive Plotly Figure showing simulation cones and tail risk."""
        return self._build_tearsheet().to_figure(theme=theme)


@dataclass
class QuickComparisonResult:
    """Wrapper around ``ComparisonResult`` with one-call summary, HTML export, and plotting."""

    comparison: ComparisonResult
    pipelines: dict[str, StrategyPipeline]
    market_data: MarketData
    factor_returns: pd.DataFrame | None = None
    scenario_data: ScenarioMarketData | None = None

    @property
    def summary_table(self) -> pd.DataFrame:
        return self.comparison.summary_table

    @property
    def results(self) -> dict[str, BacktestResult]:
        return self.comparison.results

    @property
    def scenario_results(self) -> dict[str, MonteCarloResult] | None:
        return self.comparison.scenario_results

    def summary(self) -> pd.DataFrame:
        """Return the multi-strategy comparison table."""
        return self.comparison.summary_table

    def simulation_summary(self) -> pd.DataFrame:
        """Return a focused table of forward Monte Carlo metrics per strategy."""
        if not self.comparison.scenario_results:
            raise ValueError(
                "No simulation results available. Call compare(..., simulate=True) or pass scenario_data."
            )
        rows: dict[str, dict[str, float]] = {}
        for name, mc_res in self.comparison.scenario_results.items():
            stats = MultiStrategyComparator._summarize_monte_carlo(mc_res)
            rows[name] = {
                "median_return": stats["sim_median_return"],
                "mean_return": stats["sim_mean_return"],
                "p10_return": stats["sim_p10_return"],
                "p90_return": stats["sim_p90_return"],
                "cvar_95": stats["sim_cvar_95"],
                "median_max_drawdown": stats["sim_median_mdd"],
                "prob_gain": stats["sim_prob_gain"],
                "median_sharpe": stats["sim_median_sharpe"],
            }
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index.name = "Strategy"
        return df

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
            scenario_data=self.scenario_data,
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
    strategy: StrategyLike = "risk_parity",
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
        a ``StrategyPipeline``, or custom weights (``dict``/``Mapping``,
        ``pd.Series``, or ``pd.DataFrame`` schedule).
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
    strategy: StrategyLike = "risk_parity",
    *,
    rebalance: str = "ME",
    lookback: int | None = None,
    cost_bps: float = 10.0,
    execution_lag: int = 0,
    on_solver_failure: SolverFailurePolicy | None = None,
    **allocator_kwargs: Any,
) -> QuickBacktestResult:
    """
    Run a walk-forward backtest in one call. Weights use only past data.

    By default ``execution_lag=0`` assumes trades fill at that day's close; pass
    ``execution_lag=1`` to execute at the next trading day's close.

    Parameters
    ----------
    data:
        ``MarketData`` or a pandas DataFrame of historical prices.
    strategy:
        Preset name (see ``pyalloq.list_strategies()``), a ``BaseAllocator``,
        a ``StrategyPipeline``, or custom weights (``dict``/``Mapping``,
        ``pd.Series``, or ``pd.DataFrame`` schedule).
    rebalance:
        Pandas resample frequency string for rebalancing (default ``"ME"`` monthly).
    lookback:
        Rolling estimation window in price observations (rows), not returns
        (auto-sized for short histories). Because returns require price changes,
        ``lookback=120`` yields ``119`` periodic returns; pass ``121`` for ``120`` returns.
    cost_bps:
        Flat one-way transaction cost in basis points (default ``10.0`` bps).
    execution_lag:
        Trading-day delay between signal date and execution close (default ``0``).
    on_solver_failure:
        Behavior when an optimizer returns an infeasible/failed status
        (``"raise"`` by default, or ``"hold"``, ``"cash"``, ``"equal_weight"``).
    """
    md = _coerce_market_data(data)
    eff_lookback = _resolve_lookback(md, lookback)
    pipeline = make_pipeline(strategy, **allocator_kwargs)
    engine = WalkForwardEngine(
        pipeline=pipeline,
        splitter=RollingWindowSplitter(lookback_window=eff_lookback),
        cost_model=FlatBpsCostModel(bps=cost_bps),
        rebalance_freq=rebalance,
        execution_lag=execution_lag,
        on_solver_failure=on_solver_failure,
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


@overload
def simulate(
    data: MarketData | pd.DataFrame,
    strategy: None = None,
    *,
    weights: None = None,
    horizon: int | None = None,
    n_paths: int = 500,
    seed: int | None = 42,
) -> ScenarioMarketData: ...


@overload
def simulate(
    data: MarketData | pd.DataFrame,
    strategy: StrategyLike,
    *,
    weights: None = None,
    horizon: int | None = None,
    n_paths: int = 500,
    seed: int | None = 42,
    **allocator_kwargs: Any,
) -> QuickSimulationResult: ...


@overload
def simulate(
    data: MarketData | pd.DataFrame,
    strategy: None = None,
    *,
    weights: pd.Series | OptimizationResult | Mapping[str, float],
    horizon: int | None = None,
    n_paths: int = 500,
    seed: int | None = 42,
) -> QuickSimulationResult: ...


def simulate(
    data: MarketData | pd.DataFrame,
    strategy: StrategyLike | None = None,
    *,
    weights: pd.Series | OptimizationResult | Mapping[str, float] | None = None,
    horizon: int | None = None,
    n_paths: int = 500,
    seed: int | None = 42,
    **allocator_kwargs: Any,
) -> ScenarioMarketData | QuickSimulationResult:
    """
    Generate a forward correlated Gaussian Monte Carlo simulation (1 year by default).

    .. note::
       Uses a multivariate Gaussian model calibrated to the historical sample mean and
       Ledoit-Wolf covariance. Tail losses may be understated relative to fat-tailed
       markets, and past high-return assets will appear favorable in forward cones.
       Cash (``sum(w) < 1``) and leverage (``sum(w) > 1``) are preserved exactly.

    When neither ``strategy`` nor ``weights`` is provided, returns a
    ``ScenarioMarketData`` object that can be passed directly into
    ``compare(..., scenario_data=...)``.

    When ``strategy`` or ``weights`` is provided, evaluates that portfolio's
    constant-mix allocation across all simulated paths and returns a
    ``QuickSimulationResult`` with ``.summary()``, ``.plot()``, and ``.to_html()``.
    """
    if strategy is not None and weights is not None:
        raise ValueError("Pass either `strategy` or `weights`, not both.")
    if strategy is None and allocator_kwargs:
        raise ValueError(
            "allocator_kwargs can only be passed when `strategy` is specified."
        )

    md = _coerce_market_data(data)
    scenario_data = _generate_scenarios(
        md,
        horizon=horizon,
        n_paths=n_paths,
        seed=seed,
    )
    if strategy is None and weights is None:
        return scenario_data

    if strategy is not None:
        raw_w = allocate(md, strategy=strategy, **allocator_kwargs)
        port_w = _align_weights_series(raw_w, md.assets, allow_all_cash=True)
        name = _strategy_display_name(strategy)
    else:
        assert weights is not None
        port_w = _align_weights_series(weights, md.assets, allow_all_cash=True)
        name = "Custom Weights"

    rf_scalar = (
        float(md.risk_free_rate.mean())
        if isinstance(md.risk_free_rate, pd.Series)
        else float(md.risk_free_rate)
    )
    ann_factor = resolve_annualization_factor(md.prices)
    dummy_bt = BacktestResult(
        name=name,
        returns=pd.Series(dtype=float),
        weights=pd.DataFrame([port_w]),
        target_weights=pd.DataFrame([port_w]),
        tear_sheet=pd.DataFrame(),
    )
    mc_res = MultiStrategyComparator._evaluate_on_scenarios(
        dummy_bt,
        scenario_data,
        risk_free_rate=rf_scalar,
        ann_factor=ann_factor,
    )
    return QuickSimulationResult(
        name=name,
        result=mc_res,
        scenario_data=scenario_data,
        weights=port_w,
        market_data=md,
        horizon=scenario_data.horizon,
        n_paths=scenario_data.n_paths,
    )


def compare(
    data: MarketData | pd.DataFrame,
    strategies: Sequence[StrategyLike] | Mapping[str, StrategyLike] = (
        "equal_weight",
        "risk_parity",
        "hrp",
        "min_vol",
        "random",
    ),
    *,
    rebalance: str = "ME",
    lookback: int | None = None,
    cost_bps: float = 10.0,
    execution_lag: int = 0,
    include_next_close: bool = True,
    on_solver_failure: SolverFailurePolicy | None = None,
    factor_returns: pd.DataFrame | None = None,
    simulate: bool = True,
    simulate_horizon: int | None = None,
    n_paths: int = 500,
    simulation_seed: int | None = 42,
    scenario_data: ScenarioMarketData | None = None,
) -> QuickComparisonResult:
    """
    Benchmark multiple strategies side-by-side in a single call.

    Shares the dataset-scoped ``BacktestTracker`` ledger with ``backtest()`` so
    multiple-testing DSR adjustments reflect all distinct strategies tested on
    this dataset without double-counting exact repeats.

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
    execution_lag:
        Trading-day delay between signal date and execution close (default ``0``).
    include_next_close:
        When ``execution_lag=0`` and ``True`` (default), also runs a next-close
        (``execution_lag=1``) sensitivity pass and adds ``next_close_annualized_return``,
        ``next_close_sharpe_ratio``, and ``lag_sharpe_decay`` columns to ``summary()``.
    on_solver_failure:
        Behavior when an optimizer returns an infeasible/failed status
        (``"raise"`` by default, or ``"hold"``, ``"cash"``, ``"equal_weight"``).
    factor_returns:
        Optional DataFrame of benchmark factor returns for factor attribution.
        If omitted, automatically uses ``ff5_factors`` or ``ff3_factors`` from
        ``data.features`` when present.
    simulate:
        If ``True`` (default), runs a 1-year correlated Gaussian Monte Carlo forward
        simulation (calibrated to sample mean and Ledoit-Wolf covariance) across each
        strategy's latest target weights. Tail risk may be understated under normality.
    simulate_horizon:
        Optional override for the forward simulation length in periods (defaults to
        1 year inferred from ``data`` frequency: 252 daily, 365 crypto daily,
        52 weekly, 12 monthly).
    n_paths:
        Number of Monte Carlo paths to simulate (default ``500``).
    simulation_seed:
        Random seed for reproducible Monte Carlo paths (default ``42``).
    scenario_data:
        Optional pre-generated ``ScenarioMarketData`` to evaluate instead of
        generating Gaussian paths automatically.
    """
    md = _coerce_market_data(data)
    eff_lookback = _resolve_lookback(md, lookback)
    resolved_factors = _resolve_factor_returns(md, factor_returns)

    resolved_scenarios: ScenarioMarketData | None
    if scenario_data is not None:
        resolved_scenarios = scenario_data
    elif simulate:
        resolved_scenarios = _generate_scenarios(
            md,
            horizon=simulate_horizon,
            n_paths=n_paths,
            seed=simulation_seed,
        )
    else:
        resolved_scenarios = None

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
        execution_lag=execution_lag,
        on_solver_failure=on_solver_failure,
    )
    # Share the global dataset-scoped BacktestTracker with backtest() (no hidden reset).
    comparison = comparator.run(md, scenario_data=resolved_scenarios)

    if execution_lag == 0 and include_next_close:
        next_close_comp = MultiStrategyComparator(
            pipelines=pipelines,
            splitter=RollingWindowSplitter(lookback_window=eff_lookback),
            cost_model=FlatBpsCostModel(bps=cost_bps),
            rebalance_freq=rebalance,
            factor_returns=resolved_factors,
            execution_lag=1,
            on_solver_failure=on_solver_failure,
            track_trial=False,
        )
        nc_res = next_close_comp.run(md, scenario_data=None)
        if "annualized_return" in nc_res.summary_table.columns:
            comparison.summary_table["next_close_annualized_return"] = (
                nc_res.summary_table[
                    "annualized_return"
                ].reindex(comparison.summary_table.index)
            )
        if "sharpe_ratio" in nc_res.summary_table.columns:
            nc_sr = nc_res.summary_table["sharpe_ratio"].reindex(
                comparison.summary_table.index
            )
            comparison.summary_table["next_close_sharpe_ratio"] = nc_sr
            if "sharpe_ratio" in comparison.summary_table.columns:
                comparison.summary_table["lag_sharpe_decay"] = (
                    nc_sr - comparison.summary_table["sharpe_ratio"]
                )

    return QuickComparisonResult(
        comparison=comparison,
        pipelines=pipelines,
        market_data=md,
        factor_returns=resolved_factors,
        scenario_data=resolved_scenarios,
    )


__all__ = [
    "QuickBacktestResult",
    "QuickComparisonResult",
    "QuickSimulationResult",
    "allocate",
    "backtest",
    "compare",
    "from_csv",
    "from_prices",
    "load_yahoo",
    "simulate",
    "to_shares",
]
