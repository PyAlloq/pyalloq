from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData, ScenarioMarketData
from pyalloq_core.pipeline import SolverFailurePolicy, StrategyPipeline
from pyalloq_core.results import BacktestResult, MonteCarloResult
from pyalloq_core.utils import compute_clean_returns, resolve_annualization_factor

from pyalloq_backtest.attribution import AttributionResult, PerformanceAttributor
from pyalloq_backtest.costs import (
    BaseCostModel,
    BaseFinancingModel,
    FlatBpsCostModel,
)
from pyalloq_backtest.metrics import (
    MetricsTearSheet,
    compute_deflated_sharpe_ratio,
    compute_expected_max_sharpe,
)
from pyalloq_backtest.splitters import BaseWindowSplitter, RollingWindowSplitter

if TYPE_CHECKING:
    from pyalloq_backtest.engine import WalkForwardEngine


@dataclass(frozen=True)
class BacktestTrialRecord:
    """Immutable record of a single executed backtest trial tracked by `BacktestTracker`."""

    trial_id: int
    strategy_name: str
    n_observations: int
    annualized_sharpe: float
    daily_sharpe: float
    skewness: float
    kurtosis: float
    timestamp: str
    ann_factor: float = 252.0
    dataset_id: str | None = None
    config_key: str | None = None


_SKIP_CONFIG_ATTRS = frozenset(
    {
        "last_result",
        "tickers",
        "context",
        "_lock",
        "_instance_lock",
        "_instance",
        "_rng",
        "_trials",
        "_cache",
        "_splitter_is_default",
        "_daily_borrow_rate",
        "_feature_meta",
        "_last_timestamp",
        "_inferred_freq",
        "_is_datetime_index",
        "_feature_return_mean",
        "_explicit_ann_factor",
    }
)


def _hash_array(arr: np.ndarray[Any, Any]) -> str:
    h = hashlib.sha256()
    h.update(f"{arr.shape}|{arr.dtype}|".encode())
    if np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_:
        h.update(np.ascontiguousarray(arr).tobytes())
    else:
        h.update(repr(arr.tolist()).encode("utf-8"))
    return h.hexdigest()[:16]


def _stable_value(obj: Any, depth: int = 0) -> Any:
    """Convert arbitrary config objects into deterministic JSON-serializable summaries."""
    if depth > 6:
        return type(obj).__qualname__
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else str(obj)
    if isinstance(obj, pd.Series):
        h = hashlib.sha256()
        h.update(repr([str(i) for i in obj.index]).encode("utf-8"))
        h.update(_hash_array(obj.to_numpy()).encode("utf-8"))
        return {"__pandas_series__": h.hexdigest()[:16]}
    if isinstance(obj, pd.DataFrame):
        h = hashlib.sha256()
        h.update(repr([str(c) for c in obj.columns]).encode("utf-8"))
        h.update(repr([str(i) for i in obj.index]).encode("utf-8"))
        h.update(repr(obj.shape).encode("utf-8"))
        h.update(_hash_array(obj.to_numpy()).encode("utf-8"))
        return {"__pandas_dataframe__": h.hexdigest()[:16]}
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": _hash_array(obj)}
    if isinstance(obj, (list, tuple)):
        return [_stable_value(x, depth + 1) for x in obj]
    if isinstance(obj, Mapping):
        return {
            str(k): _stable_value(v, depth + 1)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        val = obj.item()
        if isinstance(val, float) and not np.isfinite(val):
            return str(val)
        return val
    if hasattr(obj, "value") and hasattr(obj, "name"):
        return f"{type(obj).__name__}.{obj.name}"
    if hasattr(obj, "__dict__"):
        params = {
            k: _stable_value(v, depth + 1)
            for k, v in sorted(obj.__dict__.items())
            if not k.startswith("__")
            and k not in _SKIP_CONFIG_ATTRS
            and not callable(v)
            and not isinstance(
                v,
                (
                    np.random.Generator,
                    np.random.RandomState,
                    type(threading.Lock()),
                    type(threading.RLock()),
                ),
            )
        }
        return {"cls": type(obj).__qualname__, "params": params}
    return type(obj).__qualname__


class BacktestTracker:
    """
    Thread-safe singleton ledger tracking all backtest trials executed across `WalkForwardEngine`
    to guard against the Multiple Testing Problem and Selection Bias (Bailey & Lopez de Prado, 2014).

    Automatically increments the trial counter `N` and records each trial's Sharpe ratio, track
    record length, skewness, and kurtosis so `Var[{SR_n}]`, `E[max_n SR_n]`, and the Deflated
    Sharpe Ratio (DSR) can be evaluated rigorously.
    """

    _instance: BacktestTracker | None = None
    _instance_lock: threading.Lock = threading.Lock()
    _lock: threading.RLock
    _trials: list[BacktestTrialRecord]
    _enabled: bool

    def __new__(cls) -> BacktestTracker:
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    inst = super().__new__(cls)
                    inst._lock = threading.RLock()
                    inst._trials = []
                    inst._enabled = True
                    cls._instance = inst
        return cls._instance

    @classmethod
    def instance(cls) -> BacktestTracker:
        """Returns the global `BacktestTracker` singleton instance."""
        return cls()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        with self._lock:
            self._enabled = bool(value)

    @property
    def n_trials(self) -> int:
        """Total number of backtest trials recorded in the active session."""
        with self._lock:
            return len(self._trials)

    @property
    def trials(self) -> list[BacktestTrialRecord]:
        """Snapshot list of all recorded `BacktestTrialRecord` entries."""
        with self._lock:
            return list(self._trials)

    @property
    def trial_sharpes(self) -> list[float]:
        """List of annualized Sharpe ratios across all recorded trials."""
        with self._lock:
            return [t.annualized_sharpe for t in self._trials]

    @staticmethod
    def dataset_fingerprint(data: MarketData) -> str:
        """Compute a deterministic fingerprint identifying a ``MarketData`` dataset."""
        prices = data.prices
        vals = np.asarray(prices.to_numpy(dtype=np.float64), dtype=np.float64)
        flat = np.nan_to_num(vals.ravel(), nan=-1.23456789e9)
        idx_weights = np.arange(1, len(flat) + 1, dtype=np.float64)
        if isinstance(data.risk_free_rate, pd.Series):
            rf_arr = np.nan_to_num(
                data.risk_free_rate.to_numpy(dtype=np.float64), nan=0.0
            )
            rf_sig: Any = [len(rf_arr), round(float(np.sum(rf_arr)), 10)]
        else:
            rf_sig = round(float(data.risk_free_rate), 10)
        payload = {
            "cols": [str(c) for c in prices.columns],
            "n_rows": len(prices),
            "start": str(prices.index[0]) if len(prices) > 0 else "",
            "end": str(prices.index[-1]) if len(prices) > 0 else "",
            "sum": round(float(np.sum(flat)), 8),
            "wsum": round(float(np.dot(flat, idx_weights)), 6),
            "n_na": int(np.isnan(vals).sum()),
            "rf": rf_sig,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @staticmethod
    def config_fingerprint(
        pipeline: StrategyPipeline,
        engine: WalkForwardEngine,
    ) -> str:
        """Compute a deterministic fingerprint identifying strategy and engine settings."""
        payload = {
            "allocator": _stable_value(pipeline.allocator),
            "allocator_kwargs": _stable_value(pipeline.allocator_kwargs),
            "returns_estimator": _stable_value(pipeline.returns_estimator),
            "cov_estimator": _stable_value(pipeline.cov_estimator),
            "rebalance_freq": engine.rebalance_freq,
            "splitter": _stable_value(engine.splitter),
            "cost_model": _stable_value(engine.cost_model),
            "execution_lag": int(getattr(engine, "execution_lag", 0)),
            "drift_weights": bool(engine.drift_weights),
            "rebalance_threshold": engine.rebalance_threshold,
            "short_borrow_bps": float(engine.short_borrow_bps),
            "max_gross_leverage": engine.max_gross_leverage,
            "financing_model": _stable_value(engine.financing_model),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def trials_for(self, dataset_id: str | None = None) -> list[BacktestTrialRecord]:
        """Return recorded trials scoped to ``dataset_id`` (or all trials when ``None``)."""
        with self._lock:
            if dataset_id is None:
                return list(self._trials)
            return [t for t in self._trials if t.dataset_id == dataset_id]

    def n_trials_for(self, dataset_id: str | None = None) -> int:
        """Return trial count scoped to ``dataset_id`` (or all trials when ``None``)."""
        return len(self.trials_for(dataset_id))

    def trial_sharpes_for(self, dataset_id: str | None = None) -> list[float]:
        """Return annualized Sharpe ratios scoped to ``dataset_id`` (or all trials when ``None``)."""
        return [t.annualized_sharpe for t in self.trials_for(dataset_id)]

    def reset(self) -> None:
        """Clears all recorded trials and resets `N = 0`."""
        with self._lock:
            self._trials.clear()

    @classmethod
    @contextmanager
    def session(
        cls, reset: bool = True, restore_on_exit: bool = False
    ) -> Iterator[BacktestTracker]:
        """
        Context manager for scoped multi-strategy benchmarking experiments.
        If `reset=True`, clears the trial ledger on entry.
        If `restore_on_exit=True`, restores the previous trial ledger upon exiting the block.
        """
        tracker = cls.instance()
        with tracker._lock:
            saved_trials = list(tracker._trials)
            saved_enabled = tracker._enabled
            if reset:
                tracker._trials.clear()
        try:
            yield tracker
        finally:
            if restore_on_exit:
                with tracker._lock:
                    tracker._trials = saved_trials
                    tracker._enabled = saved_enabled

    def record(
        self,
        strategy_name: str,
        returns: pd.Series,
        risk_free_rate: float | pd.Series = 0.0,
        ann_factor: float | None = None,
        dataset_id: str | None = None,
        config_key: str | None = None,
    ) -> BacktestTrialRecord:
        """
        Records an executed backtest return series into the singleton ledger and increments `N`.

        When ``config_key`` is supplied, exact repeats of the same ``(dataset_id, config_key)``
        update the existing record in place instead of double-counting the trial.
        """
        clean = returns.dropna()
        n_obs = len(clean)
        eff_ann = (
            float(ann_factor)
            if ann_factor is not None
            else resolve_annualization_factor(clean)
        )

        if isinstance(risk_free_rate, pd.Series):
            aligned_rf = risk_free_rate.reindex(clean.index).ffill().fillna(0.0)
            period_rf: pd.Series | float = aligned_rf / eff_ann
        else:
            period_rf = float(risk_free_rate) / eff_ann

        if n_obs > 1:
            excess = clean - period_rf
            ex_vals = excess.to_numpy(dtype=np.float64)
            std_per = float(np.std(ex_vals, ddof=1))
            daily_sr = float(np.mean(ex_vals)) / std_per if std_per > 1e-12 else 0.0
            ann_sr = daily_sr * float(np.sqrt(eff_ann))
            skew_val = float(cast(Any, excess.skew())) if n_obs > 2 else 0.0
            kurt_val = float(cast(Any, excess.kurtosis())) if n_obs > 3 else 0.0
            skew_val = 0.0 if np.isnan(skew_val) else skew_val
            kurt_val = 0.0 if np.isnan(kurt_val) else kurt_val
        else:
            ann_sr = 0.0
            daily_sr = 0.0
            skew_val = 0.0
            kurt_val = 0.0

        with self._lock:
            if self._enabled and config_key is not None:
                for idx, existing in enumerate(self._trials):
                    if (
                        existing.dataset_id == dataset_id
                        and existing.config_key == config_key
                    ):
                        updated = BacktestTrialRecord(
                            trial_id=existing.trial_id,
                            strategy_name=strategy_name,
                            n_observations=n_obs,
                            annualized_sharpe=float(ann_sr),
                            daily_sharpe=float(daily_sr),
                            skewness=float(skew_val),
                            kurtosis=float(kurt_val),
                            timestamp=datetime.now(tz=UTC).isoformat(),
                            ann_factor=float(eff_ann),
                            dataset_id=dataset_id,
                            config_key=config_key,
                        )
                        self._trials[idx] = updated
                        return updated

            trial_id = len(self._trials) + 1
            rec = BacktestTrialRecord(
                trial_id=trial_id,
                strategy_name=strategy_name,
                n_observations=n_obs,
                annualized_sharpe=float(ann_sr),
                daily_sharpe=float(daily_sr),
                skewness=float(skew_val),
                kurtosis=float(kurt_val),
                timestamp=datetime.now(tz=UTC).isoformat(),
                ann_factor=float(eff_ann),
                dataset_id=dataset_id,
                config_key=config_key,
            )
            if self._enabled:
                self._trials.append(rec)
            return rec

    def sharpe_variance(
        self, annualized: bool = True, dataset_id: str | None = None
    ) -> float:
        """
        Computes the empirical variance Var[{SR_n}] across recorded trials.
        """
        with self._lock:
            scoped = (
                self._trials
                if dataset_id is None
                else [t for t in self._trials if t.dataset_id == dataset_id]
            )
            if len(scoped) < 2:
                return 0.0
            vals = np.array(
                [t.annualized_sharpe if annualized else t.daily_sharpe for t in scoped],
                dtype=np.float64,
            )
            vals = vals[np.isfinite(vals)]
            if len(vals) < 2:
                return 0.0
            return float(np.var(vals, ddof=1))

    def expected_max_sharpe(
        self,
        n_trials: int | None = None,
        sharpe_std: float | None = None,
        mean_sharpe: float = 0.0,
        annualized: bool = True,
        ann_factor: float | None = None,
        dataset_id: str | None = None,
    ) -> float:
        """
        Computes E[max_n SR_n] under the False Strategy Theorem across `n_trials`.
        """
        with self._lock:
            scoped = (
                self._trials
                if dataset_id is None
                else [t for t in self._trials if t.dataset_id == dataset_id]
            )
            eff_n = n_trials if n_trials is not None else max(len(scoped), 1)
            eff_ann = (
                float(ann_factor)
                if ann_factor is not None
                else (float(scoped[-1].ann_factor) if scoped else 252.0)
            )
            if sharpe_std is None:
                var_sr = self.sharpe_variance(
                    annualized=annualized, dataset_id=dataset_id
                )
                sharpe_std = float(np.sqrt(max(var_sr, 0.0)))
                if sharpe_std <= 1e-12 and len(scoped) > 0:
                    avg_t = max(int(np.mean([t.n_observations for t in scoped])), 2)
                    se_daily = 1.0 / float(np.sqrt(avg_t - 1))
                    sharpe_std = (
                        se_daily * float(np.sqrt(eff_ann)) if annualized else se_daily
                    )
        return compute_expected_max_sharpe(
            n_trials=eff_n, sharpe_std=sharpe_std, mean_sharpe=mean_sharpe
        )

    def compute_dsr(
        self,
        source: BacktestResult | pd.Series | np.ndarray,
        risk_free_rate: float | pd.Series = 0.0,
        target_sharpe: float = 0.0,
        n_trials: int | None = None,
        ann_factor: float | None = None,
        dataset_id: str | None = None,
    ) -> tuple[float, float]:
        """
        Evaluates `(deflated_sharpe_ratio, expected_max_sharpe_ratio)` for a strategy using
        the tracker's accumulated trial count `N` and empirical trial Sharpe distribution.
        """
        returns = source.returns if isinstance(source, BacktestResult) else source
        with self._lock:
            scoped = (
                self._trials
                if dataset_id is None
                else [t for t in self._trials if t.dataset_id == dataset_id]
            )
            eff_n = n_trials if n_trials is not None else max(len(scoped), 1)
            sharpes = [t.annualized_sharpe for t in scoped]
            eff_ann = (
                float(ann_factor)
                if ann_factor is not None
                else (
                    resolve_annualization_factor(returns)
                    if isinstance(returns, pd.Series)
                    else (float(scoped[-1].ann_factor) if scoped else 252.0)
                )
            )
        return compute_deflated_sharpe_ratio(
            portfolio_returns=returns,
            n_trials=eff_n,
            trial_sharpes=sharpes if len(sharpes) >= 2 else None,
            risk_free_rate=risk_free_rate,
            target_sharpe=target_sharpe,
            ann_factor=eff_ann,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Exports the complete session ledger of executed backtest trials as a DataFrame."""
        with self._lock:
            if not self._trials:
                return pd.DataFrame(
                    columns=[
                        "trial_id",
                        "strategy_name",
                        "n_observations",
                        "annualized_sharpe",
                        "daily_sharpe",
                        "skewness",
                        "kurtosis",
                        "timestamp",
                    ]
                )
            return pd.DataFrame([t.__dict__ for t in self._trials]).set_index(
                "trial_id"
            )


@dataclass
class ComparisonResult:
    """
    Container output of `MultiStrategyComparator.run(...)` (`BenchmarkSuite`).
    Provides:
      - `summary_table`: Strategy-by-metric DataFrame including raw metrics, `deflated_sharpe_ratio`,
        `expected_max_sharpe_ratio`, `n_trials`, and attribution highlights.
      - `results`: Dict mapping strategy name -> `BacktestResult`.
      - `scenario_results`: Optional dict mapping strategy name -> `MonteCarloResult` across synthetic paths.
      - `attributions`: Dict mapping strategy name -> `AttributionResult` (Brinson-Fachler, Factor, Frictional Drag).
      - `n_trials`: Total backtest trials accounted for in the DSR multiple-testing penalty.
    """

    summary_table: pd.DataFrame
    results: dict[str, BacktestResult]
    attributions: dict[str, AttributionResult] = field(default_factory=dict)
    scenario_results: dict[str, MonteCarloResult] | None = None
    n_trials: int = 1
    expected_max_sharpe: float = 0.0
    top2_sharpe_gap: float = 0.0
    top2_sharpe_gap_warning: bool = False
    used_excess_returns: bool = True


class MultiStrategyComparator:
    """
    Concurrent multi-strategy walk-forward benchmark suite with Deflated Sharpe Ratio (DSR)
    multiple-testing correction and automated Brinson-Fachler / Factor / Frictional attribution.
    """

    def __init__(
        self,
        pipelines: Mapping[str, StrategyPipeline | WalkForwardEngine],
        splitter: BaseWindowSplitter | None = None,
        cost_model: BaseCostModel | None = None,
        rebalance_freq: str = "ME",
        drift_weights: bool = True,
        rebalance_threshold: float | None = None,
        short_borrow_bps: float = 0.0,
        max_gross_leverage: float | None = None,
        benchmark: str | pd.Series | BacktestResult | None = None,
        sector_map: Mapping[str, str] | pd.Series | pd.DataFrame | None = None,
        factor_returns: pd.DataFrame | None = None,
        max_workers: int | None = None,
        reset_tracker: bool = False,
        track_trial: bool = True,
        financing_model: BaseFinancingModel | None = None,
        initial_nav: float = 1.0,
        ann_factor: float | None = None,
        execution_lag: int = 0,
        on_solver_failure: SolverFailurePolicy | None = None,
    ) -> None:
        if not pipelines:
            raise ValueError(
                "`MultiStrategyComparator` requires at least one pipeline or engine."
            )
        self.pipelines = dict(pipelines)
        self._splitter_is_default = splitter is None
        self.splitter = splitter or RollingWindowSplitter(lookback_window=252)
        self.cost_model = cost_model or FlatBpsCostModel(bps=10.0)
        self.rebalance_freq = rebalance_freq
        self.drift_weights = drift_weights
        self.rebalance_threshold = rebalance_threshold
        self.short_borrow_bps = short_borrow_bps
        self.max_gross_leverage = max_gross_leverage
        self.benchmark = benchmark
        self.sector_map = sector_map
        self.factor_returns = factor_returns
        self.max_workers = max_workers
        self.reset_tracker = reset_tracker
        self.track_trial = track_trial
        self.financing_model = financing_model
        self.initial_nav = float(initial_nav)
        self.ann_factor: float | None = (
            float(ann_factor) if ann_factor is not None else None
        )
        self.execution_lag = int(execution_lag)
        self.on_solver_failure = on_solver_failure
        self.last_result: ComparisonResult | None = None

    def _build_engine(
        self, item: StrategyPipeline | WalkForwardEngine
    ) -> WalkForwardEngine:
        from pyalloq_backtest.engine import WalkForwardEngine

        if isinstance(item, WalkForwardEngine):
            return item
        return WalkForwardEngine(
            pipeline=item,
            splitter=None if self._splitter_is_default else self.splitter,
            cost_model=self.cost_model,
            rebalance_freq=self.rebalance_freq,
            drift_weights=self.drift_weights,
            rebalance_threshold=self.rebalance_threshold,
            short_borrow_bps=self.short_borrow_bps,
            max_gross_leverage=self.max_gross_leverage,
            track_trial=self.track_trial,
            financing_model=self.financing_model,
            initial_nav=self.initial_nav,
            ann_factor=self.ann_factor,
            execution_lag=self.execution_lag,
            on_solver_failure=self.on_solver_failure,
            benchmark_returns=self.benchmark
            if isinstance(self.benchmark, pd.Series)
            else (
                self.benchmark.returns
                if isinstance(self.benchmark, BacktestResult)
                else None
            ),
        )

    @staticmethod
    def _evaluate_on_scenarios(
        bt_res: BacktestResult,
        scenario_data: ScenarioMarketData,
        risk_free_rate: float = 0.0,
        ann_factor: float | None = None,
    ) -> MonteCarloResult:
        """
        Evaluates a strategy's latest target weights (preserving cash and leverage) across
        all M paths of ``ScenarioMarketData`` to produce a ``MonteCarloResult``.
        """
        w_ser: pd.Series | None = None
        if bt_res.target_weights is not None and not bt_res.target_weights.empty:
            valid_tw = bt_res.target_weights.dropna(how="all")
            if len(valid_tw) > 0:
                w_ser = valid_tw.iloc[-1]
        if w_ser is None:
            valid_w = bt_res.weights.dropna(how="all")
            if len(valid_w) > 0:
                w_ser = valid_w.iloc[-1]
            else:
                n = len(scenario_data.asset_names)
                w_ser = pd.Series(1.0 / max(1, n), index=scenario_data.asset_names)

        # Preserve explicit cash (sum < 1) and leverage (sum > 1); never renormalize to 100%.
        w_arr = (
            w_ser.reindex(scenario_data.asset_names)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )

        eff_ann = (
            float(ann_factor)
            if ann_factor is not None
            else resolve_annualization_factor(scenario_data.timestamps)
        )
        net_exp = float(np.sum(w_arr))
        cash_or_borrow_w = 1.0 - net_exp
        rf_step = float(risk_free_rate) / max(eff_ann, 1e-12)
        # scenario_data.returns has shape (M, T, N)
        path_rets_m_t = (
            np.tensordot(
                scenario_data.returns.astype(np.float64), w_arr, axes=([2], [0])
            )
            + cash_or_borrow_w * rf_step
        )  # (M, T)
        path_eq_m_t = np.cumprod(np.maximum(0.0, 1.0 + path_rets_m_t), axis=1)

        cols = [f"Path_{m}" for m in range(scenario_data.n_paths)]
        returns_df = pd.DataFrame(
            path_rets_m_t.T, index=scenario_data.timestamps, columns=cols
        )
        equity_df = pd.DataFrame(
            path_eq_m_t.T, index=scenario_data.timestamps, columns=cols
        )

        means = returns_df.mean(axis=0) * eff_ann
        stds = returns_df.std(axis=0) * np.sqrt(eff_ann)
        sharpes = ((means - risk_free_rate) / stds.replace(0.0, np.nan)).fillna(0.0)
        tot_rets = equity_df.iloc[-1] - 1.0
        running_max = equity_df.cummax(axis=0).clip(lower=1.0).replace(0.0, np.nan)
        mdds = ((equity_df - running_max) / running_max).min(axis=0).fillna(0.0)

        metrics_dist = pd.DataFrame(
            {
                "total_return": tot_rets,
                "annualized_return": means,
                "annualized_volatility": stds,
                "sharpe_ratio": sharpes,
                "maximum_drawdown": mdds,
            },
            index=cols,
        )
        return MonteCarloResult(
            returns_matrix=returns_df,
            equity_curves=equity_df,
            metrics_distribution=metrics_dist,
        )

    @staticmethod
    def _summarize_monte_carlo(mc_res: MonteCarloResult) -> dict[str, float]:
        """Compute summary statistics from a ``MonteCarloResult``."""
        term_rets = (mc_res.equity_curves.iloc[-1] - 1.0).to_numpy(dtype=np.float64)
        p5 = float(np.percentile(term_rets, 5.0))
        tail = term_rets[term_rets <= p5]
        cvar_95 = float(np.mean(tail)) if len(tail) > 0 else float(np.min(term_rets))
        mdds = mc_res.metrics_distribution["maximum_drawdown"].to_numpy(
            dtype=np.float64
        )
        sharpes = mc_res.metrics_distribution["sharpe_ratio"].to_numpy(dtype=np.float64)
        return {
            "sim_median_return": float(np.median(term_rets)),
            "sim_mean_return": float(np.mean(term_rets)),
            "sim_p10_return": float(np.percentile(term_rets, 10.0)),
            "sim_p90_return": float(np.percentile(term_rets, 90.0)),
            "sim_cvar_95": cvar_95,
            "sim_median_mdd": float(np.median(mdds)),
            "sim_prob_gain": float(np.mean(term_rets > 0.0)),
            "sim_median_sharpe": float(np.median(sharpes)),
        }

    def run(
        self,
        data: MarketData,
        scenario_data: ScenarioMarketData | None = None,
    ) -> ComparisonResult:
        """
        Executes all configured strategy pipelines concurrently over `data`, updates the
        `BacktestTracker` singleton, computes the rigorous Deflated Sharpe Ratio (DSR) across
        all trials, runs 3-pillar performance attribution, and returns a `ComparisonResult`.
        """
        tracker = BacktestTracker.instance()
        if self.reset_tracker:
            tracker.reset()

        names = list(self.pipelines.keys())
        engines = {name: self._build_engine(self.pipelines[name]) for name in names}

        def _exec_one(name: str) -> tuple[str, BacktestResult]:
            res = engines[name].run(data)
            res.name = name
            return name, res

        n_workers = self.max_workers or min(len(names), 8)
        raw_results: dict[str, BacktestResult] = {}
        if n_workers <= 1 or len(names) == 1:
            for name in names:
                _, r = _exec_one(name)
                raw_results[name] = r
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_exec_one, name) for name in names]
                for fut in futures:
                    k, r = fut.result()
                    raw_results[k] = r

        # Preserve user dictionary order
        ordered_results: dict[str, BacktestResult] = {
            name: raw_results[name] for name in names
        }

        # Resolve benchmark returns & weights for cross-strategy comparison & attribution
        bench_result: BacktestResult | None = None
        bench_returns: pd.Series | None = None
        if isinstance(self.benchmark, str) and self.benchmark in ordered_results:
            bench_result = ordered_results[self.benchmark]
            bench_returns = bench_result.returns
        elif isinstance(self.benchmark, BacktestResult):
            bench_result = self.benchmark
            bench_returns = bench_result.returns
        elif isinstance(self.benchmark, pd.Series):
            bench_returns = self.benchmark
        else:
            # Default benchmark: Equal-Weight daily return across assets in `data`
            asset_rets = compute_clean_returns(data.prices)
            bench_returns = asset_rets.mean(axis=1)

        # Synchronize DSR across all strategies using post-batch dataset-scoped tracker state
        dataset_id = BacktestTracker.dataset_fingerprint(data)
        scoped_n = tracker.n_trials_for(dataset_id)
        scoped_sharpes = tracker.trial_sharpes_for(dataset_id)
        total_n_trials = max(scoped_n, len(ordered_results))
        all_trial_sharpes = scoped_sharpes
        if len(all_trial_sharpes) < len(ordered_results):
            all_trial_sharpes = [
                float(
                    cast_val(r.tear_sheet.loc["sharpe_ratio", "Value"])
                    if "sharpe_ratio" in r.tear_sheet.index
                    else 0.0
                )
                for r in ordered_results.values()
            ]

        eff_ann_factor = (
            self.ann_factor
            if self.ann_factor is not None
            else resolve_annualization_factor(data.prices)
        )
        attributor = PerformanceAttributor(ann_factor=eff_ann_factor)
        attributions: dict[str, AttributionResult] = {}
        summary_rows: dict[str, dict[str, float]] = {}

        for name, bt_res in ordered_results.items():
            updated_ts = MetricsTearSheet.generate(
                portfolio_returns=bt_res.returns,
                risk_free_rate=data.risk_free_rate,
                weights=bt_res.weights.reindex(bt_res.returns.index),
                turnover=bt_res.turnover.reindex(bt_res.returns.index)
                if bt_res.turnover is not None
                else None,
                benchmark_returns=bench_returns,
                n_trials=total_n_trials,
                trial_sharpes=all_trial_sharpes,
                ann_factor=eff_ann_factor,
            )
            bt_res.tear_sheet = updated_ts

            attr_res = attributor.attribute(
                backtest_result=bt_res,
                market_data=data,
                benchmark_weights=bench_result,
                benchmark_returns=bench_returns,
                sector_map=self.sector_map,
                factor_returns=self.factor_returns,
            )
            attributions[name] = attr_res

            row_dict = {
                str(idx): float(cast_val(updated_ts.loc[idx, "Value"]))
                for idx in updated_ts.index
            }
            row_dict["n_trials"] = float(total_n_trials)
            row_dict["brinson_allocation"] = attr_res.brinson.total_allocation_effect
            row_dict["brinson_selection"] = attr_res.brinson.total_selection_effect
            row_dict["brinson_interaction"] = attr_res.brinson.total_interaction_effect
            row_dict["factor_alpha"] = attr_res.factor.annualized_alpha
            row_dict["factor_r_squared"] = attr_res.factor.r_squared
            row_dict["total_cost_drag"] = float(
                attr_res.frictional.waterfall_summary["total_explicit_cost_drag"]
            )
            row_dict["alpha_decay_drift_drag"] = float(
                attr_res.frictional.waterfall_summary["alpha_decay_and_drift_drag"]
            )
            summary_rows[name] = row_dict

        summary_df = pd.DataFrame.from_dict(summary_rows, orient="index")
        summary_df.index.name = "Strategy"

        scenario_results: dict[str, MonteCarloResult] | None = None
        if scenario_data is not None:
            rf_scalar = (
                float(data.risk_free_rate.mean())
                if isinstance(data.risk_free_rate, pd.Series)
                else float(data.risk_free_rate)
            )
            scenario_results = {
                name: self._evaluate_on_scenarios(
                    bt_res,
                    scenario_data,
                    risk_free_rate=rf_scalar,
                    ann_factor=eff_ann_factor,
                )
                for name, bt_res in ordered_results.items()
            }
            sim_cols = (
                "sim_median_return",
                "sim_p10_return",
                "sim_p90_return",
                "sim_cvar_95",
                "sim_median_mdd",
                "sim_prob_gain",
            )
            sim_rows = {
                name: self._summarize_monte_carlo(mc_res)
                for name, mc_res in scenario_results.items()
            }
            sim_df = pd.DataFrame.from_dict(sim_rows, orient="index")
            for col in sim_cols:
                summary_df[col] = sim_df[col].reindex(summary_df.index)

        sr0_val = (
            float(summary_df["expected_max_sharpe_ratio"].iloc[0])
            if "expected_max_sharpe_ratio" in summary_df.columns and len(summary_df) > 0
            else 0.0
        )

        # Polyhedral-lemma post-selection top-2 Sharpe margin check (arXiv:2606.01650v2)
        if "sharpe_ratio" in summary_df.columns and len(summary_df) >= 2:
            sorted_srs = np.sort(summary_df["sharpe_ratio"].to_numpy(dtype=np.float64))[
                ::-1
            ]
            top2_gap = float(abs(sorted_srs[0] - sorted_srs[1]))
            top2_warn = bool(top2_gap < 0.05)
        else:
            top2_gap = 0.0
            top2_warn = False

        summary_df["top2_sharpe_gap"] = top2_gap
        summary_df["top2_sharpe_gap_warning"] = float(top2_warn)

        rf_check = (
            float(data.risk_free_rate.abs().mean())
            if isinstance(data.risk_free_rate, pd.Series)
            else abs(float(data.risk_free_rate))
        )
        used_excess = bool(rf_check > 0.0 or self.benchmark is not None)

        comp_res = ComparisonResult(
            summary_table=summary_df,
            results=ordered_results,
            attributions=attributions,
            scenario_results=scenario_results,
            n_trials=total_n_trials,
            expected_max_sharpe=sr0_val,
            top2_sharpe_gap=top2_gap,
            top2_sharpe_gap_warning=top2_warn,
            used_excess_returns=used_excess,
        )
        self.last_result = comp_res
        return comp_res


def cast_val(v: Any) -> float:
    return float(v)


BenchmarkSuite = MultiStrategyComparator
