import warnings
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureScope
from pyalloq_core.financing import BaseFinancingModel
from pyalloq_core.pipeline import SolverFailurePolicy, StrategyPipeline
from pyalloq_core.results import BacktestResult, OptimizationFailedError
from pyalloq_core.state import PortfolioState, TaxLotLedger
from pyalloq_core.utils import detect_frozen_assets, resolve_annualization_factor

from pyalloq_backtest.benchmark import BacktestTracker
from pyalloq_backtest.costs import BaseCostModel, CostData, FlatBpsCostModel
from pyalloq_backtest.metrics import MetricsTearSheet
from pyalloq_backtest.risk import BaseRiskHook
from pyalloq_backtest.splitters import BaseWindowSplitter, RollingWindowSplitter


def _compute_causal_returns_and_missing(
    prices: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal per-asset returns, validity mask, and consecutive missing bars.

    Each asset's return on bar ``t`` is computed strictly against its most recent prior
    valid positive quote (zero lookahead). Missing bars yield ``0.0`` return and increment
    ``consec_missing[t, j]`` once the asset has previously traded.
    """
    px = prices.to_numpy(dtype=np.float64)
    n_dates, n_assets = px.shape
    rets = np.zeros((n_dates, n_assets), dtype=np.float64)
    valid_mask = np.isfinite(px) & (px > 0.0)
    consec_missing = np.zeros((n_dates, n_assets), dtype=np.int64)

    last_px = np.full(n_assets, np.nan, dtype=np.float64)
    seen = np.zeros(n_assets, dtype=bool)
    miss_streak = np.zeros(n_assets, dtype=np.int64)

    for t in range(n_dates):
        for j in range(n_assets):
            if valid_mask[t, j]:
                if seen[j] and last_px[j] > 0.0:
                    rets[t, j] = (px[t, j] / last_px[j]) - 1.0
                last_px[j] = px[t, j]
                seen[j] = True
                miss_streak[j] = 0
            else:
                if seen[j]:
                    miss_streak[j] += 1
                    consec_missing[t, j] = miss_streak[j]
    return rets, valid_mask, consec_missing


def _subset_market_data_assets(data: MarketData, keep_assets: list[str]) -> MarketData:
    """Slice ``MarketData`` to a subset of tradable/eligible assets."""
    keep_set = set(keep_assets)
    sub_prices = data.prices.reindex(columns=keep_assets).copy()
    sub_prices.attrs.update(data.prices.attrs)

    sub_features: dict[str, pd.DataFrame] = {}
    for k, df_feat in data.features.items():
        if k in data.feature_metadata:
            is_asset = data.feature_metadata[k].scope == FeatureScope.ASSET
        else:
            cols = [str(c) for c in df_feat.columns]
            is_asset = len(data.assets) > 0 and set(cols).issuperset(set(data.assets))
        if is_asset:
            sub_features[k] = df_feat.reindex(columns=keep_assets)
        else:
            sub_features[k] = df_feat

    sub_cs = data.cross_sectional
    if (
        sub_cs is not None
        and not sub_cs.empty
        and keep_set.intersection(set(sub_cs.index))
    ):
        sub_cs = sub_cs.reindex(keep_assets)

    sub_rel = (
        {}
        if (data.relational_features and len(keep_assets) != len(data.assets))
        else data.relational_features
    )

    return MarketData(
        assets=list(keep_assets),
        prices=sub_prices,
        features=sub_features,
        future_features=data.future_features,
        cross_sectional=sub_cs,
        risk_free_rate=data.risk_free_rate,
        risk_aversion=data.risk_aversion,
        feature_metadata=dict(data.feature_metadata),
        relational_features=sub_rel,
        base_currency=data.base_currency,
        prices_in_local_currency=data.prices_in_local_currency,
    )


class WalkForwardEngine:
    def __init__(
        self,
        pipeline: StrategyPipeline,
        splitter: BaseWindowSplitter | None = None,
        cost_model: BaseCostModel | None = None,
        rebalance_freq: str = "ME",
        drift_weights: bool = True,
        rebalance_threshold: float | None = None,
        short_borrow_bps: float = 0.0,
        max_gross_leverage: float | None = None,
        benchmark_returns: pd.Series | None = None,
        track_trial: bool = True,
        feature_pipeline: Any | None = None,
        audit_features: bool = False,
        financing_model: BaseFinancingModel | None = None,
        initial_nav: float = 1.0,
        risk_hooks: BaseRiskHook | Sequence[BaseRiskHook] | None = None,
        tax_ledger: TaxLotLedger | None = None,
        deduct_taxes_from_returns: bool = True,
        allow_tax_loss_credit: bool = True,
        ann_factor: float | None = None,
        execution_lag: int = 0,
        on_solver_failure: SolverFailurePolicy | None = None,
        max_missing_days: int = 5,
        min_asset_returns: int | None = None,
    ) -> None:
        nav_val = float(initial_nav)
        if not np.isfinite(nav_val) or nav_val <= 0.0:
            raise ValueError("initial_nav must be finite and strictly positive.")
        lag_val = int(execution_lag)
        if lag_val < 0:
            raise ValueError("execution_lag must be >= 0.")
        miss_val = int(max_missing_days)
        if miss_val < 1:
            raise ValueError("max_missing_days must be >= 1.")
        if on_solver_failure is not None and on_solver_failure not in (
            "raise",
            "hold",
            "cash",
            "equal_weight",
        ):
            raise ValueError(
                f"Invalid on_solver_failure={on_solver_failure!r}. "
                "Expected one of ('raise', 'hold', 'cash', 'equal_weight')."
            )
        self.pipeline = pipeline
        self.rebalance_freq = rebalance_freq
        self.drift_weights = drift_weights
        self.rebalance_threshold = rebalance_threshold
        self.short_borrow_bps = short_borrow_bps
        self.max_gross_leverage = max_gross_leverage
        self.benchmark_returns = benchmark_returns
        self.track_trial = track_trial
        self.feature_pipeline = feature_pipeline
        self.audit_features = bool(audit_features)
        self.financing_model = financing_model
        self.initial_nav = nav_val
        self.tax_ledger = tax_ledger
        self.deduct_taxes_from_returns = bool(deduct_taxes_from_returns)
        self.allow_tax_loss_credit = bool(allow_tax_loss_credit)
        self.ann_factor: float | None = (
            float(ann_factor) if ann_factor is not None else None
        )
        self.execution_lag = lag_val
        self.on_solver_failure: SolverFailurePolicy | None = on_solver_failure
        self.max_missing_days = miss_val
        self.min_asset_returns = (
            int(min_asset_returns) if min_asset_returns is not None else None
        )
        if risk_hooks is None:
            self.risk_hooks: tuple[BaseRiskHook, ...] = ()
        elif isinstance(risk_hooks, BaseRiskHook):
            self.risk_hooks = (risk_hooks,)
        else:
            self.risk_hooks = tuple(risk_hooks)

        self._splitter_is_default = splitter is None
        self.splitter = splitter or RollingWindowSplitter(lookback_window=252)
        self.cost_model = cost_model or FlatBpsCostModel(bps=10.0)

    def _resolve_rebalance_dates(self, prices: pd.DataFrame) -> pd.DatetimeIndex:
        """
        Maps calendar resample periods to the actual last trading timestamp in `prices.index`
        within each bucket so weekend/holiday period-ends are never silently dropped.
        """
        idx_series = pd.Series(prices.index, index=prices.index)
        resampled = idx_series.resample(self.rebalance_freq).last().dropna()
        return pd.DatetimeIndex(resampled.values).unique()

    def _extract_features_slice(
        self, data: MarketData, date: pd.Timestamp
    ) -> dict[str, CostData] | None:
        daily_feats: dict[str, CostData] = {}
        if data.features:
            for k, v in data.features.items():
                if date in v.index:
                    daily_feats[k] = v.loc[date]
        if date in data.prices.index and "price" not in daily_feats:
            daily_feats["price"] = data.prices.loc[date]
        return daily_feats or None

    def _filter_eligible_window(
        self,
        data_window: MarketData,
        all_assets: list[str],
        dt: pd.Timestamp,
        data_warnings: list[str],
    ) -> tuple[MarketData | None, list[str]]:
        if data_window.prices.empty:
            return None, []
        latest_row = (
            data_window.prices.reindex(columns=all_assets)
            .iloc[-1]
            .to_numpy(dtype=np.float64)
        )
        tradable = [
            a for a, p in zip(all_assets, latest_row) if np.isfinite(p) and p > 0.0
        ]
        if not tradable:
            msg = f"{dt.date()}: No tradable assets with valid price."
            data_warnings.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)
            return None, []

        frozen = set(detect_frozen_assets(data_window.prices.reindex(columns=tradable)))
        if frozen and len(frozen) < len(tradable):
            frozen_list = sorted(frozen)
            msg = (
                f"{dt.date()}: Excluding frozen/stale asset(s) {frozen_list} "
                "from optimization window."
            )
            if msg not in data_warnings:
                data_warnings.append(msg)
                warnings.warn(msg, UserWarning, stacklevel=3)
            tradable = [a for a in tradable if a not in frozen]

        needs_est = (
            self.pipeline.cov_estimator is not None
            or self.pipeline.returns_estimator is not None
            or bool(getattr(self.pipeline.allocator, "requires_cov", True))
            or bool(getattr(self.pipeline.allocator, "requires_returns", True))
        )
        if needs_est and len(data_window.prices) >= 3:
            n_win_rets = len(data_window.prices) - 1
            eff_min = (
                self.min_asset_returns
                if self.min_asset_returns is not None
                else min(30, max(2, n_win_rets // 2))
            )
            eff_min = min(eff_min, max(1, n_win_rets))
            ret_counts = (
                data_window.prices.reindex(columns=tradable)
                .pct_change(fill_method=None)
                .notna()
                .sum()
            )
            eligible = [a for a in tradable if int(ret_counts.get(a, 0)) >= eff_min]
            dropped = [a for a in tradable if a not in eligible]
            if dropped:
                msg = (
                    f"{dt.date()}: Excluding asset(s) {dropped} with fewer than "
                    f"{eff_min} valid return observations in {len(data_window.prices)}-row window."
                )
                data_warnings.append(msg)
                warnings.warn(msg, UserWarning, stacklevel=3)
            tradable = eligible

        if not tradable:
            return None, []
        if (
            len(tradable) == len(all_assets)
            and list(data_window.prices.columns) == all_assets
        ):
            return data_window, all_assets
        return _subset_market_data_assets(data_window, tradable), tradable

    def run(
        self,
        data: MarketData,
    ) -> BacktestResult:
        working_data = data
        stateful_pipe: Any | None = None
        if self.feature_pipeline is not None:
            auditor: Any | None = None
            if self.audit_features:
                try:
                    from pyalloq_features.diagnostics.leakage import (
                        CausalLeakageAuditor,
                    )
                except ImportError as exc:
                    raise ImportError(
                        "WalkForwardEngine(audit_features=True) requires "
                        "'pyalloq-features' to be installed."
                    ) from exc
                auditor = CausalLeakageAuditor()

            if hasattr(self.feature_pipeline, "split_phases"):
                online_pipe, stateful_cand = self.feature_pipeline.split_phases()
                if getattr(online_pipe, "steps", None):
                    if auditor is not None:
                        auditor.assert_causal(online_pipe, working_data)
                    working_data = online_pipe.run(working_data)
                if getattr(stateful_cand, "steps", None):
                    stateful_pipe = stateful_cand
            else:
                if auditor is not None:
                    auditor.assert_causal(self.feature_pipeline, working_data)
                working_data = self.feature_pipeline.run(working_data)

        eff_ann_factor = (
            self.ann_factor
            if self.ann_factor is not None
            else resolve_annualization_factor(working_data.prices)
        )
        active_splitter = self.splitter
        if self._splitter_is_default and eff_ann_factor < 200.0:
            if eff_ann_factor <= 12.0:
                default_lb = min(60, max(12, len(working_data.prices) // 3))
            elif eff_ann_factor <= 52.0:
                default_lb = min(52, max(16, len(working_data.prices) // 3))
            else:
                default_lb = 252
            active_splitter = RollingWindowSplitter(lookback_window=default_lb)

        rebalance_dates = self._resolve_rebalance_dates(working_data.prices)

        split_windows: dict[pd.Timestamp, MarketData] = {
            pd.Timestamp(cast(Any, current_date)): data_window
            for current_date, data_window in active_splitter.split(
                working_data, rebalance_dates
            )
        }

        if not split_windows:
            empty_ret = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            empty_w = pd.DataFrame(columns=data.prices.columns, index=data.prices.index)
            tear_sheet = MetricsTearSheet.generate(
                empty_ret,
                risk_free_rate=data.risk_free_rate,
                ann_factor=eff_ann_factor,
            )
            return BacktestResult(
                name=self.pipeline.allocator.__class__.__name__,
                returns=empty_ret,
                weights=empty_w,
                tear_sheet=tear_sheet,
                target_weights=empty_w,
                turnover=pd.Series(0.0, index=data.prices.index),
                costs=pd.Series(0.0, index=data.prices.index),
                metadata={
                    "ann_factor": eff_ann_factor,
                    "execution_lag": self.execution_lag,
                },
            )

        all_dates = data.prices.index
        assets = list(data.prices.columns)
        n_dates = len(all_dates)
        n_assets = len(assets)

        data_warnings: list[str] = []
        delisting_events: list[dict[str, Any]] = []
        solver_failures: list[dict[str, Any]] = []

        n_missing_px = int(data.prices.isna().sum().sum())
        if n_missing_px > 0:
            cols_missing = [
                str(c) for c in data.prices.columns[data.prices.isna().any()]
            ]
            msg = (
                f"Input prices contain {n_missing_px} missing value(s) across {cols_missing[:5]}. "
                "Using causal last-valid-price returns and excluding non-tradable assets per rebalance."
            )
            data_warnings.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        global_frozen = detect_frozen_assets(data.prices)
        if global_frozen:
            msg = (
                f"Detected frozen/stale price series in {global_frozen}. "
                "This may indicate a delisted or halted asset."
            )
            data_warnings.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        # Per-period risk-free rate for uninvested cash balance / default margin borrowing
        if isinstance(data.risk_free_rate, pd.Series):
            rf_daily = (
                data.risk_free_rate.reindex(all_dates).ffill().fillna(0.0).to_numpy()
                / eff_ann_factor
            )
        else:
            rf_daily = np.full(n_dates, float(data.risk_free_rate) / eff_ann_factor)

        rets_aligned, _price_valid, consec_missing = (
            _compute_causal_returns_and_missing(data.prices)
        )
        weights_history: list[pd.Series] = []

        held_weights_arr = np.full((n_dates, n_assets), np.nan, dtype=np.float64)
        turnover_arr = np.zeros(n_dates, dtype=np.float64)
        costs_arr = np.zeros(n_dates, dtype=np.float64)
        spread_costs_arr = np.zeros(n_dates, dtype=np.float64)
        impact_costs_arr = np.zeros(n_dates, dtype=np.float64)
        borrow_costs_arr = np.zeros(n_dates, dtype=np.float64)
        short_rebates_arr = np.zeros(n_dates, dtype=np.float64)
        margin_interest_arr = np.zeros(n_dates, dtype=np.float64)
        financing_drag_arr = np.zeros(n_dates, dtype=np.float64)
        tax_costs_arr = np.zeros(n_dates, dtype=np.float64)
        gross_port_ret_arr = np.full(n_dates, np.nan, dtype=np.float64)
        paper_port_ret_arr = np.full(n_dates, np.nan, dtype=np.float64)

        active = False
        nav = float(self.initial_nav)
        peak_nav = float(self.initial_nav)
        risk_events: list[dict[str, Any]] = []
        active_ledger = self.tax_ledger.clone() if self.tax_ledger is not None else None
        tot_st_gain = 0.0
        tot_lt_gain = 0.0
        tot_wash_disallowed = 0.0
        tot_net_tax_dollars = 0.0
        loss_carryforward_pool = 0.0
        current_post_rebalance_w = np.zeros(n_assets, dtype=np.float64)
        current_target_w = np.zeros(n_assets, dtype=np.float64)
        daily_borrow_rate = (self.short_borrow_bps / 10000.0) / eff_ann_factor

        # Initial entry cost is accrued on the first active return day so it is never dropped
        pending_entry_cost = 0.0
        pending_entry_spread = 0.0
        pending_entry_impact = 0.0
        pending_entry_tax = 0.0
        # Pending lagged rebalance order: (exec_idx, target_w, decision_dt, cost_mult, forced)
        pending_order: tuple[int, np.ndarray, pd.Timestamp, float, bool] | None = None

        eff_failure_policy: SolverFailurePolicy = (
            self.on_solver_failure
            if self.on_solver_failure is not None
            else getattr(self.pipeline, "on_solver_failure", "raise")
        )

        def _apply_tax_rebalance(
            t_idx_step: int,
            dt_step: pd.Timestamp,
            post_w: np.ndarray,
            nav_basis: float,
            px_row: pd.Series,
            defer_to_entry: bool = False,
        ) -> float:
            nonlocal \
                tot_st_gain, \
                tot_lt_gain, \
                tot_wash_disallowed, \
                tot_net_tax_dollars, \
                loss_carryforward_pool, \
                pending_entry_tax, \
                pending_entry_cost
            if active_ledger is None or px_row.empty:
                return 0.0
            aligned_px = px_row.reindex(assets).to_numpy(dtype=np.float64)
            target_shares: dict[str, float] = {}
            valid_px_map: dict[str, float] = {}
            for a_idx, asset_name in enumerate(assets):
                px_val = float(aligned_px[a_idx])
                if np.isfinite(px_val) and px_val > 0.0:
                    valid_px_map[asset_name] = px_val
                    target_shares[asset_name] = max(
                        0.0, (float(post_w[a_idx]) * nav_basis) / px_val
                    )
            if not valid_px_map:
                return 0.0
            summary = active_ledger.execute_rebalance(
                target_shares=target_shares,
                prices=valid_px_map,
                as_of=dt_step,
            )
            tot_st_gain += summary.realized_short_term_gain
            tot_lt_gain += summary.realized_long_term_gain
            tot_wash_disallowed += summary.wash_sale_disallowed_loss

            net_imp = float(summary.net_tax_impact)
            if self.allow_tax_loss_credit:
                tax_cashflow = net_imp
            else:
                if net_imp < 0.0:
                    loss_carryforward_pool += -net_imp
                    tax_cashflow = 0.0
                else:
                    offset = min(loss_carryforward_pool, net_imp)
                    loss_carryforward_pool -= offset
                    tax_cashflow = net_imp - offset

            tot_net_tax_dollars += tax_cashflow
            tax_drag_frac = tax_cashflow / max(nav_basis, 1e-12)
            if defer_to_entry:
                pending_entry_tax += tax_drag_frac
                if self.deduct_taxes_from_returns:
                    pending_entry_cost += tax_drag_frac
                    return tax_drag_frac
                return 0.0
            tax_costs_arr[t_idx_step] += tax_drag_frac
            if self.deduct_taxes_from_returns:
                costs_arr[t_idx_step] += tax_drag_frac
                return tax_drag_frac
            return 0.0

        def _execute_trade(
            t_idx_step: int,
            dt_step: pd.Timestamp,
            target_w: np.ndarray,
            pre_reb_w: np.ndarray,
            nav_pre_reb: float,
            reb_cost_mult: float,
            hook_forced: bool,
            was_active_step: bool,
            px_row: pd.Series,
            feats_slice: dict[str, CostData] | None,
        ) -> tuple[np.ndarray, float]:
            nonlocal pending_entry_cost, pending_entry_spread, pending_entry_impact
            delta_w = target_w - pre_reb_w
            l1_drift = float(np.sum(np.abs(delta_w)))
            should_rebalance = (
                (not was_active_step)
                or hook_forced
                or (self.rebalance_threshold is None)
                or (l1_drift >= self.rebalance_threshold)
            )
            if not should_rebalance:
                return pre_reb_w.copy(), 0.0

            delta_series = pd.Series(delta_w, index=assets)
            step_costs = self.cost_model.calculate_costs(
                delta_series, features_slice=feats_slice
            )
            spread_part, impact_part = self.cost_model.decompose_costs(
                delta_series, features_slice=feats_slice
            )
            cost_val = float(pd.Series(step_costs).sum()) * reb_cost_mult
            spread_val = float(pd.Series(spread_part).sum()) * reb_cost_mult
            impact_val = float(pd.Series(impact_part).sum()) * reb_cost_mult
            turnover_arr[t_idx_step] += l1_drift
            day_cost = cost_val
            if not was_active_step:
                # Defer initial purchase costs to the first active return day so they hit returns
                pending_entry_spread += spread_val
                pending_entry_impact += impact_val
                pending_entry_cost += cost_val
                if active_ledger is not None and not px_row.empty:
                    nav_after_tc = max(1e-12, nav_pre_reb * (1.0 - cost_val))
                    day_cost += _apply_tax_rebalance(
                        t_idx_step,
                        dt_step,
                        target_w,
                        nav_after_tc,
                        px_row,
                        defer_to_entry=True,
                    )
            else:
                spread_costs_arr[t_idx_step] += spread_val
                impact_costs_arr[t_idx_step] += impact_val
                costs_arr[t_idx_step] += cost_val
                if active_ledger is not None and not px_row.empty:
                    nav_after_tc = max(1e-12, nav_pre_reb * (1.0 - cost_val))
                    day_cost += _apply_tax_rebalance(
                        t_idx_step,
                        dt_step,
                        target_w,
                        nav_after_tc,
                        px_row,
                        defer_to_entry=False,
                    )
            return target_w.copy(), day_cost

        for t_idx, raw_dt in enumerate(all_dates):
            dt = pd.Timestamp(raw_dt)
            gross_r = 0.0
            fin_drag = 0.0
            day_rebalance_cost = 0.0
            was_active = active

            if active:
                # 1. Hold `current_post_rebalance_w` entering day t_idx
                held_w = current_post_rebalance_w.copy()
                held_weights_arr[t_idx] = held_w

                # Accrue any deferred initial entry cost onto the first active return day
                if pending_entry_cost > 0.0 or pending_entry_tax != 0.0:
                    spread_costs_arr[t_idx] += pending_entry_spread
                    impact_costs_arr[t_idx] += pending_entry_impact
                    tax_costs_arr[t_idx] += pending_entry_tax
                    costs_arr[t_idx] += pending_entry_cost
                    pending_entry_cost = 0.0
                    pending_entry_spread = 0.0
                    pending_entry_impact = 0.0
                    pending_entry_tax = 0.0

                asset_r = rets_aligned[t_idx]
                long_exposure = float(np.sum(np.maximum(0.0, held_w)))
                short_exposure = float(np.sum(np.maximum(0.0, -held_w)))
                net_exposure = float(np.sum(held_w))
                # Free uninvested cash excludes short-sale proceeds (handled via short_rebate)
                cash_w = max(0.0, 1.0 - long_exposure)

                if self.financing_model is not None:
                    held_w_series = pd.Series(held_w, index=assets)
                    fin_feats = self._extract_features_slice(working_data, dt)
                    entering_state = PortfolioState(
                        as_of=dt,
                        nav=nav,
                        cash=float(nav * (1.0 - net_exposure)),
                        weights=held_w_series,
                    )
                    fin = self.financing_model.calculate_daily_financing(
                        held_w_series,
                        risk_free_rate=float(rf_daily[t_idx] * eff_ann_factor),
                        features_slice=fin_feats,
                        portfolio_state=entering_state,
                    )
                    borrow_cost = fin.borrow_cost
                    short_rebate = fin.short_rebate
                    margin_interest = fin.margin_interest
                    fin_drag = fin.net_drag
                else:
                    borrow_cost = short_exposure * daily_borrow_rate
                    short_rebate = 0.0
                    margin_debit = max(0.0, net_exposure - 1.0)
                    margin_interest = margin_debit * max(0.0, float(rf_daily[t_idx]))
                    fin_drag = borrow_cost + margin_interest

                gross_r = float(np.dot(held_w, asset_r)) + cash_w * float(
                    rf_daily[t_idx]
                )
                gross_port_ret_arr[t_idx] = gross_r

                paper_long_w = float(np.sum(np.maximum(0.0, current_target_w)))
                paper_cash_w = max(0.0, 1.0 - paper_long_w)
                paper_r = float(
                    np.dot(current_target_w, asset_r)
                ) + paper_cash_w * float(rf_daily[t_idx])
                paper_port_ret_arr[t_idx] = paper_r

                borrow_costs_arr[t_idx] += borrow_cost
                short_rebates_arr[t_idx] += short_rebate
                margin_interest_arr[t_idx] += margin_interest
                financing_drag_arr[t_idx] += fin_drag
                costs_arr[t_idx] += fin_drag

                # 2. Drift weights to end of day t_idx (pre-rebalance w_t^-)
                if self.drift_weights:
                    denom = (
                        1.0
                        + float(np.dot(held_w, asset_r))
                        + cash_w * float(rf_daily[t_idx])
                    )
                    if abs(denom) > 1e-12:
                        pre_reb_w = (held_w * (1.0 + asset_r)) / denom
                    else:
                        pre_reb_w = held_w.copy()
                else:
                    pre_reb_w = held_w.copy()

                # Liquidate delisted / persistently missing held positions at last valid price
                stale_held = (np.abs(pre_reb_w) > 1e-12) & (
                    consec_missing[t_idx] >= self.max_missing_days
                )
                if np.any(stale_held):
                    liq_w = pre_reb_w.copy()
                    liq_assets = [assets[j] for j in np.flatnonzero(stale_held)]
                    liq_w[stale_held] = 0.0
                    feats_liq = self._extract_features_slice(working_data, dt)
                    nav_pre_liq = max(1e-12, nav * (1.0 + gross_r - fin_drag))
                    pre_reb_w, liq_cost = _execute_trade(
                        t_idx,
                        dt,
                        liq_w,
                        pre_reb_w,
                        nav_pre_liq,
                        1.0,
                        True,
                        True,
                        working_data.prices.iloc[t_idx],
                        feats_liq,
                    )
                    day_rebalance_cost += liq_cost
                    delisting_events.append(
                        {
                            "date": dt,
                            "assets": liq_assets,
                            "reason": f"missing_for_{self.max_missing_days}_bars",
                        }
                    )
                    warnings.warn(
                        f"{dt.date()}: Liquidated delisted/missing position(s) {liq_assets} "
                        f"to cash at last valid price after {self.max_missing_days} missing bars.",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                pre_reb_w = np.zeros(n_assets, dtype=np.float64)

            rebalanced_today = False
            nav_pre_reb = (
                max(1e-12, nav * (1.0 + gross_r - fin_drag - day_rebalance_cost))
                if active
                else nav
            )
            peak_nav = max(peak_nav, nav_pre_reb)

            # 3. Execute any due lagged rebalance order
            if pending_order is not None and t_idx >= pending_order[0]:
                _exec_i, lag_target_w, _dec_dt, lag_mult, lag_forced = pending_order
                pending_order = None
                feats_exec = self._extract_features_slice(working_data, dt)
                current_post_rebalance_w, trade_cost = _execute_trade(
                    t_idx,
                    dt,
                    lag_target_w,
                    pre_reb_w,
                    nav_pre_reb,
                    lag_mult,
                    lag_forced,
                    was_active,
                    working_data.prices.iloc[t_idx],
                    feats_exec,
                )
                day_rebalance_cost += trade_cost
                current_target_w = lag_target_w.copy()
                active = True
                rebalanced_today = True
                pre_reb_w = current_post_rebalance_w.copy()

            # 4. Check if dt is a scheduled rebalance decision date
            if dt in split_windows:
                data_window = split_windows[dt]
                if stateful_pipe is not None:
                    fold_pipe = stateful_pipe.clone()
                    data_window = fold_pipe.fit_transform(data_window)

                active_window, eligible_assets = self._filter_eligible_window(
                    data_window, assets, dt, data_warnings
                )

                current_w_series = (
                    pd.Series(pre_reb_w, index=assets) if active else None
                )
                pre_reb_w_series = pd.Series(pre_reb_w, index=assets)
                shares_series: pd.Series | None = None
                if len(data_window.prices) > 0:
                    latest_px = (
                        data_window.prices.iloc[-1]
                        .reindex(assets)
                        .to_numpy(dtype=np.float64)
                    )
                    valid_px = np.isfinite(latest_px) & (latest_px > 0.0)
                    if np.any(valid_px):
                        shares_vals = np.where(
                            valid_px,
                            (pre_reb_w * nav_pre_reb)
                            / np.where(valid_px, latest_px, 1.0),
                            0.0,
                        )
                        shares_series = pd.Series(shares_vals, index=assets)
                cash_pre_reb = (
                    float(nav_pre_reb * (1.0 - float(np.sum(pre_reb_w))))
                    if active
                    else float(nav_pre_reb)
                )
                lots_snap: tuple[Any, ...] = ()
                wash_locked: frozenset[str] = frozenset()
                if active_ledger is not None:
                    lots_snap = active_ledger.snapshot()
                    wash_locked = frozenset(
                        a for a in assets if active_ledger.is_wash_sale_locked(a, dt)
                    )
                    if lots_snap:
                        shares_series = pd.Series(
                            {a: active_ledger.total_shares(a) for a in assets},
                            dtype=np.float64,
                        )
                portfolio_state = PortfolioState(
                    as_of=dt,
                    nav=nav_pre_reb,
                    cash=cash_pre_reb,
                    weights=pre_reb_w_series,
                    shares=shares_series,
                    lots=lots_snap,
                    wash_sale_locked=wash_locked,
                )

                if active_window is None or not eligible_assets:
                    if eff_failure_policy == "raise":
                        raise OptimizationFailedError(
                            f"No eligible assets available for optimization on {dt.date()}.",
                            status="NO_ELIGIBLE_ASSETS",
                            allocator_name=self.pipeline.allocator.__class__.__name__,
                            as_of=dt,
                        )
                    weights = pd.Series(0.0, index=assets, dtype=np.float64)
                    solver_failures.append(
                        {
                            "date": dt,
                            "status": "NO_ELIGIBLE_ASSETS",
                            "policy": eff_failure_policy,
                        }
                    )
                else:
                    has_policy_attr = hasattr(self.pipeline, "on_solver_failure")
                    prev_policy: SolverFailurePolicy | None = (
                        self.pipeline.on_solver_failure if has_policy_attr else None
                    )
                    if has_policy_attr:
                        self.pipeline.on_solver_failure = eff_failure_policy
                    try:
                        sub_curr = (
                            current_w_series.reindex(eligible_assets).fillna(0.0)
                            if current_w_series is not None
                            else None
                        )
                        sub_state = (
                            portfolio_state
                            if len(eligible_assets) == len(assets)
                            else PortfolioState(
                                as_of=dt,
                                nav=nav_pre_reb,
                                cash=cash_pre_reb,
                                weights=pre_reb_w_series.reindex(
                                    eligible_assets
                                ).fillna(0.0),
                                shares=(
                                    shares_series.reindex(eligible_assets).fillna(0.0)
                                    if shares_series is not None
                                    else None
                                ),
                                lots=lots_snap,
                                wash_sale_locked=wash_locked,
                            )
                        )
                        raw_w = self.pipeline.generate_weights(
                            active_window,
                            current_weights=sub_curr,
                            portfolio_state=sub_state,
                        ).copy()
                    finally:
                        if has_policy_attr and prev_policy is not None:
                            self.pipeline.on_solver_failure = prev_policy

                    last_res = getattr(self.pipeline, "last_result", None)
                    if last_res is not None and last_res.is_failed:
                        solver_failures.append(
                            {
                                "date": dt,
                                "status": last_res.status,
                                "policy": eff_failure_policy,
                            }
                        )
                    weights = raw_w.reindex(assets, fill_value=0.0)

                if self.max_gross_leverage is not None:
                    gross_lev = float(weights.abs().sum())
                    if gross_lev > self.max_gross_leverage and gross_lev > 1e-12:
                        scale_lev = float(self.max_gross_leverage / gross_lev)
                        weights = pd.Series(
                            weights.to_numpy(dtype=np.float64) * scale_lev,
                            index=weights.index,
                        )

                reb_cost_mult = 1.0
                hook_forced_reb = False
                if self.risk_hooks:
                    reb_feats = self._extract_features_slice(data_window, dt)
                    for hook in self.risk_hooks:
                        action = hook.evaluate(
                            weights,
                            portfolio_state=portfolio_state,
                            peak_nav=peak_nav,
                            features_slice=reb_feats,
                        )
                        if action.triggered:
                            weights = action.adjusted_weights.reindex(
                                assets, fill_value=0.0
                            )
                            reb_cost_mult = max(
                                reb_cost_mult, float(action.cost_multiplier)
                            )
                            hook_forced_reb = True
                            risk_events.append(
                                {
                                    "date": dt,
                                    "phase": "rebalance",
                                    "hook": hook.__class__.__name__,
                                    "reason": action.reason,
                                    "cost_multiplier": float(action.cost_multiplier),
                                    "metadata": dict(action.metadata),
                                }
                            )

                weights.name = dt
                weights_history.append(weights)
                target_w = np.asarray(
                    weights.to_numpy(dtype=np.float64), dtype=np.float64
                )

                if self.execution_lag == 0:
                    current_target_w = target_w.copy()
                    feats_slice = self._extract_features_slice(data_window, dt)
                    px_row = (
                        data_window.prices.iloc[-1]
                        if len(data_window.prices) > 0
                        else pd.Series(dtype=np.float64)
                    )
                    current_post_rebalance_w, trade_cost = _execute_trade(
                        t_idx,
                        dt,
                        target_w,
                        pre_reb_w,
                        nav_pre_reb,
                        reb_cost_mult,
                        hook_forced_reb,
                        active,
                        px_row,
                        feats_slice,
                    )
                    day_rebalance_cost += trade_cost
                    active = True
                else:
                    pending_order = (
                        t_idx + self.execution_lag,
                        target_w,
                        dt,
                        reb_cost_mult,
                        hook_forced_reb,
                    )
            elif active and not rebalanced_today:
                if self.risk_hooks:
                    nav_eod = max(
                        1e-12, nav * (1.0 + gross_r - fin_drag - day_rebalance_cost)
                    )
                    peak_nav = max(peak_nav, nav_eod)
                    hook_w = pd.Series(pre_reb_w, index=assets)
                    eod_lots = (
                        active_ledger.snapshot() if active_ledger is not None else ()
                    )
                    eod_wash = (
                        frozenset(
                            a
                            for a in assets
                            if active_ledger.is_wash_sale_locked(a, dt)
                        )
                        if active_ledger is not None
                        else frozenset()
                    )
                    eod_state = PortfolioState(
                        as_of=dt,
                        nav=nav_eod,
                        cash=float(nav_eod * (1.0 - float(np.sum(pre_reb_w)))),
                        weights=hook_w,
                        lots=eod_lots,
                        wash_sale_locked=eod_wash,
                    )
                    eod_feats = self._extract_features_slice(working_data, dt)
                    eod_mult = 1.0
                    triggered_eod = False
                    for hook in self.risk_hooks:
                        action = hook.evaluate(
                            hook_w,
                            portfolio_state=eod_state,
                            peak_nav=peak_nav,
                            features_slice=eod_feats,
                        )
                        if action.triggered:
                            hook_w = action.adjusted_weights.reindex(
                                assets, fill_value=0.0
                            )
                            eod_mult = max(eod_mult, float(action.cost_multiplier))
                            triggered_eod = True
                            risk_events.append(
                                {
                                    "date": dt,
                                    "phase": "intramonth",
                                    "hook": hook.__class__.__name__,
                                    "reason": action.reason,
                                    "cost_multiplier": float(action.cost_multiplier),
                                    "metadata": dict(action.metadata),
                                }
                            )
                    if triggered_eod:
                        adj_w = hook_w.to_numpy(dtype=np.float64)
                        l1_trade = float(np.sum(np.abs(adj_w - pre_reb_w)))
                        if l1_trade > 1e-12:
                            px_eod = (
                                working_data.prices.iloc[t_idx]
                                if t_idx < len(working_data.prices)
                                else pd.Series(dtype=np.float64)
                            )
                            current_post_rebalance_w, eod_cost = _execute_trade(
                                t_idx,
                                dt,
                                adj_w,
                                pre_reb_w,
                                nav_eod,
                                eod_mult,
                                True,
                                True,
                                px_eod,
                                eod_feats,
                            )
                            day_rebalance_cost += eod_cost
                        else:
                            current_post_rebalance_w = adj_w.copy()
                    else:
                        current_post_rebalance_w = pre_reb_w.copy()
                else:
                    current_post_rebalance_w = pre_reb_w.copy()

            if was_active:
                nav = max(1e-12, nav * (1.0 + gross_r - fin_drag - day_rebalance_cost))
            elif active and day_rebalance_cost != 0.0:
                nav = max(1e-12, nav * (1.0 - day_rebalance_cost))
            peak_nav = max(peak_nav, nav)

        df_rebalance_targets = pd.DataFrame(weights_history).reindex(
            columns=data.prices.columns, fill_value=0.0
        )
        # Target weights reflect the latest decided target on each date (no 1-day shift)
        df_target_daily = df_rebalance_targets.reindex(data.prices.index).ffill()

        df_weights_daily = pd.DataFrame(
            held_weights_arr, index=all_dates, columns=assets
        )
        turnover_series = pd.Series(turnover_arr, index=all_dates, name="Turnover")
        costs_series = pd.Series(costs_arr, index=all_dates, name="Costs")
        cost_breakdown_df = pd.DataFrame(
            {
                "spread_cost": spread_costs_arr,
                "impact_cost": impact_costs_arr,
                "borrow_cost": borrow_costs_arr,
                "short_rebate": short_rebates_arr,
                "margin_interest": margin_interest_arr,
                "net_financing_cost": financing_drag_arr,
                "tax_cost": tax_costs_arr,
                "total_cost": costs_arr,
            },
            index=all_dates,
        )

        net_returns_arr = gross_port_ret_arr - costs_arr
        portfolio_returns = pd.Series(net_returns_arr, index=all_dates).dropna()

        gross_returns_series = (
            pd.Series(gross_port_ret_arr, index=all_dates)
            .reindex(portfolio_returns.index)
            .dropna()
        )
        paper_returns_series = (
            pd.Series(paper_port_ret_arr, index=all_dates)
            .reindex(portfolio_returns.index)
            .dropna()
        )

        strat_name = self.pipeline.allocator.__class__.__name__
        tracker = BacktestTracker.instance()
        dataset_id = BacktestTracker.dataset_fingerprint(data)
        config_key = BacktestTracker.config_fingerprint(self.pipeline, self)
        if self.track_trial:
            tracker.record(
                strategy_name=strat_name,
                returns=portfolio_returns,
                risk_free_rate=data.risk_free_rate,
                ann_factor=eff_ann_factor,
                dataset_id=dataset_id,
                config_key=config_key,
            )

        scoped_n = tracker.n_trials_for(dataset_id)
        scoped_sharpes = tracker.trial_sharpes_for(dataset_id)
        tear_sheet = MetricsTearSheet.generate(
            portfolio_returns,
            risk_free_rate=data.risk_free_rate,
            weights=df_weights_daily.reindex(portfolio_returns.index),
            turnover=turnover_series.reindex(portfolio_returns.index),
            benchmark_returns=self.benchmark_returns,
            n_trials=max(scoped_n, 1),
            trial_sharpes=scoped_sharpes if scoped_n >= 2 else None,
            ann_factor=eff_ann_factor,
        )

        metadata_out: dict[str, Any] = {
            "ann_factor": eff_ann_factor,
            "execution_lag": self.execution_lag,
            "dataset_id": dataset_id,
            "config_key": config_key,
            "data_warnings": data_warnings,
            "delisting_events": delisting_events,
            "solver_failures": solver_failures,
            "financing_breakdown": {
                "initial_nav": float(self.initial_nav),
                "terminal_nav": float(nav),
                "total_borrow_cost": float(np.sum(borrow_costs_arr)),
                "total_short_rebate": float(np.sum(short_rebates_arr)),
                "total_margin_interest": float(np.sum(margin_interest_arr)),
                "total_financing_drag": float(np.sum(financing_drag_arr)),
            },
            "risk_events": risk_events,
        }
        if active_ledger is not None:
            tax_aligned = (
                pd.Series(tax_costs_arr, index=all_dates)
                .reindex(portfolio_returns.index)
                .fillna(0.0)
            )
            if self.deduct_taxes_from_returns:
                after_tax_ret = portfolio_returns
                pre_tax_ret = portfolio_returns + tax_aligned
            else:
                pre_tax_ret = portfolio_returns
                after_tax_ret = portfolio_returns - tax_aligned
            pre_tax_cum = float(
                np.prod(1.0 + pre_tax_ret.to_numpy(dtype=np.float64)) - 1.0
            )
            after_tax_cum = float(
                np.prod(1.0 + after_tax_ret.to_numpy(dtype=np.float64)) - 1.0
            )
            final_px = (
                working_data.prices.iloc[-1].reindex(assets).dropna()
                if not working_data.prices.empty
                else pd.Series(dtype=np.float64)
            )
            final_unreal = (
                active_ledger.unrealized_pnl(final_px)
                if not final_px.empty
                else pd.Series(dtype=np.float64)
            )
            metadata_out["tax_summary"] = {
                "total_realized_short_term_gain": float(tot_st_gain),
                "total_realized_long_term_gain": float(tot_lt_gain),
                "total_realized_gain": float(tot_st_gain + tot_lt_gain),
                "total_wash_sale_disallowed_loss": float(tot_wash_disallowed),
                "total_net_tax_impact": float(tot_net_tax_dollars),
                "total_tax_drag": float(np.sum(tax_costs_arr)),
                "pre_tax_cumulative_return": pre_tax_cum,
                "after_tax_cumulative_return": after_tax_cum,
                "tax_alpha": float(after_tax_cum - pre_tax_cum),
                "terminal_lots_count": len(active_ledger.lots),
                "final_unrealized_pnl": float(final_unreal.sum()),
            }

        return BacktestResult(
            name=strat_name,
            returns=portfolio_returns,
            weights=df_weights_daily,
            tear_sheet=tear_sheet,
            target_weights=df_target_daily,
            turnover=turnover_series,
            costs=costs_series,
            gross_returns=gross_returns_series,
            paper_returns=paper_returns_series,
            cost_breakdown=cost_breakdown_df,
            metadata=metadata_out,
        )
