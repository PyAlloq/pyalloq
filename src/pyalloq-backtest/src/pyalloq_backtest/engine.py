from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.financing import BaseFinancingModel
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_core.results import BacktestResult
from pyalloq_core.state import PortfolioState, TaxLotLedger
from pyalloq_core.utils import resolve_annualization_factor

from pyalloq_backtest.benchmark import BacktestTracker
from pyalloq_backtest.costs import BaseCostModel, CostData, FlatBpsCostModel
from pyalloq_backtest.metrics import MetricsTearSheet
from pyalloq_backtest.risk import BaseRiskHook
from pyalloq_backtest.splitters import BaseWindowSplitter, RollingWindowSplitter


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
    ) -> None:
        nav_val = float(initial_nav)
        if not np.isfinite(nav_val) or nav_val <= 0.0:
            raise ValueError("initial_nav must be finite and strictly positive.")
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
        if not data.features:
            return None
        daily_feats: dict[str, CostData] = {}
        for k, v in data.features.items():
            if date in v.index:
                daily_feats[k] = v.loc[date]
        return daily_feats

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

        asset_returns = working_data.prices.pct_change().dropna()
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
            )

        all_dates = data.prices.index
        assets = list(data.prices.columns)
        n_dates = len(all_dates)
        n_assets = len(assets)

        # Per-period risk-free rate for uninvested cash balance
        if isinstance(data.risk_free_rate, pd.Series):
            rf_daily = (
                data.risk_free_rate.reindex(all_dates).ffill().fillna(0.0).to_numpy()
                / eff_ann_factor
            )
        else:
            rf_daily = np.full(n_dates, float(data.risk_free_rate) / eff_ann_factor)

        rets_aligned = data.prices.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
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

        def _apply_tax_rebalance(
            t_idx_step: int,
            dt_step: pd.Timestamp,
            post_w: np.ndarray,
            nav_basis: float,
            px_row: pd.Series,
        ) -> float:
            nonlocal \
                tot_st_gain, \
                tot_lt_gain, \
                tot_wash_disallowed, \
                tot_net_tax_dollars, \
                loss_carryforward_pool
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
            tax_costs_arr[t_idx_step] += tax_drag_frac
            if self.deduct_taxes_from_returns:
                costs_arr[t_idx_step] += tax_drag_frac
                return tax_drag_frac
            return 0.0

        for t_idx, raw_dt in enumerate(all_dates):
            dt = pd.Timestamp(raw_dt)
            gross_r = 0.0
            fin_drag = 0.0
            if active:
                # 1. Hold `current_post_rebalance_w` entering day t_idx
                held_w = current_post_rebalance_w.copy()
                held_weights_arr[t_idx] = held_w

                asset_r = rets_aligned[t_idx]
                cash_w = max(0.0, 1.0 - float(np.sum(held_w)))
                short_exposure = float(np.sum(np.maximum(0.0, -held_w)))
                if self.financing_model is not None:
                    held_w_series = pd.Series(held_w, index=assets)
                    fin_feats = self._extract_features_slice(working_data, dt)
                    entering_state = PortfolioState(
                        as_of=dt,
                        nav=nav,
                        cash=float(nav * (1.0 - float(np.sum(held_w)))),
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
                    margin_interest = 0.0
                    fin_drag = borrow_cost

                gross_r = float(np.dot(held_w, asset_r)) + cash_w * float(
                    rf_daily[t_idx]
                )
                gross_port_ret_arr[t_idx] = gross_r

                paper_cash_w = max(0.0, 1.0 - float(np.sum(current_target_w)))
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
            else:
                pre_reb_w = np.zeros(n_assets, dtype=np.float64)

            day_rebalance_cost = 0.0
            was_active = active

            # 3. Check if dt is a scheduled rebalance date
            if dt in split_windows:
                data_window = split_windows[dt]
                if stateful_pipe is not None:
                    fold_pipe = stateful_pipe.clone()
                    data_window = fold_pipe.fit_transform(data_window)
                current_w_series = (
                    pd.Series(pre_reb_w, index=assets) if active else None
                )
                nav_pre_reb = (
                    max(1e-12, nav * (1.0 + gross_r - fin_drag)) if active else nav
                )
                peak_nav = max(peak_nav, nav_pre_reb)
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
                weights = self.pipeline.generate_weights(
                    data_window,
                    current_weights=current_w_series,
                    portfolio_state=portfolio_state,
                ).copy()
                weights = weights.reindex(assets, fill_value=0.0)
                if self.max_gross_leverage is not None:
                    gross_lev = float(weights.abs().sum())
                    if gross_lev > self.max_gross_leverage and gross_lev > 1e-12:
                        weights = weights * (self.max_gross_leverage / gross_lev)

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

                target_w = weights.to_numpy(dtype=np.float64)
                current_target_w = target_w.copy()
                delta_w = target_w - pre_reb_w
                l1_drift = float(np.sum(np.abs(delta_w)))

                should_rebalance = (
                    (not active)
                    or hook_forced_reb
                    or (self.rebalance_threshold is None)
                    or (l1_drift >= self.rebalance_threshold)
                )

                if should_rebalance:
                    delta_series = pd.Series(delta_w, index=assets)
                    feats_slice = self._extract_features_slice(data_window, dt)
                    step_costs = self.cost_model.calculate_costs(
                        delta_series, features_slice=feats_slice
                    )
                    spread_part, impact_part = self.cost_model.decompose_costs(
                        delta_series, features_slice=feats_slice
                    )
                    cost_val = float(pd.Series(step_costs).sum()) * reb_cost_mult
                    spread_val = float(pd.Series(spread_part).sum()) * reb_cost_mult
                    impact_val = float(pd.Series(impact_part).sum()) * reb_cost_mult
                    turnover_arr[t_idx] = l1_drift
                    spread_costs_arr[t_idx] += spread_val
                    impact_costs_arr[t_idx] += impact_val
                    costs_arr[t_idx] += cost_val
                    day_rebalance_cost = cost_val
                    if active_ledger is not None and len(data_window.prices) > 0:
                        nav_after_tc = max(1e-12, nav_pre_reb * (1.0 - cost_val))
                        day_rebalance_cost += _apply_tax_rebalance(
                            t_idx,
                            dt,
                            target_w,
                            nav_after_tc,
                            data_window.prices.iloc[-1],
                        )
                    current_post_rebalance_w = target_w.copy()
                    active = True
                else:
                    current_post_rebalance_w = pre_reb_w.copy()
            elif active:
                if self.risk_hooks:
                    nav_eod = max(1e-12, nav * (1.0 + gross_r - fin_drag))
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
                        delta_w = adj_w - pre_reb_w
                        l1_trade = float(np.sum(np.abs(delta_w)))
                        if l1_trade > 1e-12:
                            delta_series = pd.Series(delta_w, index=assets)
                            step_costs = self.cost_model.calculate_costs(
                                delta_series, features_slice=eod_feats
                            )
                            spread_part, impact_part = self.cost_model.decompose_costs(
                                delta_series, features_slice=eod_feats
                            )
                            cost_val = float(pd.Series(step_costs).sum()) * eod_mult
                            spread_val = float(pd.Series(spread_part).sum()) * eod_mult
                            impact_val = float(pd.Series(impact_part).sum()) * eod_mult
                            turnover_arr[t_idx] += l1_trade
                            spread_costs_arr[t_idx] += spread_val
                            impact_costs_arr[t_idx] += impact_val
                            costs_arr[t_idx] += cost_val
                            day_rebalance_cost += cost_val
                            if active_ledger is not None and t_idx < len(
                                working_data.prices
                            ):
                                day_rebalance_cost += _apply_tax_rebalance(
                                    t_idx,
                                    dt,
                                    adj_w,
                                    max(1e-12, nav_eod * (1.0 - cost_val)),
                                    working_data.prices.iloc[t_idx],
                                )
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
        df_target_daily = (
            df_rebalance_targets.reindex(data.prices.index).ffill().shift(1)
        )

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
        portfolio_returns = pd.Series(net_returns_arr, index=all_dates).reindex(
            asset_returns.index
        )
        portfolio_returns = portfolio_returns.dropna()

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
        if self.track_trial:
            tracker.record(
                strategy_name=strat_name,
                returns=portfolio_returns,
                risk_free_rate=data.risk_free_rate,
                ann_factor=eff_ann_factor,
            )

        tear_sheet = MetricsTearSheet.generate(
            portfolio_returns,
            risk_free_rate=data.risk_free_rate,
            weights=df_weights_daily.reindex(portfolio_returns.index),
            turnover=turnover_series.reindex(portfolio_returns.index),
            benchmark_returns=self.benchmark_returns,
            n_trials=max(tracker.n_trials, 1),
            trial_sharpes=tracker.trial_sharpes if tracker.n_trials >= 2 else None,
            ann_factor=eff_ann_factor,
        )

        metadata_out: dict[str, Any] = {
            "ann_factor": eff_ann_factor,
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
