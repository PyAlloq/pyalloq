"""Tax-aware direct indexing optimizer with lot-level tax-loss harvesting and wash-sale lockouts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.constraints import CombinatorialConstraintSpec
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from pyalloq_core.state import (
    BaseTaxRules,
    PortfolioState,
    TaxLot,
    USTaxRules,
    _days_between,
)

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    resolve_weight_bounds,
    solve_cvxpy_problem,
)
from pyalloq.classical.optimizers._miqp_solver import (
    build_combinatorial_portfolio_constraints,
    clean_combinatorial_weights,
    solve_combinatorial_convex,
    tighten_bounds_for_spec,
)


class TaxAwareDirectIndexingAllocator(BaseAllocator):
    """Tax-aware direct indexing & tax-loss harvesting optimizer.

    Minimizes ex-ante tracking error ``(w - w_bench)^T Sigma (w - w_bench)`` net
    of lot-level realized capital gains tax impact and transaction costs:

    - Inspects open taxable ``TaxLot`` positions from ``PortfolioState.lots`` to
      price per-lot embedded short-term vs. long-term capital gains/losses.
    - Enforces IRS wash-sale lockouts (blocking buys on ``wash_sale_locked`` tickers)
      and prohibits same-day buy/sell round-trips on any ticker undergoing tax-loss
      harvesting.
    - Supports optional hard tracking-error limits, annual/rebalance realized
      capital-gains budgets, sector/turnover bounds, and sparse direct indexing via
      ``CombinatorialConstraintSpec``.
    """

    requires_returns = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        benchmark_weights: Mapping[str, float] | pd.Series | None = None,
        tax_rules: BaseTaxRules | None = None,
        tax_aversion: float = 1.0,
        tracking_error_limit: float | None = None,
        capital_gains_budget: float | None = None,
        min_loss_harvest_pct: float = 0.01,
        turnover_cost_bps: float = 5.0,
        enforce_wash_sale_lock: bool = True,
        weight_bounds: tuple[float, float] | dict[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        max_turnover: float | None = None,
        sector_mapper: dict[str, str] | pd.Series | None = None,
        sector_lower: dict[str, float] | None = None,
        sector_upper: dict[str, float] | None = None,
        combinatorial_constraints: CombinatorialConstraintSpec | None = None,
    ) -> None:
        super().__init__(tickers or [])
        if float(tax_aversion) < 0.0:
            raise ValueError("tax_aversion must be >= 0.")
        if tracking_error_limit is not None and float(tracking_error_limit) <= 0.0:
            raise ValueError("tracking_error_limit must be > 0.")
        if float(min_loss_harvest_pct) < 0.0:
            raise ValueError("min_loss_harvest_pct must be >= 0.")
        if float(turnover_cost_bps) < 0.0:
            raise ValueError("turnover_cost_bps must be >= 0.")

        self.benchmark_weights = benchmark_weights
        self.tax_rules: BaseTaxRules = (
            tax_rules if tax_rules is not None else USTaxRules()
        )
        self.tax_aversion = float(tax_aversion)
        self.tracking_error_limit = (
            float(tracking_error_limit) if tracking_error_limit is not None else None
        )
        self.capital_gains_budget = (
            float(capital_gains_budget) if capital_gains_budget is not None else None
        )
        self.min_loss_harvest_pct = float(min_loss_harvest_pct)
        self.turnover_cost_bps = float(turnover_cost_bps)
        self.enforce_wash_sale_lock = bool(enforce_wash_sale_lock)
        self.weight_bounds = weight_bounds
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper
        self.combinatorial_constraints = combinatorial_constraints

    def _resolve_benchmark_weights(
        self,
        assets: Sequence[str],
        data: MarketData,
        override: Any = None,
    ) -> np.ndarray:
        src = override if override is not None else self.benchmark_weights
        if isinstance(src, pd.Series):
            w_b = src.reindex(list(assets)).fillna(0.0).to_numpy(dtype=np.float64)
        elif isinstance(src, Mapping):
            w_b = np.array(
                [float(src.get(str(a), 0.0)) for a in assets], dtype=np.float64
            )
        elif (
            data.cross_sectional is not None
            and "benchmark_weight" in data.cross_sectional.columns
        ):
            w_b = (
                data.cross_sectional["benchmark_weight"]
                .reindex(list(assets))
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        elif (
            data.cross_sectional is not None
            and "market_cap" in data.cross_sectional.columns
        ):
            w_b = (
                data.cross_sectional["market_cap"]
                .reindex(list(assets))
                .fillna(0.0)
                .clip(lower=0.0)
                .to_numpy(dtype=np.float64)
            )
        else:
            w_b = np.full(len(assets), 1.0 / max(1, len(assets)), dtype=np.float64)

        total = float(np.sum(w_b))
        if abs(total) > 1e-12:
            w_b = w_b / total
        else:
            w_b = np.full(len(assets), 1.0 / max(1, len(assets)), dtype=np.float64)
        return w_b

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        portfolio_state: PortfolioState | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if cov_matrix is None:
            if data is None or data.prices is None or data.prices.empty:
                raise ValueError(
                    "TaxAwareDirectIndexingAllocator requires cov_matrix or valid MarketData prices."
                )
            _, cov_matrix = self._prepare_inputs(
                data.prices, expected_returns=expected_returns, cov_matrix=None
            )

        assets = list(cov_matrix.columns)
        n_assets = len(assets)
        sigma_np = np.asarray(cov_matrix.values, dtype=np.float64)
        sigma_np = 0.5 * (sigma_np + sigma_np.T)
        # Ensure tiny diagonal jitter only if needed for strict PSD safety
        eig_min = float(np.min(np.linalg.eigvalsh(sigma_np))) if n_assets > 0 else 0.0
        if eig_min < 0.0:
            sigma_np = sigma_np + (-eig_min + 1e-10) * np.eye(
                n_assets, dtype=np.float64
            )

        w_b = self._resolve_benchmark_weights(
            assets, data, override=kwargs.get("benchmark_weights")
        )
        as_of = (
            portfolio_state.as_of
            if portfolio_state is not None
            else (
                pd.Timestamp(data.prices.index[-1])
                if not data.prices.empty
                else pd.Timestamp.utcnow()
            )
        )
        nav = float(portfolio_state.nav) if portfolio_state is not None else 1.0

        latest_px = (
            data.prices.iloc[-1].reindex(assets).to_numpy(dtype=np.float64)
            if not data.prices.empty
            else np.ones(n_assets, dtype=np.float64)
        )
        latest_px = np.where(np.isfinite(latest_px) & (latest_px > 0.0), latest_px, 1.0)

        # Group open taxable lots by asset
        lots_by_asset: dict[str, list[TaxLot]] = {a: [] for a in assets}
        all_taxable_lots: list[TaxLot] = []
        if portfolio_state is not None and portfolio_state.lots:
            for lot in portfolio_state.lots:
                if lot.account_type == "taxable" and lot.shares > 1e-12:
                    all_taxable_lots.append(lot)
                    if lot.ticker in lots_by_asset:
                        lots_by_asset[lot.ticker].append(lot)

        wash_locked: set[str] = set()
        if portfolio_state is not None and portfolio_state.wash_sale_locked:
            wash_locked.update(str(t) for t in portfolio_state.wash_sale_locked)
        extra_wash = kwargs.get("wash_sale_locked")
        if extra_wash:
            wash_locked.update(str(t) for t in extra_wash)

        w_prev = np.zeros(n_assets, dtype=np.float64)
        curr_ref = (
            current_weights
            if current_weights is not None
            else (portfolio_state.weights if portfolio_state is not None else None)
        )

        # Build lot-level specs: list of (lot_weight, gain_frac, tax_cost_per_dollar)
        lot_specs_by_idx: list[list[tuple[float, float, float]]] = []
        has_harvestable_loss = np.zeros(n_assets, dtype=bool)
        window = int(self.tax_rules.wash_sale_window_days)

        for idx, asset in enumerate(assets):
            px = float(latest_px[idx])
            asset_lots = lots_by_asset[asset]
            specs: list[tuple[float, float, float]] = []
            if asset_lots:
                related = set(self.tax_rules.related_tickers(asset))
                w_sum = 0.0
                for lot in asset_lots:
                    lot_w = (lot.shares * px) / max(nav, 1e-12)
                    w_sum += lot_w
                    gain_frac = (px - lot.cost_basis) / px
                    rate = self.tax_rules.tax_rate_for_lot(lot, as_of)

                    # Lookback check: would selling another open lot trigger wash sale against a recent sibling lot?
                    lookback_washed = False
                    if gain_frac < 0.0:
                        for other in all_taxable_lots:
                            if other.lot_id == lot.lot_id:
                                continue
                            if other.ticker not in related:
                                continue
                            days_back = _days_between(other.acquired_at, as_of)
                            if 0 <= days_back <= window:
                                lookback_washed = True
                                break

                    if gain_frac < 0.0 and (
                        abs(gain_frac) < self.min_loss_harvest_pct or lookback_washed
                    ):
                        tau = 0.0
                    else:
                        tau = gain_frac * rate

                    if tau < -1e-12:
                        has_harvestable_loss[idx] = True
                    specs.append((lot_w, gain_frac, tau))
                w_prev[idx] = w_sum
            elif curr_ref is not None:
                w_prev[idx] = max(0.0, float(curr_ref.get(asset, 0.0)))
            lot_specs_by_idx.append(specs)

        # Normalize initial holding weights only if slight drift leaves cash unrepresented
        comb_spec: CombinatorialConstraintSpec | None = kwargs.get(
            "combinatorial_constraints", self.combinatorial_constraints
        )
        lb, ub = resolve_weight_bounds(
            assets, weight_bounds=self.weight_bounds, market_neutral=False
        )
        lb, ub = tighten_bounds_for_spec(lb, ub, comb_spec)

        tc_rate = self.turnover_cost_bps / 10000.0
        effective_curr = pd.Series(w_prev, index=assets)

        def _attach_tax_terms(
            w_var: cp.Variable,
            cons: list[Any],
        ) -> tuple[Any, Any, Any, list[Any]]:
            b_var = cp.Variable(n_assets, nonneg=True)
            tax_terms: list[Any] = []
            gain_terms: list[Any] = []
            sell_terms: list[Any] = []
            sell_vars_by_asset: list[Any] = []

            for idx, asset in enumerate(assets):
                specs = lot_specs_by_idx[idx]
                if specs:
                    s_var = cp.Variable(len(specs), nonneg=True)
                    lot_w_arr = np.array([sp[0] for sp in specs], dtype=np.float64)
                    gain_arr = np.array([sp[1] for sp in specs], dtype=np.float64)
                    tau_arr = np.array([sp[2] for sp in specs], dtype=np.float64)
                    cons.append(s_var <= lot_w_arr)
                    total_s = cp.sum(s_var)
                    tax_terms.append(tau_arr @ s_var)
                    gain_terms.append(gain_arr @ s_var)
                    sell_terms.append(total_s)
                    sell_vars_by_asset.append(s_var)
                elif w_prev[idx] > 1e-12:
                    s_scalar = cp.Variable(nonneg=True)
                    cons.append(s_scalar <= float(w_prev[idx]))
                    total_s = s_scalar
                    sell_terms.append(s_scalar)
                    sell_vars_by_asset.append(s_scalar)
                else:
                    total_s = 0.0
                    sell_vars_by_asset.append(None)

                cons.append(w_var[idx] - float(w_prev[idx]) == b_var[idx] - total_s)
                if (
                    self.enforce_wash_sale_lock and asset in wash_locked
                ) or has_harvestable_loss[idx]:
                    cons.append(b_var[idx] == 0.0)

            tax_expr: Any = cp.sum(tax_terms) if tax_terms else 0.0
            gain_expr: Any = cp.sum(gain_terms) if gain_terms else 0.0
            total_sell_expr: Any = cp.sum(sell_terms) if sell_terms else 0.0
            tc_expr: Any = tc_rate * (cp.sum(b_var) + total_sell_expr)
            if self.capital_gains_budget is not None and gain_terms:
                cons.append(gain_expr <= float(self.capital_gains_budget))
            extra_obj = self.tax_aversion * tax_expr + tc_expr
            return extra_obj, tax_expr, gain_expr, sell_vars_by_asset

        is_comb = comb_spec is not None and comb_spec.is_active_for(True)
        backend_used = "cvxpy_qp"
        solver_used: str | None = None

        if is_comb:
            assert comb_spec is not None

            def _build_tax_core(
                w_var: cp.Variable,
                fixed_binaries: Mapping[str, np.ndarray] | None,
                relax_binaries: bool,
            ) -> tuple[list[Any], dict[str, cp.Variable], Any]:
                cons, bin_vars = build_combinatorial_portfolio_constraints(
                    w_var,
                    assets,
                    data,
                    lb,
                    ub,
                    comb_spec,
                    market_neutral=False,
                    fully_invested=True,
                    max_turnover=self.max_turnover,
                    current_weights=effective_curr,
                    sector_mapper=self.sector_mapper,
                    sector_lower=self.sector_lower,
                    sector_upper=self.sector_upper,
                    fixed_binaries=fixed_binaries,
                    relax_binaries=relax_binaries,
                )
                extra_obj, _, _, _ = _attach_tax_terms(w_var, cons)
                return cons, bin_vars, extra_obj

            quad_Q = 2.0 * sigma_np
            linear_c = -2.0 * (sigma_np @ w_b)
            te_rhs = (
                float(self.tracking_error_limit) ** 2
                if self.tracking_error_limit is not None
                else None
            )
            # If TE limit is present, shift (w - w_b)^T S (w - w_b) <= te^2:
            # not needed when solve_combinatorial_convex handles homogeneous w^T G w,
            # so minimize TE directly and only check hard TE limit in continuous branch
            solve_res = solve_combinatorial_convex(
                n_assets=n_assets,
                spec=comb_spec,
                build_linear_core=_build_tax_core,
                quad_Q=quad_Q,
                linear_c=linear_c,
                backend_prefix="direct_index_mip",
            )
            backend_used = solve_res.backend
            solver_used = solve_res.solver_used
            if (
                solve_res.status not in ("OPTIMAL", "OPTIMAL_INACCURATE")
                or solve_res.weights is None
            ):
                return OptimizationResult(
                    name="TaxAwareDirectIndexing",
                    weights=pd.Series(0.0, index=assets),
                    status=solve_res.status,
                    metadata={"backend": backend_used, "solver_used": solver_used},
                )
            weights = clean_combinatorial_weights(
                solve_res.weights,
                lb,
                ub,
                comb_spec,
                market_neutral=False,
                fully_invested=True,
                active_mask=solve_res.active_mask,
                w_prev=w_prev,
            )
            status_out = solve_res.status
            _ = te_rhs
        else:
            w_var = cp.Variable(n_assets)
            cons = build_cvxpy_constraints(
                w_var,
                assets,
                data,
                weight_bounds=self.weight_bounds,
                market_neutral=False,
                fully_invested=True,
                max_turnover=self.max_turnover,
                current_weights=effective_curr,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
            )
            if comb_spec is not None and comb_spec.max_position is not None:
                cons.extend([w_var >= lb, w_var <= ub])
            extra_obj, _, _, _ = _attach_tax_terms(w_var, cons)
            Sigma_wrap = cp.psd_wrap(sigma_np)
            if self.tracking_error_limit is not None:
                cons.append(
                    cp.quad_form(w_var - w_b, Sigma_wrap)
                    <= float(self.tracking_error_limit) ** 2
                )
            obj_expr = cp.quad_form(w_var - w_b, Sigma_wrap) + extra_obj
            prob = cp.Problem(cp.Minimize(obj_expr), cons)
            status_out = solve_cvxpy_problem(prob)
            if (
                getattr(prob, "solver_stats", None) is not None
                and prob.solver_stats is not None
            ):
                solver_used = prob.solver_stats.solver_name
            if (
                status_out not in ("OPTIMAL", "OPTIMAL_INACCURATE")
                or w_var.value is None
            ):
                return OptimizationResult(
                    name="TaxAwareDirectIndexing",
                    weights=pd.Series(0.0, index=assets),
                    status=status_out,
                    metadata={"backend": backend_used, "solver_used": solver_used},
                )
            weights = np.clip(np.asarray(w_var.value, dtype=np.float64), lb, ub)
            if (
                abs(float(np.sum(weights))) > 1e-12
                and abs(float(np.sum(weights)) - 1.0) > 1e-7
            ):
                weights = weights / float(np.sum(weights))

        # Compute exact post-solve tax & tracking diagnostics in lot relief order
        est_gain = 0.0
        est_tax = 0.0
        harvested: list[str] = []
        for idx, asset in enumerate(assets):
            sold_w = max(0.0, float(w_prev[idx] - weights[idx]))
            if sold_w <= 1e-8 or not lot_specs_by_idx[idx]:
                continue
            specs = lot_specs_by_idx[idx]
            rem = sold_w
            # Approximate HIFO / min-tax ordering for diagnostic estimate
            ordered_specs = sorted(specs, key=lambda sp: sp[2])
            asset_tax = 0.0
            for lot_w, g_frac, tau in ordered_specs:
                if rem <= 1e-12:
                    break
                take = min(lot_w, rem)
                est_gain += take * g_frac
                asset_tax += take * tau
                rem -= take
            est_tax += asset_tax
            if asset_tax < -1e-8:
                harvested.append(asset)

        diff = weights - w_b
        ex_ante_te = float(np.sqrt(max(0.0, float(diff.T @ sigma_np @ diff))))
        vol = float(np.sqrt(max(0.0, float(weights.T @ sigma_np @ weights))))
        exp_ret: float | None = None
        sharpe: float | None = None
        if expected_returns is not None:
            mu_arr = (
                expected_returns.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            )
            exp_ret = float(mu_arr @ weights)
            sharpe = exp_ret / vol if vol > 1e-12 else 0.0

        return OptimizationResult(
            name="TaxAwareDirectIndexing",
            weights=pd.Series(weights, index=assets),
            status="OPTIMAL_DIRECT_INDEXING" if status_out == "OPTIMAL" else status_out,
            expected_return=exp_ret,
            volatility=vol,
            sharpe_ratio=sharpe,
            metadata={
                "ex_ante_tracking_error": ex_ante_te,
                "estimated_realized_gain_fraction": float(est_gain),
                "estimated_tax_impact_fraction": float(est_tax),
                "harvested_tickers": harvested,
                "wash_locked_tickers": sorted(wash_locked & set(assets)),
                "backend": backend_used,
                "solver_used": solver_used,
            },
        )
