"""Joint multi-currency asset allocation and FX forward hedging optimizer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.enums import CovariateKey, ObjectiveFunction
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult

from pyalloq.classical.optimizers._constraints import (
    build_cvxpy_constraints,
    resolve_weight_bounds,
    solve_cvxpy_problem,
)

FXReturnMode = Literal["zero", "historical", "custom"]


class CurrencyHedgedAllocator(BaseAllocator):
    """Joint multi-currency asset and FX forward hedge optimizer.

    Simultaneously solves for asset portfolio weights ``w`` and foreign-exchange
    forward hedge notionals ``h`` in base-currency terms using the joint covariance
    ``Cov([r_local, r_fx])``, covered interest parity (CIP) FX carry
    ``fx_rate_diff = r_base - r_foreign``, equity-FX correlations, and forward
    hedging roll costs.

    Supports ``MAX_RETURN`` (mean-variance utility), ``MIN_VOLATILITY``, and
    ``EFFICIENT_RETURN``, seamlessly reducing to single-currency Markowitz when
    no foreign currency exposures or FX spot feeds are present.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        objective: ObjectiveFunction = ObjectiveFunction.MAX_RETURN,
        base_currency: str | None = None,
        currency_map: Mapping[str, str] | pd.Series | None = None,
        fx_spot_key: str = CovariateKey.FX_SPOT.value,
        fx_rate_diff_key: str = CovariateKey.FX_RATE_DIFF.value,
        fx_carry: Mapping[str, float] | pd.Series | None = None,
        fx_return_mode: FXReturnMode = "zero",
        expected_fx_returns: Mapping[str, float] | pd.Series | None = None,
        hedge_ratio_bounds: tuple[float, float] = (0.0, 1.0),
        hedge_cost_bps: float = 2.0,
        risk_aversion: float | None = None,
        target_return: float | None = None,
        l2_gamma: float = 0.0,
        weight_bounds: tuple[float, float] | dict[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        max_leverage: float | None = None,
        max_turnover: float | None = None,
        sector_mapper: dict[str, str] | pd.Series | None = None,
        sector_lower: dict[str, float] | None = None,
        sector_upper: dict[str, float] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        if objective not in (
            ObjectiveFunction.MAX_RETURN,
            ObjectiveFunction.MIN_VOLATILITY,
            ObjectiveFunction.EFFICIENT_RETURN,
        ):
            raise ValueError(
                "CurrencyHedgedAllocator supports MAX_RETURN, MIN_VOLATILITY, and EFFICIENT_RETURN."
            )
        if fx_return_mode not in ("zero", "historical", "custom"):
            raise ValueError(
                "fx_return_mode must be 'zero', 'historical', or 'custom'."
            )
        h_lo, h_hi = float(hedge_ratio_bounds[0]), float(hedge_ratio_bounds[1])
        if not np.isfinite(h_lo) or not np.isfinite(h_hi) or h_lo > h_hi:
            raise ValueError("hedge_ratio_bounds must satisfy low <= high.")
        if float(hedge_cost_bps) < 0.0:
            raise ValueError("hedge_cost_bps must be >= 0.")
        if float(l2_gamma) < 0.0:
            raise ValueError("l2_gamma must be >= 0.")

        self.objective = objective
        self.base_currency = base_currency
        self.currency_map = currency_map
        self.fx_spot_key = str(fx_spot_key)
        self.fx_rate_diff_key = str(fx_rate_diff_key)
        self.fx_carry = fx_carry
        self.fx_return_mode: FXReturnMode = fx_return_mode
        self.expected_fx_returns = expected_fx_returns
        self.hedge_ratio_bounds = (h_lo, h_hi)
        self.hedge_cost_bps = float(hedge_cost_bps)
        self.risk_aversion = float(risk_aversion) if risk_aversion is not None else None
        self.target_return = target_return
        self.l2_gamma = float(l2_gamma)
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def _resolve_asset_currencies(
        self,
        assets: list[str],
        data: MarketData,
        base_ccy: str,
    ) -> list[str]:
        if self.currency_map is not None:
            if isinstance(self.currency_map, pd.Series):
                return [
                    str(self.currency_map.get(a, base_ccy))
                    if pd.notna(self.currency_map.get(a, base_ccy))
                    else base_ccy
                    for a in assets
                ]
            return [str(self.currency_map.get(a, base_ccy)) for a in assets]

        if (
            data.cross_sectional is not None
            and "currency" in data.cross_sectional.columns
        ):
            ser = data.cross_sectional["currency"].reindex(assets)
            return [str(ser[a]) if pd.notna(ser[a]) else base_ccy for a in assets]
        return [base_ccy] * len(assets)

    def _resolve_currency_series_vec(
        self,
        foreign_ccys: list[str],
        explicit: Mapping[str, float] | pd.Series | None,
        data: MarketData,
        feature_key: str,
    ) -> np.ndarray:
        if explicit is not None:
            if isinstance(explicit, pd.Series):
                return (
                    explicit.reindex(foreign_ccys)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
            return np.array(
                [float(explicit.get(c, 0.0)) for c in foreign_ccys], dtype=np.float64
            )
        if data.features and feature_key in data.features:
            df = data.features[feature_key]
            if not df.empty:
                latest = df.iloc[-1].reindex(foreign_ccys).fillna(0.0)
                return latest.to_numpy(dtype=np.float64)
        return np.zeros(len(foreign_ccys), dtype=np.float64)

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if data is None or data.prices is None or data.prices.empty:
            raise ValueError(
                "CurrencyHedgedAllocator requires valid MarketData prices."
            )

        assets = (
            list(cov_matrix.columns)
            if cov_matrix is not None
            else (list(self.tickers) if self.tickers else list(data.prices.columns))
        )
        n_assets = len(assets)
        base_ccy = str(self.base_currency or data.base_currency or "USD")
        asset_ccys = self._resolve_asset_currencies(assets, data, base_ccy)

        fx_df = (
            data.features.get(self.fx_spot_key)
            if data.features and self.fx_spot_key in data.features
            else None
        )
        foreign_ccys = sorted(
            {
                c
                for c in asset_ccys
                if c != base_ccy and (fx_df is None or c in fx_df.columns)
            }
        )
        if fx_df is None:
            foreign_ccys = []

        price_ret_df = data.prices.reindex(columns=assets).pct_change().dropna()
        if price_ret_df.empty:
            raise ValueError(
                "CurrencyHedgedAllocator requires at least 2 price observations."
            )
        ann_factor = float(self._resolve_annualization_factor(price_ret_df))

        n_fx = len(foreign_ccys)
        C = np.zeros((n_fx, n_assets), dtype=np.float64)
        for f_idx, ccy in enumerate(foreign_ccys):
            for a_idx, a_ccy in enumerate(asset_ccys):
                if a_ccy == ccy:
                    C[f_idx, a_idx] = 1.0

        if n_fx > 0 and fx_df is not None:
            fx_ret_df = (
                fx_df.reindex(columns=foreign_ccys)
                .pct_change()
                .reindex(price_ret_df.index)
                .fillna(0.0)
            )
            r_fx = fx_ret_df.to_numpy(dtype=np.float64)
            r_px = price_ret_df.to_numpy(dtype=np.float64)
            if getattr(data, "prices_in_local_currency", False):
                r_loc = r_px
            else:
                # Decompose base-currency returns into local asset return + spot FX return
                denom = np.maximum(1.0 + (r_fx @ C), 1e-6)
                r_loc = ((1.0 + r_px) / denom) - 1.0

            joint_rets = np.hstack([r_loc, r_fx])
            sigma_joint = np.cov(joint_rets, rowvar=False) * ann_factor
            sigma_joint = 0.5 * (sigma_joint + sigma_joint.T)
            eig_min = float(np.min(np.linalg.eigvalsh(sigma_joint)))
            if eig_min < 1e-10:
                sigma_joint = sigma_joint + (1e-8 - eig_min) * np.eye(
                    n_assets + n_fx, dtype=np.float64
                )
            sigma_loc = sigma_joint[:n_assets, :n_assets]
        else:
            r_loc = price_ret_df.to_numpy(dtype=np.float64)
            r_fx = np.zeros((len(r_loc), 0), dtype=np.float64)
            if cov_matrix is not None:
                sigma_loc = np.asarray(
                    cov_matrix.reindex(index=assets, columns=assets).values,
                    dtype=np.float64,
                )
                sigma_loc = 0.5 * (sigma_loc + sigma_loc.T)
            else:
                sigma_loc = np.cov(r_loc, rowvar=False) * ann_factor
                sigma_loc = 0.5 * (sigma_loc + sigma_loc.T)
            eig_min = float(np.min(np.linalg.eigvalsh(sigma_loc)))
            if eig_min < 1e-10:
                sigma_loc = sigma_loc + (1e-8 - eig_min) * np.eye(
                    n_assets, dtype=np.float64
                )
            sigma_joint = sigma_loc

        mu_loc = (
            expected_returns.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            if expected_returns is not None
            else np.mean(r_loc, axis=0) * ann_factor
        )
        if n_fx > 0:
            if self.fx_return_mode == "zero":
                mu_fx = np.zeros(n_fx, dtype=np.float64)
            elif self.fx_return_mode == "historical":
                mu_fx = np.mean(r_fx, axis=0) * ann_factor
            else:
                mu_fx = self._resolve_currency_series_vec(
                    foreign_ccys,
                    self.expected_fx_returns,
                    data,
                    feature_key="",
                )
            carry_vec = self._resolve_currency_series_vec(
                foreign_ccys,
                kwargs.get("fx_carry", self.fx_carry),
                data,
                feature_key=self.fx_rate_diff_key,
            )
        else:
            mu_fx = np.zeros(0, dtype=np.float64)
            carry_vec = np.zeros(0, dtype=np.float64)

        if self.risk_aversion is not None:
            gamma = float(self.risk_aversion)
        elif isinstance(data.risk_aversion, pd.Series):
            gamma = float(data.risk_aversion.iloc[-1])
        else:
            gamma = float(data.risk_aversion)

        lb, ub = resolve_weight_bounds(
            assets, weight_bounds=self.weight_bounds, market_neutral=self.market_neutral
        )
        w_var = cp.Variable(n_assets)
        cons = build_cvxpy_constraints(
            w_var,
            assets,
            data,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
            fully_invested=True,
            max_leverage=self.max_leverage,
            max_turnover=self.max_turnover,
            current_weights=current_weights,
            sector_mapper=self.sector_mapper,
            sector_lower=self.sector_lower,
            sector_upper=self.sector_upper,
        )

        h_lo, h_hi = self.hedge_ratio_bounds
        hedge_cost_rate = self.hedge_cost_bps / 10000.0
        target_ret = kwargs.get("target_return", self.target_return)

        h_var: cp.Variable | None = None
        if n_fx > 0:
            h_var = cp.Variable(n_fx)
            ccy_exp = C @ w_var
            if not self.market_neutral and np.all(lb >= 0.0):
                cons.append(h_var >= h_lo * ccy_exp)
                cons.append(h_var <= h_hi * ccy_exp)
            else:
                max_mag = max(abs(h_lo), abs(h_hi))
                lev_cap = (
                    float(self.max_leverage)
                    if self.max_leverage is not None
                    else float(np.sum(np.maximum(np.abs(lb), np.abs(ub))))
                )
                cons.append(cp.abs(h_var) <= max_mag * lev_cap)

            e_var = ccy_exp - h_var
            z_var = cp.hstack([w_var, e_var])
            var_expr = cp.quad_form(z_var, cp.psd_wrap(sigma_joint))
            ret_expr = (
                (mu_loc @ w_var)
                + (mu_fx @ e_var)
                + (carry_vec @ h_var)
                - hedge_cost_rate * cp.norm1(h_var)
            )
        else:
            var_expr = cp.quad_form(w_var, cp.psd_wrap(sigma_joint))
            ret_expr = mu_loc @ w_var

        if self.l2_gamma > 0.0:
            l2_pen: Any = self.l2_gamma * cp.sum_squares(w_var)
        else:
            l2_pen = 0.0

        if self.objective == ObjectiveFunction.MIN_VOLATILITY:
            prob = cp.Problem(cp.Minimize(var_expr + l2_pen), cons)
        elif self.objective == ObjectiveFunction.EFFICIENT_RETURN:
            if target_ret is None:
                raise ValueError(
                    "target_return must be provided for EFFICIENT_RETURN objective."
                )
            cons.append(ret_expr >= float(target_ret))
            prob = cp.Problem(cp.Minimize(var_expr + l2_pen), cons)
        else:  # ObjectiveFunction.MAX_RETURN
            prob = cp.Problem(cp.Maximize(ret_expr - gamma * var_expr - l2_pen), cons)

        status = solve_cvxpy_problem(prob)
        solver_used = (
            prob.solver_stats.solver_name
            if getattr(prob, "solver_stats", None) is not None
            and prob.solver_stats is not None
            else None
        )
        if status not in ("OPTIMAL", "OPTIMAL_INACCURATE") or w_var.value is None:
            return OptimizationResult(
                name=f"CurrencyHedged_{self.objective.name}",
                weights=pd.Series(0.0, index=assets),
                status=status,
                metadata={"solver_used": solver_used},
            )

        w_sol = np.clip(np.asarray(w_var.value, dtype=np.float64), lb, ub)
        if not self.market_neutral and abs(float(np.sum(w_sol))) > 1e-12:
            w_sol = w_sol / float(np.sum(w_sol))

        h_sol = (
            np.asarray(h_var.value, dtype=np.float64)
            if (h_var is not None and h_var.value is not None)
            else np.zeros(0, dtype=np.float64)
        )

        # Evaluate unhedged (h=0) vs hedged joint variance and return breakdown
        if n_fx > 0:
            raw_exp = C @ w_sol
            res_exp = raw_exp - h_sol
            z_unhedged = np.concatenate([w_sol, raw_exp])
            z_hedged = np.concatenate([w_sol, res_exp])
            unhedged_vol = float(
                np.sqrt(max(0.0, float(z_unhedged @ sigma_joint @ z_unhedged)))
            )
            hedged_vol = float(
                np.sqrt(max(0.0, float(z_hedged @ sigma_joint @ z_hedged)))
            )
            carry_ret = float(carry_vec @ h_sol)
            hedge_cost = hedge_cost_rate * float(np.sum(np.abs(h_sol)))
            exp_ret = float(mu_loc @ w_sol + mu_fx @ res_exp + carry_ret - hedge_cost)
            hedge_ratios = {
                ccy: (float(hv / re) if abs(re) > 1e-8 else 0.0)
                for ccy, hv, re in zip(foreign_ccys, h_sol, raw_exp, strict=False)
            }
            currency_exp_map = {
                ccy: float(re) for ccy, re in zip(foreign_ccys, raw_exp, strict=False)
            }
            currency_exp_map[base_ccy] = float(
                np.sum([w_sol[i] for i, c in enumerate(asset_ccys) if c == base_ccy])
            )
            hedge_weights_map = {
                ccy: float(hv) for ccy, hv in zip(foreign_ccys, h_sol, strict=False)
            }
            residual_exp_map = {
                ccy: float(res) for ccy, res in zip(foreign_ccys, res_exp, strict=False)
            }
        else:
            hedged_vol = float(np.sqrt(max(0.0, float(w_sol @ sigma_joint @ w_sol))))
            unhedged_vol = hedged_vol
            carry_ret = 0.0
            hedge_cost = 0.0
            exp_ret = float(mu_loc @ w_sol)
            hedge_ratios = {}
            currency_exp_map = {base_ccy: float(np.sum(w_sol))}
            hedge_weights_map = {}
            residual_exp_map = {}

        sharpe = exp_ret / hedged_vol if hedged_vol > 1e-12 else 0.0
        return OptimizationResult(
            name=f"CurrencyHedged_{self.objective.name}",
            weights=pd.Series(w_sol, index=assets),
            status="OPTIMAL_CURRENCY_HEDGED" if status == "OPTIMAL" else status,
            expected_return=exp_ret,
            volatility=hedged_vol,
            sharpe_ratio=sharpe,
            metadata={
                "base_currency": base_ccy,
                "currency_exposures": currency_exp_map,
                "hedge_weights": hedge_weights_map,
                "hedge_ratios": hedge_ratios,
                "residual_fx_exposures": residual_exp_map,
                "unhedged_volatility": unhedged_vol,
                "hedged_volatility": hedged_vol,
                "volatility_reduction": max(0.0, unhedged_vol - hedged_vol),
                "fx_carry_return": carry_ret,
                "hedge_cost": hedge_cost,
                "solver_used": solver_used,
            },
        )
