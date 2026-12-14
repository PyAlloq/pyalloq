"""Multi-manager (pod-shop) Central Book Optimizer with internal crossing, factor neutralization, and crowding throttles."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import (
    BaseAllocator,
    BaseCovarianceEstimator,
    BaseReturnEstimator,
)
from pyalloq_core.meta import BaseMetaWeightingStrategy
from pyalloq_core.results import OptimizationResult

from pyalloq.classical.estimators.covariance.empirical import EmpiricalCovariance
from pyalloq.classical.estimators.returns.classical.ewma import EWMAReturnEstimator
from pyalloq.classical.optimizers._constraints import solve_cvxpy_problem
from pyalloq.classical.optimizers.ensemble import EnsembleAllocator, MetaStrategyName
from pyalloq.classical.optimizers.naive import EqualWeightAllocator

_logger = logging.getLogger(__name__)


class CentralBookOptimizer(BaseAllocator):
    """Multi-manager Central Book Optimizer for pod-shop portfolio construction.

    Combines independent sub-strategy ("pod") allocators into a centralized execution book:
    1. **Pod Capital Allocation:** Supports fixed pod capital weights or any
       `EnsembleAllocator` meta-weighting strategy (`BaseMetaWeightingStrategy` / `MetaStrategyName`).
    2. **Cross-Pod Crowding & Overlap Throttle:** Penalizes pods with high pairwise
       cosine position similarity (`exp(-crowding_penalty * max(0, crowding - threshold))`).
    3. **Internal Trade Crossing & Audit Ledger:** Measures gross-to-net position
       netting and unnetted-vs-netted turnover savings before external market impact,
       recording each rebalance row in `crossing_ledger_df`.
    4. **Liquid-Instrument Factor Neutralization:** Adds minimal trades in designated
       `hedge_instruments` (ETFs / futures) via convex QP to steer book factor
       exposures toward `target_factor_exposure` while respecting book-level leverage
       or dollar-neutrality limits.
    """

    def __init__(
        self,
        pods: Mapping[str, BaseAllocator] | Sequence[BaseAllocator],
        *,
        pod_capital_weights: Mapping[str, float] | Sequence[float] | None = None,
        meta_strategy: BaseMetaWeightingStrategy | MetaStrategyName = "equal",
        evaluation_window: int = 60,
        switching_cost_bps: float = 10.0,
        crowding_penalty: float = 0.0,
        overlap_threshold: float = 0.0,
        renormalize_after_throttle: bool = False,
        crossing_cost_bps: float = 10.0,
        hedge_instruments: Sequence[str] | None = None,
        factor_loadings: pd.DataFrame | None = None,
        factor_columns: Sequence[str] | None = None,
        target_factor_exposure: Mapping[str, float] | float = 0.0,
        factor_tolerance: float | None = None,
        factor_penalty: float = 100.0,
        hedge_l2_penalty: float = 1e-4,
        hedge_l1_penalty: float = 0.0,
        max_hedge_weight: float | None = None,
        dollar_neutral: bool = False,
        max_gross_leverage: float | None = None,
        returns_estimator: BaseReturnEstimator | None = None,
        cov_estimator: BaseCovarianceEstimator | None = None,
        tickers: list[str] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        if isinstance(pods, Mapping):
            if not pods:
                raise ValueError("CentralBookOptimizer requires at least one pod.")
            self.pod_names = [str(k) for k in pods]
            self.pod_allocators = list(pods.values())
        else:
            allocs = list(pods)
            if not allocs:
                raise ValueError("CentralBookOptimizer requires at least one pod.")
            self.pod_allocators = allocs
            self.pod_names = [
                f"{alloc.__class__.__name__}_{idx}" for idx, alloc in enumerate(allocs)
            ]

        if crowding_penalty < 0.0:
            raise ValueError("crowding_penalty must be >= 0.")
        if overlap_threshold < 0.0:
            raise ValueError("overlap_threshold must be >= 0.")
        if crossing_cost_bps < 0.0:
            raise ValueError("crossing_cost_bps must be >= 0.")
        if factor_tolerance is not None and factor_tolerance < 0.0:
            raise ValueError("factor_tolerance must be >= 0.")
        if factor_penalty < 0.0 or hedge_l2_penalty < 0.0 or hedge_l1_penalty < 0.0:
            raise ValueError("Regularization penalties must be >= 0.")
        if max_hedge_weight is not None and max_hedge_weight <= 0.0:
            raise ValueError("max_hedge_weight must be > 0.")
        if max_gross_leverage is not None and max_gross_leverage <= 0.0:
            raise ValueError("max_gross_leverage must be > 0.")

        self.pod_capital_weights_cfg = self._resolve_initial_pod_weights(
            pod_capital_weights
        )
        self.meta_strategy_obj, self.meta_mode_name = (
            EnsembleAllocator._resolve_meta_strategy(meta_strategy)
        )
        self.evaluation_window = max(5, int(evaluation_window))
        self.switching_cost_bps = float(max(0.0, switching_cost_bps))
        self.crowding_penalty = float(crowding_penalty)
        self.overlap_threshold = float(overlap_threshold)
        self.renormalize_after_throttle = bool(renormalize_after_throttle)
        self.crossing_cost_bps = float(crossing_cost_bps)
        self.hedge_instruments = (
            [str(h) for h in hedge_instruments] if hedge_instruments is not None else []
        )
        self.factor_loadings = factor_loadings
        self.factor_columns = (
            [str(c) for c in factor_columns] if factor_columns is not None else []
        )
        self.target_factor_exposure = target_factor_exposure
        self.factor_tolerance = (
            float(factor_tolerance) if factor_tolerance is not None else None
        )
        self.factor_penalty = float(factor_penalty)
        self.hedge_l2_penalty = float(hedge_l2_penalty)
        self.hedge_l1_penalty = float(hedge_l1_penalty)
        self.max_hedge_weight = (
            float(max_hedge_weight) if max_hedge_weight is not None else None
        )
        self.dollar_neutral = bool(dollar_neutral)
        self.max_gross_leverage = (
            float(max_gross_leverage) if max_gross_leverage is not None else None
        )
        self.returns_estimator = returns_estimator or EWMAReturnEstimator(span=30)
        self.cov_estimator = cov_estimator or EmpiricalCovariance()

        self._last_meta_weights: np.ndarray | None = None
        self._prev_child_weights: np.ndarray | None = None
        self._prev_pod_sleeves: np.ndarray | None = None
        self.crossing_ledger_: list[dict[str, Any]] = []

    def _resolve_initial_pod_weights(
        self,
        pod_capital_weights: Mapping[str, float] | Sequence[float] | None,
    ) -> np.ndarray | None:
        if pod_capital_weights is None:
            return None
        k = len(self.pod_names)
        if isinstance(pod_capital_weights, Mapping):
            arr = np.array(
                [float(pod_capital_weights.get(name, 0.0)) for name in self.pod_names],
                dtype=np.float64,
            )
        else:
            arr = np.asarray(list(pod_capital_weights), dtype=np.float64)
            if arr.shape != (k,):
                raise ValueError(
                    f"pod_capital_weights length {len(arr)} does not match pod count {k}."
                )
        if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("pod_capital_weights must be finite and >= 0.")
        total = float(np.sum(arr))
        if total <= 1e-12:
            raise ValueError("pod_capital_weights must sum to a positive value.")
        return arr / total

    @property
    def crossing_ledger_df(self) -> pd.DataFrame:
        """Tabular audit log of internal crossing, crowding, and hedge exposures."""
        if not self.crossing_ledger_:
            return pd.DataFrame()
        return pd.DataFrame(self.crossing_ledger_)

    def _compute_base_pod_weights(
        self,
        data: MarketData,
        returns_df: pd.DataFrame,
        child_w_mat: np.ndarray,
    ) -> np.ndarray:
        if self.pod_capital_weights_cfg is not None:
            return self.pod_capital_weights_cfg.copy()

        k_pods = len(self.pod_allocators)
        if self.meta_mode_name == "equal" or k_pods == 1:
            return np.full(k_pods, 1.0 / k_pods, dtype=np.float64)

        ret_np = returns_df.to_numpy(dtype=np.float64)
        w_eval = min(len(ret_np), self.evaluation_window)
        if w_eval >= 2:
            win_rets = ret_np[-w_eval:]
            expert_rets = win_rets @ child_w_mat.T
            if (
                self._prev_child_weights is not None
                and self._prev_child_weights.shape == child_w_mat.shape
            ):
                child_turnover = np.sum(
                    np.abs(child_w_mat - self._prev_child_weights), axis=1
                )
                cost_drag = (self.switching_cost_bps / 10000.0) * child_turnover
                expert_rets[-1] = expert_rets[-1] - cost_drag
        else:
            expert_rets = np.zeros((2, k_pods), dtype=np.float64)

        if self.meta_mode_name == "inverse_volatility":
            vols = np.maximum(np.std(expert_rets, axis=0, ddof=1), 1e-6)
            inv_v = 1.0 / vols
            return np.asarray(inv_v / np.sum(inv_v), dtype=np.float64)

        assert self.meta_strategy_obj is not None
        anchor_idx = 0
        for idx, alloc in enumerate(self.pod_allocators):
            if isinstance(alloc, EqualWeightAllocator):
                anchor_idx = idx
                break
        return self.meta_strategy_obj.compute_meta_weights(
            expert_returns=expert_rets,
            current_meta_weights=self._last_meta_weights,
            asset_returns=ret_np[-w_eval:] if w_eval >= 2 else ret_np,
            baseline_index=anchor_idx,
            anchor_index=anchor_idx,
            data=data,
            child_names=self.pod_names,
            decision_time=data.prices.index[-1] if len(data.prices.index) > 0 else None,
        )

    @staticmethod
    def _compute_crowding_scores(child_w_mat: np.ndarray) -> np.ndarray:
        k_pods = len(child_w_mat)
        if k_pods <= 1:
            return np.zeros(k_pods, dtype=np.float64)
        norms = np.linalg.norm(child_w_mat, axis=1)
        scores = np.zeros(k_pods, dtype=np.float64)
        for i in range(k_pods):
            if norms[i] <= 1e-12:
                continue
            pair_sum = 0.0
            for j in range(k_pods):
                if i == j or norms[j] <= 1e-12:
                    continue
                cos_sim = float(
                    np.dot(child_w_mat[i], child_w_mat[j]) / (norms[i] * norms[j])
                )
                pair_sum += max(0.0, cos_sim)
            scores[i] = pair_sum / float(k_pods - 1)
        return scores

    def _resolve_factor_loadings(
        self,
        assets: list[str],
        data: MarketData,
        returns_df: pd.DataFrame,
        hedge_assets: list[str],
        override_loadings: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        loadings_src = (
            override_loadings if override_loadings is not None else self.factor_loadings
        )
        if loadings_src is not None:
            aligned = loadings_src.reindex(index=assets).fillna(0.0)
            return (
                aligned.to_numpy(dtype=np.float64),
                [str(c) for c in aligned.columns],
            )

        blocks: list[np.ndarray] = []
        names: list[str] = []

        if self.factor_columns and data.cross_sectional is not None:
            cols = [c for c in self.factor_columns if c in data.cross_sectional.columns]
            if cols:
                cs_mat = (
                    data.cross_sectional[cols]
                    .reindex(index=assets)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                blocks.append(cs_mat)
                names.extend(str(c) for c in cols)

        if hedge_assets and len(returns_df) >= 3:
            X = returns_df[hedge_assets].to_numpy(dtype=np.float64)
            Y = returns_df[assets].to_numpy(dtype=np.float64)
            X_c = X - np.mean(X, axis=0, keepdims=True)
            Y_c = Y - np.mean(Y, axis=0, keepdims=True)
            k_h = X_c.shape[1]
            gram = X_c.T @ X_c + 1e-8 * np.eye(k_h, dtype=np.float64)
            # betas: (k_h, N) -> transpose to (N, k_h)
            betas = np.linalg.solve(gram, X_c.T @ Y_c).T
            blocks.append(betas)
            names.extend(f"beta_{h}" for h in hedge_assets)

        if not blocks:
            return np.zeros((len(assets), 0), dtype=np.float64), []
        return np.hstack(blocks), names

    def _resolve_target_exposures(self, factor_names: list[str]) -> np.ndarray:
        if isinstance(self.target_factor_exposure, (int, float, np.number)):
            return np.full(
                len(factor_names), float(self.target_factor_exposure), dtype=np.float64
            )
        return np.array(
            [float(self.target_factor_exposure.get(f, 0.0)) for f in factor_names],
            dtype=np.float64,
        )

    def _solve_hedge_overlay(
        self,
        w_net: np.ndarray,
        assets: list[str],
        hedge_assets: list[str],
        B: np.ndarray,
        target_exp: np.ndarray,
    ) -> tuple[np.ndarray, str]:
        if not hedge_assets or B.shape[1] == 0:
            return np.zeros(0, dtype=np.float64), "NO_HEDGE"

        n_assets = len(assets)
        n_hedge = len(hedge_assets)
        asset_to_idx = {a: i for i, a in enumerate(assets)}
        E_H = np.zeros((n_assets, n_hedge), dtype=np.float64)
        for j, h_asset in enumerate(hedge_assets):
            E_H[asset_to_idx[h_asset], j] = 1.0

        def _build_and_solve(include_hard_tol: bool) -> tuple[np.ndarray | None, str]:
            h_var = cp.Variable(n_hedge)
            w_final = w_net + E_H @ h_var
            post_exp = B.T @ w_final

            obj_expr: Any = self.factor_penalty * cp.sum_squares(
                post_exp - target_exp
            ) + self.hedge_l2_penalty * cp.sum_squares(h_var)
            if self.hedge_l1_penalty > 0.0:
                obj_expr = obj_expr + self.hedge_l1_penalty * cp.norm1(h_var)

            cons: list[Any] = []
            if self.max_hedge_weight is not None:
                cons.extend(
                    [
                        h_var >= -self.max_hedge_weight,
                        h_var <= self.max_hedge_weight,
                    ]
                )
            if include_hard_tol and self.factor_tolerance is not None:
                cons.append(cp.abs(post_exp - target_exp) <= self.factor_tolerance)
            if self.dollar_neutral:
                cons.append(cp.sum(w_final) == 0.0)
            if self.max_gross_leverage is not None:
                cons.append(cp.norm1(w_final) <= self.max_gross_leverage)

            prob = cp.Problem(cp.Minimize(obj_expr), cons)
            status = solve_cvxpy_problem(prob)
            if status in ("OPTIMAL", "OPTIMAL_INACCURATE") and h_var.value is not None:
                return np.asarray(h_var.value, dtype=np.float64), status
            return None, status

        h_sol, status = _build_and_solve(include_hard_tol=True)
        if h_sol is None and self.factor_tolerance is not None:
            h_sol, status = _build_and_solve(include_hard_tol=False)
            if h_sol is not None:
                status = f"{status}_SOFT_FALLBACK"

        if h_sol is None:
            return np.zeros(n_hedge, dtype=np.float64), status
        return h_sol, status

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        current_weights: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        all_assets = (
            list(cov_matrix.columns)
            if cov_matrix is not None
            else list(data.prices.columns)
        )
        n_assets = len(all_assets)
        returns_df = data.prices.reindex(columns=all_assets).pct_change().dropna()
        cov_df = (
            cov_matrix if cov_matrix is not None else self.cov_estimator.estimate(data)
        )
        mu_ser = (
            expected_returns
            if expected_returns is not None
            else self.returns_estimator.estimate(data)
        )

        k_pods = len(self.pod_allocators)
        child_w_mat = np.zeros((k_pods, n_assets), dtype=np.float64)
        for idx, alloc in enumerate(self.pod_allocators):
            try:
                res_k = alloc.allocate(
                    data,
                    cov_matrix=cov_df,
                    expected_returns=mu_ser,
                    current_weights=current_weights,
                )
                child_w_mat[idx] = (
                    res_k.weights.reindex(all_assets)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
            except (ValueError, KeyError, RuntimeError, TypeError) as exc:
                _logger.debug(
                    "Pod %s failed in CentralBookOptimizer (%s); falling back to flat.",
                    self.pod_names[idx],
                    exc,
                )
                child_w_mat[idx] = 0.0

        alpha_base = self._compute_base_pod_weights(data, returns_df, child_w_mat)
        crowding_scores = self._compute_crowding_scores(child_w_mat)
        multipliers = np.exp(
            -self.crowding_penalty
            * np.maximum(0.0, crowding_scores - self.overlap_threshold)
        )
        alpha_eff = alpha_base * multipliers
        if self.renormalize_after_throttle and float(np.sum(alpha_eff)) > 1e-12:
            alpha_eff = alpha_eff / float(np.sum(alpha_eff))

        pod_sleeves = alpha_eff[:, None] * child_w_mat
        w_net = np.sum(pod_sleeves, axis=0)

        w_prev = (
            current_weights.reindex(all_assets).fillna(0.0).to_numpy(dtype=np.float64)
            if current_weights is not None
            else np.zeros(n_assets, dtype=np.float64)
        )
        if (
            self._prev_pod_sleeves is not None
            and self._prev_pod_sleeves.shape == pod_sleeves.shape
        ):
            prev_sleeves = self._prev_pod_sleeves
        else:
            prev_sleeves = alpha_eff[:, None] * w_prev[None, :]

        gross_pod_exposure = float(np.sum(np.abs(pod_sleeves)))
        net_book_exposure = float(np.sum(np.abs(w_net)))
        internal_position_netting = max(0.0, gross_pod_exposure - net_book_exposure)

        unnetted_turnover = float(np.sum(np.abs(pod_sleeves - prev_sleeves)))
        netted_turnover = float(np.sum(np.abs(w_net - np.sum(prev_sleeves, axis=0))))
        internal_crossing_turnover_saved = max(0.0, unnetted_turnover - netted_turnover)
        estimated_crossing_savings_bps = (
            internal_crossing_turnover_saved * self.crossing_cost_bps
        )

        self._prev_child_weights = child_w_mat.copy()
        self._last_meta_weights = alpha_eff.copy()
        self._prev_pod_sleeves = pod_sleeves.copy()

        hedge_assets = [h for h in self.hedge_instruments if h in all_assets]
        B, factor_names = self._resolve_factor_loadings(
            all_assets,
            data,
            returns_df,
            hedge_assets,
            override_loadings=kwargs.get("factor_loadings"),
        )
        target_exp = self._resolve_target_exposures(factor_names)
        pre_exp = B.T @ w_net if B.shape[1] > 0 else np.zeros(0, dtype=np.float64)

        h_sol, hedge_status = self._solve_hedge_overlay(
            w_net=w_net,
            assets=all_assets,
            hedge_assets=hedge_assets,
            B=B,
            target_exp=target_exp,
        )

        w_final = w_net.copy()
        if hedge_assets and len(h_sol) == len(hedge_assets):
            asset_to_idx = {a: i for i, a in enumerate(all_assets)}
            for h_asset, h_val in zip(hedge_assets, h_sol, strict=False):
                w_final[asset_to_idx[h_asset]] += float(h_val)

        if self.max_gross_leverage is not None and (
            not hedge_assets or B.shape[1] == 0
        ):
            g_lev = float(np.sum(np.abs(w_final)))
            if g_lev > self.max_gross_leverage and g_lev > 1e-12:
                w_final = w_final * (self.max_gross_leverage / g_lev)

        post_exp = B.T @ w_final if B.shape[1] > 0 else np.zeros(0, dtype=np.float64)

        as_of = data.prices.index[-1] if len(data.prices.index) > 0 else None
        pre_exp_dict = {
            f: float(val) for f, val in zip(factor_names, pre_exp, strict=False)
        }
        post_exp_dict = {
            f: float(val) for f, val in zip(factor_names, post_exp, strict=False)
        }
        hedge_dict = {
            h: float(val) for h, val in zip(hedge_assets, h_sol, strict=False)
        }
        ledger_entry = {
            "date": as_of,
            "gross_pod_exposure": gross_pod_exposure,
            "net_book_exposure": net_book_exposure,
            "internal_position_netting": internal_position_netting,
            "unnetted_turnover": unnetted_turnover,
            "netted_turnover": netted_turnover,
            "internal_crossing_turnover_saved": internal_crossing_turnover_saved,
            "estimated_crossing_savings_bps": estimated_crossing_savings_bps,
            "final_gross_leverage": float(np.sum(np.abs(w_final))),
            "hedge_status": hedge_status,
        }
        self.crossing_ledger_.append(ledger_entry)

        cov_np = (
            cov_df.reindex(index=all_assets, columns=all_assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        mu_np = mu_ser.reindex(all_assets).fillna(0.0).to_numpy(dtype=np.float64)
        exp_ret = float(mu_np @ w_final)
        exp_vol = float(np.sqrt(max(0.0, float(w_final @ cov_np @ w_final))))
        sharpe = exp_ret / exp_vol if exp_vol > 1e-12 else 0.0

        return OptimizationResult(
            name="CentralBookOptimizer",
            weights=pd.Series(w_final, index=all_assets),
            status="OPTIMAL_CENTRAL_BOOK",
            expected_return=exp_ret,
            volatility=exp_vol,
            sharpe_ratio=sharpe,
            metadata={
                "effective_pod_weights": {
                    name: float(w)
                    for name, w in zip(self.pod_names, alpha_eff, strict=False)
                },
                "base_pod_weights": {
                    name: float(w)
                    for name, w in zip(self.pod_names, alpha_base, strict=False)
                },
                "pod_crowding_scores": {
                    name: float(c)
                    for name, c in zip(self.pod_names, crowding_scores, strict=False)
                },
                "pod_throttle_multipliers": {
                    name: float(m)
                    for name, m in zip(self.pod_names, multipliers, strict=False)
                },
                "gross_pod_exposure": gross_pod_exposure,
                "net_book_exposure": net_book_exposure,
                "internal_position_netting": internal_position_netting,
                "unnetted_turnover": unnetted_turnover,
                "netted_turnover": netted_turnover,
                "internal_crossing_turnover_saved": internal_crossing_turnover_saved,
                "estimated_crossing_savings_bps": estimated_crossing_savings_bps,
                "pre_hedge_factor_exposure": pre_exp_dict,
                "post_hedge_factor_exposure": post_exp_dict,
                "hedge_weights": hedge_dict,
                "hedge_status": hedge_status,
                "gross_leverage": float(np.sum(np.abs(w_final))),
            },
        )
