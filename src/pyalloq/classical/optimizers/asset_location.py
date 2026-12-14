"""Multi-account asset location optimizer across taxable, tax-deferred, and tax-exempt buckets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from pyalloq_core.state import AccountType

from pyalloq.classical.optimizers._constraints import solve_cvxpy_problem


@dataclass(frozen=True)
class AccountSpec:
    """Single investment account specification within a multi-account household."""

    name: str
    account_type: AccountType
    balance: float
    allowed_assets: frozenset[str] | tuple[str, ...] | list[str] | set[str] | None = (
        None
    )
    weight_bounds: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AccountSpec.name must be non-empty.")
        if self.account_type not in ("taxable", "tax_deferred", "tax_exempt"):
            raise ValueError(
                "AccountSpec.account_type must be 'taxable', 'tax_deferred', or 'tax_exempt'."
            )
        bal = float(self.balance)
        if not np.isfinite(bal) or bal <= 0.0:
            raise ValueError(
                "AccountSpec.balance must be finite and strictly positive."
            )
        lo, hi = float(self.weight_bounds[0]), float(self.weight_bounds[1])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi:
            raise ValueError("AccountSpec.weight_bounds must satisfy low <= high.")
        object.__setattr__(self, "balance", bal)
        object.__setattr__(self, "weight_bounds", (lo, hi))
        if self.allowed_assets is not None:
            object.__setattr__(
                self, "allowed_assets", frozenset(str(a) for a in self.allowed_assets)
            )


@dataclass
class MultiAccountAllocationResult:
    """Result container returned by `MultiAccountAssetLocationAllocator`."""

    account_weights: pd.DataFrame
    household_contribution: pd.DataFrame
    household_weights: pd.Series
    after_tax_expected_return: float
    pre_tax_expected_return: float
    prorata_after_tax_return: float
    location_tax_alpha: float
    volatility: float
    status: str
    metadata: dict[str, Any]


class MultiAccountAssetLocationAllocator:
    """Joint multi-account asset location optimizer across tax-deferred, tax-exempt, and taxable accounts.

    Places tax-inefficient ordinary-income assets in ``tax_deferred`` / ``tax_exempt``
    wrappers and tax-efficient equity assets in ``taxable`` accounts, either matching
    a desired ``target_household_weights`` aggregate mix or jointly optimizing
    household after-tax mean-variance utility.
    """

    def __init__(
        self,
        accounts: Sequence[AccountSpec],
        *,
        ordinary_income_rate: float = 0.37,
        qualified_dividend_rate: float = 0.20,
        short_term_cap_gains_rate: float = 0.37,
        long_term_cap_gains_rate: float = 0.20,
        deferred_withdrawal_tax_rate: float = 0.25,
        unrealized_gain_deferral_factor: float = 0.5,
        risk_aversion: float = 2.0,
        tracking_error_penalty: float = 10.0,
        exact_target_match: bool = True,
        household_weight_bounds: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        acct_list = list(accounts)
        if not acct_list:
            raise ValueError(
                "MultiAccountAssetLocationAllocator requires >= 1 account."
            )
        names = [a.name for a in acct_list]
        if len(set(names)) != len(names):
            raise ValueError("AccountSpec names must be unique.")

        for name, val in (
            ("ordinary_income_rate", ordinary_income_rate),
            ("qualified_dividend_rate", qualified_dividend_rate),
            ("short_term_cap_gains_rate", short_term_cap_gains_rate),
            ("long_term_cap_gains_rate", long_term_cap_gains_rate),
            ("deferred_withdrawal_tax_rate", deferred_withdrawal_tax_rate),
            ("unrealized_gain_deferral_factor", unrealized_gain_deferral_factor),
        ):
            fval = float(val)
            if not np.isfinite(fval) or not (0.0 <= fval <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1].")

        if float(risk_aversion) < 0.0 or float(tracking_error_penalty) < 0.0:
            raise ValueError("risk_aversion and tracking_error_penalty must be >= 0.")
        h_lo, h_hi = (
            float(household_weight_bounds[0]),
            float(household_weight_bounds[1]),
        )
        if h_lo > h_hi:
            raise ValueError("household_weight_bounds must satisfy low <= high.")

        self.accounts = acct_list
        self.ordinary_income_rate = float(ordinary_income_rate)
        self.qualified_dividend_rate = float(qualified_dividend_rate)
        self.short_term_cap_gains_rate = float(short_term_cap_gains_rate)
        self.long_term_cap_gains_rate = float(long_term_cap_gains_rate)
        self.deferred_withdrawal_tax_rate = float(deferred_withdrawal_tax_rate)
        self.unrealized_gain_deferral_factor = float(unrealized_gain_deferral_factor)
        self.risk_aversion = float(risk_aversion)
        self.tracking_error_penalty = float(tracking_error_penalty)
        self.exact_target_match = bool(exact_target_match)
        self.household_weight_bounds = (h_lo, h_hi)

    def compute_after_tax_return_matrix(
        self,
        expected_returns: pd.Series,
        *,
        ordinary_income_yield: Mapping[str, float] | pd.Series | None = None,
        qualified_dividend_yield: Mapping[str, float] | pd.Series | None = None,
        annual_turnover: Mapping[str, float] | pd.Series | None = None,
    ) -> pd.DataFrame:
        """Compute ``(n_accounts x n_assets)`` expected after-tax returns."""
        assets = list(expected_returns.index)
        mu = expected_returns.to_numpy(dtype=np.float64)

        def _align_map(src: Mapping[str, float] | pd.Series | None) -> np.ndarray:
            if src is None:
                return np.zeros(len(assets), dtype=np.float64)
            if isinstance(src, pd.Series):
                return (
                    src.reindex(assets)
                    .fillna(0.0)
                    .clip(lower=0.0)
                    .to_numpy(dtype=np.float64)
                )
            return np.array(
                [max(0.0, float(src.get(str(a), 0.0))) for a in assets],
                dtype=np.float64,
            )

        y_ord = _align_map(ordinary_income_yield)
        y_qual = _align_map(qualified_dividend_yield)
        phi = np.clip(_align_map(annual_turnover), 0.0, 1.0)
        cap_gain = np.maximum(0.0, mu - y_ord - y_qual)

        taxable_drag = (
            self.ordinary_income_rate * y_ord
            + self.qualified_dividend_rate * y_qual
            + cap_gain
            * (
                phi * self.short_term_cap_gains_rate
                + (1.0 - phi)
                * self.unrealized_gain_deferral_factor
                * self.long_term_cap_gains_rate
            )
        )
        taxable_ret = mu - taxable_drag
        deferred_ret = mu * (1.0 - self.deferred_withdrawal_tax_rate)
        exempt_ret = mu.copy()

        rows: list[np.ndarray] = []
        for acct in self.accounts:
            if acct.account_type == "taxable":
                rows.append(taxable_ret)
            elif acct.account_type == "tax_deferred":
                rows.append(deferred_ret)
            else:
                rows.append(exempt_ret)
        return pd.DataFrame(
            rows,
            index=[a.name for a in self.accounts],
            columns=assets,
            dtype=np.float64,
        )

    def allocate(
        self,
        expected_returns: pd.Series,
        cov_matrix: pd.DataFrame,
        *,
        ordinary_income_yield: Mapping[str, float] | pd.Series | None = None,
        qualified_dividend_yield: Mapping[str, float] | pd.Series | None = None,
        annual_turnover: Mapping[str, float] | pd.Series | None = None,
        target_household_weights: Mapping[str, float] | pd.Series | None = None,
    ) -> MultiAccountAllocationResult:
        """Optimize joint holdings across accounts subject to wrapper/menu constraints."""
        assets = list(cov_matrix.columns)
        n_assets = len(assets)
        n_accts = len(self.accounts)
        mu_ser = expected_returns.reindex(assets).fillna(0.0)
        mu_np = mu_ser.to_numpy(dtype=np.float64)

        sigma_np = np.asarray(
            cov_matrix.reindex(index=assets, columns=assets).values, dtype=np.float64
        )
        sigma_np = 0.5 * (sigma_np + sigma_np.T)
        Sigma_wrap = cp.psd_wrap(sigma_np)

        m_at_df = self.compute_after_tax_return_matrix(
            mu_ser,
            ordinary_income_yield=ordinary_income_yield,
            qualified_dividend_yield=qualified_dividend_yield,
            annual_turnover=annual_turnover,
        )
        m_at = m_at_df.to_numpy(dtype=np.float64)

        balances = np.array([a.balance for a in self.accounts], dtype=np.float64)
        total_balance = float(np.sum(balances))
        cap_shares = balances / total_balance

        w_target: np.ndarray | None = None
        if target_household_weights is not None:
            if isinstance(target_household_weights, pd.Series):
                w_target = (
                    target_household_weights.reindex(assets)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
            else:
                w_target = np.array(
                    [float(target_household_weights.get(str(a), 0.0)) for a in assets],
                    dtype=np.float64,
                )

        def _solve_allocation(
            hard_target: bool,
        ) -> tuple[np.ndarray | None, str, str | None]:
            X = cp.Variable((n_accts, n_assets))
            cons: list[Any] = [cp.sum(X, axis=1) == cap_shares]

            for a_idx, acct in enumerate(self.accounts):
                lo_a, hi_a = acct.weight_bounds
                cons.append(X[a_idx, :] >= lo_a * cap_shares[a_idx])
                cons.append(X[a_idx, :] <= hi_a * cap_shares[a_idx])
                if acct.allowed_assets is not None:
                    disallowed = np.array(
                        [a not in acct.allowed_assets for a in assets], dtype=bool
                    )
                    if np.any(disallowed):
                        cons.append(X[a_idx, disallowed] == 0.0)

            w_hh = cp.sum(X, axis=0)
            after_tax_expr = cp.sum(cp.multiply(m_at, X))

            if w_target is not None:
                if hard_target:
                    cons.append(w_hh == w_target)
                    obj_expr: Any = after_tax_expr
                else:
                    obj_expr = (
                        after_tax_expr
                        - self.tracking_error_penalty
                        * cp.quad_form(w_hh - w_target, Sigma_wrap)
                    )
            else:
                h_lo, h_hi = self.household_weight_bounds
                cons.extend([w_hh >= h_lo, w_hh <= h_hi])
                obj_expr = after_tax_expr - self.risk_aversion * cp.quad_form(
                    w_hh, Sigma_wrap
                )

            prob = cp.Problem(cp.Maximize(obj_expr), cons)
            status = solve_cvxpy_problem(prob)
            solver_used = (
                prob.solver_stats.solver_name
                if getattr(prob, "solver_stats", None) is not None
                and prob.solver_stats is not None
                else None
            )
            if status in ("OPTIMAL", "OPTIMAL_INACCURATE") and X.value is not None:
                return np.asarray(X.value, dtype=np.float64), status, solver_used
            return None, status, solver_used

        use_hard = w_target is not None and self.exact_target_match
        x_sol, status, solver_used = _solve_allocation(hard_target=use_hard)
        if x_sol is None and use_hard:
            x_sol, status, solver_used = _solve_allocation(hard_target=False)
            if x_sol is not None:
                status = f"{status}_SOFT_FALLBACK"

        acct_names = [a.name for a in self.accounts]
        if x_sol is None:
            zeros_df = pd.DataFrame(0.0, index=acct_names, columns=assets)
            return MultiAccountAllocationResult(
                account_weights=zeros_df,
                household_contribution=zeros_df.copy(),
                household_weights=pd.Series(0.0, index=assets),
                after_tax_expected_return=0.0,
                pre_tax_expected_return=0.0,
                prorata_after_tax_return=0.0,
                location_tax_alpha=0.0,
                volatility=0.0,
                status=status,
                metadata={"solver_used": solver_used, "total_balance": total_balance},
            )

        x_clean = np.where(np.abs(x_sol) < 1e-9, 0.0, x_sol)
        acct_w_mat = x_clean / cap_shares[:, None]
        w_hh_np = np.sum(x_clean, axis=0)

        after_tax_ret = float(np.sum(m_at * x_clean))
        pre_tax_ret = float(mu_np @ w_hh_np)
        prorata_x = cap_shares[:, None] * w_hh_np[None, :]
        prorata_after_tax = float(np.sum(m_at * prorata_x))
        location_alpha = after_tax_ret - prorata_after_tax
        vol = float(np.sqrt(max(0.0, float(w_hh_np @ sigma_np @ w_hh_np))))

        return MultiAccountAllocationResult(
            account_weights=pd.DataFrame(acct_w_mat, index=acct_names, columns=assets),
            household_contribution=pd.DataFrame(
                x_clean, index=acct_names, columns=assets
            ),
            household_weights=pd.Series(w_hh_np, index=assets),
            after_tax_expected_return=after_tax_ret,
            pre_tax_expected_return=pre_tax_ret,
            prorata_after_tax_return=prorata_after_tax,
            location_tax_alpha=location_alpha,
            volatility=vol,
            status="OPTIMAL_ASSET_LOCATION" if status == "OPTIMAL" else status,
            metadata={
                "solver_used": solver_used,
                "total_balance": total_balance,
                "account_shares": {
                    n: float(s) for n, s in zip(acct_names, cap_shares, strict=False)
                },
                "after_tax_return_matrix": m_at_df,
            },
        )
