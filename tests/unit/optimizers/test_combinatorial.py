"""Unit tests for Phase 3a combinatorial MIQP / MILP / Dinkelbach portfolio constraints."""

from __future__ import annotations

import itertools

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.constraints import CombinatorialConstraintSpec
from pyalloq_core.data import MarketData
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq import (
    CDaRAllocator,
    MarkowitzAllocator,
    MeanCVaRAllocator,
)
from pyalloq import (
    CombinatorialConstraintSpec as PublicCombinatorialConstraintSpec,
)


def _make_synthetic_market(
    n_assets: int = 6, n_days: int = 120, seed: int = 42
) -> tuple[MarketData, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    assets = [f"A{i}" for i in range(n_assets)]

    # Distinct factor structure so asset subsets have genuinely different variance & Sharpe
    factor = rng.normal(0.0005, 0.012, size=(n_days, 1))
    loadings = np.linspace(0.4, 1.5, n_assets)[None, :]
    idio_vol = np.linspace(0.006, 0.018, n_assets)
    idio = rng.normal(0.0, idio_vol, size=(n_days, n_assets))
    alpha = np.array([0.0008, 0.0012, 0.0004, 0.0015, 0.0002, 0.0010][:n_assets])
    rets = alpha[None, :] + factor @ loadings + idio

    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=assets,
    )
    ret_df = prices.pct_change().dropna()
    cov_df = ret_df.cov() * 252.0
    mu_ser = ret_df.mean() * 252.0
    data = MarketData(prices=prices, risk_free_rate=0.02, risk_aversion=2.5)
    return data, cov_df, mu_ser


def _brute_force_best_subset(
    cov_df: pd.DataFrame,
    mu_ser: pd.Series,
    max_assets: int,
    objective: ObjectiveFunction,
    *,
    rf: float = 0.02,
    risk_aversion: float = 2.5,
) -> float:
    assets = list(cov_df.columns)
    sigma = np.asarray(cov_df.values, dtype=float)
    mu = np.asarray(mu_ser.reindex(assets).values, dtype=float)

    best_val = (
        float("inf") if objective == ObjectiveFunction.MIN_VOLATILITY else float("-inf")
    )
    for k in range(1, max_assets + 1):
        for subset in itertools.combinations(range(len(assets)), k):
            idx = list(subset)
            w_sub = cp.Variable(len(idx))
            sigma_sub = cp.psd_wrap(sigma[np.ix_(idx, idx)])
            mu_sub = mu[idx]
            cons = [cp.sum(w_sub) == 1.0, w_sub >= 0.0]

            if objective == ObjectiveFunction.MIN_VOLATILITY:
                prob = cp.Problem(cp.Minimize(cp.quad_form(w_sub, sigma_sub)), cons)
                prob.solve(solver=cp.CLARABEL)
                if (
                    prob.status in ("optimal", "optimal_inaccurate")
                    and prob.value is not None
                ):
                    best_val = min(best_val, float(prob.value))
            elif objective == ObjectiveFunction.MAX_RETURN:
                prob = cp.Problem(
                    cp.Maximize(
                        mu_sub @ w_sub - risk_aversion * cp.quad_form(w_sub, sigma_sub)
                    ),
                    cons,
                )
                prob.solve(solver=cp.CLARABEL)
                if (
                    prob.status in ("optimal", "optimal_inaccurate")
                    and prob.value is not None
                ):
                    best_val = max(best_val, float(prob.value))
            elif objective == ObjectiveFunction.MAX_SHARPE:
                mu_ex = mu_sub - rf
                if np.all(mu_ex <= 0.0):
                    continue
                y = cp.Variable(len(idx), nonneg=True)
                prob = cp.Problem(
                    cp.Minimize(cp.quad_form(y, sigma_sub)), [mu_ex @ y == 1.0]
                )
                prob.solve(solver=cp.CLARABEL)
                if (
                    prob.status in ("optimal", "optimal_inaccurate")
                    and y.value is not None
                ):
                    yv = np.asarray(y.value, dtype=float)
                    w_full = yv / float(np.sum(yv))
                    vol = float(
                        np.sqrt(
                            max(float(w_full @ sigma[np.ix_(idx, idx)] @ w_full), 0.0)
                        )
                    )
                    sr = float(mu_ex @ w_full) / vol if vol > 1e-12 else 0.0
                    best_val = max(best_val, sr)
    return best_val


def test_combinatorial_spec_validation_and_activation() -> None:
    assert PublicCombinatorialConstraintSpec is CombinatorialConstraintSpec

    with pytest.raises(ValueError, match="max_assets"):
        CombinatorialConstraintSpec(max_assets=0)
    with pytest.raises(ValueError, match="min_assets"):
        CombinatorialConstraintSpec(min_assets=-1)
    with pytest.raises(ValueError, match="exceed"):
        CombinatorialConstraintSpec(min_assets=4, max_assets=2)
    with pytest.raises(ValueError, match="min_position"):
        CombinatorialConstraintSpec(min_position=-0.01)
    with pytest.raises(ValueError, match="max_position"):
        CombinatorialConstraintSpec(max_position=0.0)
    with pytest.raises(ValueError, match="min_position.*max_position"):
        CombinatorialConstraintSpec(min_position=0.4, max_position=0.2)
    with pytest.raises(ValueError, match="min_trade"):
        CombinatorialConstraintSpec(min_trade=-0.1)
    with pytest.raises(ValueError, match="max_trades"):
        CombinatorialConstraintSpec(max_trades=-1)
    with pytest.raises(ValueError, match="oa_max_iter"):
        CombinatorialConstraintSpec(oa_max_iter=0)
    with pytest.raises(ValueError, match="oa_tol"):
        CombinatorialConstraintSpec(oa_tol=0.0)
    with pytest.raises(ValueError, match="dinkelbach_max_iter"):
        CombinatorialConstraintSpec(dinkelbach_max_iter=0)
    with pytest.raises(ValueError, match="dinkelbach_tol"):
        CombinatorialConstraintSpec(dinkelbach_tol=0.0)
    with pytest.raises(ValueError, match="zero_tol"):
        CombinatorialConstraintSpec(zero_tol=-1e-6)

    trade_only = CombinatorialConstraintSpec(min_trade=0.05)
    assert not trade_only.has_active_position_binaries
    assert trade_only.has_trade_binaries
    assert trade_only.has_binary_constraints
    assert not trade_only.is_active_for(has_current_weights=False)
    assert trade_only.is_active_for(has_current_weights=True)

    card_spec = CombinatorialConstraintSpec(max_assets=3)
    assert card_spec.is_active_for(has_current_weights=False)


@pytest.mark.parametrize(
    "objective",
    [
        ObjectiveFunction.MIN_VOLATILITY,
        ObjectiveFunction.MAX_RETURN,
        ObjectiveFunction.MAX_SHARPE,
    ],
)
def test_markowitz_combinatorial_matches_brute_force_global_optimum(
    objective: ObjectiveFunction,
) -> None:
    data, cov_df, mu_ser = _make_synthetic_market(n_assets=6, n_days=140, seed=11)
    spec = CombinatorialConstraintSpec(max_assets=3, oa_max_iter=40, oa_tol=1e-6)

    alloc = MarkowitzAllocator(
        tickers=data.assets,
        objective=objective,
        combinatorial_constraints=spec,
    )
    res = alloc.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)

    assert "OPTIMAL" in res.status
    active = np.abs(res.weights.to_numpy()) > 1e-6
    assert int(np.sum(active)) <= 3
    assert np.isclose(float(res.weights.sum()), 1.0, atol=1e-5)

    bf_opt = _brute_force_best_subset(
        cov_df,
        mu_ser,
        max_assets=3,
        objective=objective,
        rf=0.02,
        risk_aversion=2.5,
    )
    sigma = np.asarray(cov_df.values, dtype=float)
    w = res.weights.to_numpy(dtype=float)
    mu = np.asarray(mu_ser.reindex(data.assets).values, dtype=float)

    if objective == ObjectiveFunction.MIN_VOLATILITY:
        achieved = float(w.T @ sigma @ w)
    elif objective == ObjectiveFunction.MAX_RETURN:
        achieved = float(mu @ w - 2.5 * float(w.T @ sigma @ w))
    else:
        achieved = float(res.sharpe_ratio or 0.0)

    assert np.isclose(achieved, bf_opt, atol=1e-4, rtol=1e-4)


def test_markowitz_efficient_return_risk_frontier_and_semicontinuous() -> None:
    data, cov_df, mu_ser = _make_synthetic_market(n_assets=6, n_days=120, seed=7)
    spec = CombinatorialConstraintSpec(
        max_assets=3, min_position=0.08, max_position=0.60
    )

    # EFFICIENT_RETURN + semi-continuous bounds weight_bounds=(0.05, 0.70)
    target_r = float(mu_ser.median())
    alloc_ret = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.EFFICIENT_RETURN,
        target_return=target_r,
        weight_bounds=(0.05, 0.70),
        combinatorial_constraints=spec,
    )
    res_ret = alloc_ret.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    assert "OPTIMAL" in res_ret.status
    w_ret = res_ret.weights.to_numpy(dtype=float)
    active_ret = np.abs(w_ret) > 1e-6
    assert 1 <= int(np.sum(active_ret)) <= 3
    assert np.all(w_ret[active_ret] >= 0.08 - 1e-5)
    assert np.all(w_ret[active_ret] <= 0.60 + 1e-5)
    assert np.all(w_ret[~active_ret] == 0.0)
    assert float(res_ret.expected_return or 0.0) >= target_r - 1e-5

    # EFFICIENT_RISK with target_volatility
    min_vol_alloc = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_VOLATILITY,
        weight_bounds=(0.05, 0.70),
        combinatorial_constraints=spec,
    )
    min_vol_res = min_vol_alloc.allocate(
        data, cov_matrix=cov_df, expected_returns=mu_ser
    )
    target_v = float(min_vol_res.volatility or 0.15) * 1.15
    alloc_risk = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.EFFICIENT_RISK,
        target_volatility=target_v,
        weight_bounds=(0.05, 0.70),
        combinatorial_constraints=spec,
    )
    res_risk = alloc_risk.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    assert "OPTIMAL" in res_risk.status
    assert int(np.sum(np.abs(res_risk.weights.to_numpy()) > 1e-6)) <= 3
    assert float(res_risk.volatility or 0.0) <= target_v + 2e-4

    # Efficient frontier with cardinality
    frontier = alloc_ret.efficient_frontier(
        data, cov_matrix=cov_df, expected_returns=mu_ser, n_points=4
    )
    assert len(frontier) >= 2
    for pt in frontier:
        assert int(np.sum(np.abs(pt.weights.to_numpy()) > 1e-6)) <= 3


def test_markowitz_market_neutral_cardinality_and_infeasible_plus_bad_solver() -> None:
    data, cov_df, mu_ser = _make_synthetic_market(n_assets=6, n_days=100, seed=19)

    mn_spec = CombinatorialConstraintSpec(
        max_assets=4,
        min_assets=2,
        min_position=0.10,
        max_position=0.40,
    )
    mn_alloc = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MAX_RETURN,
        market_neutral=True,
        max_leverage=1.0,
        combinatorial_constraints=mn_spec,
    )
    mn_res = mn_alloc.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    assert "OPTIMAL" in mn_res.status
    w_mn = mn_res.weights.to_numpy(dtype=float)
    active_mn = np.abs(w_mn) > 1e-6
    assert 2 <= int(np.sum(active_mn)) <= 4
    assert np.all(np.abs(w_mn[active_mn]) >= 0.10 - 1e-5)
    assert np.isclose(float(np.sum(w_mn)), 0.0, atol=1e-5)
    assert float(np.sum(np.abs(w_mn))) <= 1.0 + 1e-5

    # Impossible long-only budget: max_assets=2 with max_position=0.30 can sum to at most 0.60 < 1.0
    infeasible_alloc = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_VOLATILITY,
        combinatorial_constraints=CombinatorialConstraintSpec(
            max_assets=2, max_position=0.30
        ),
    )
    inf_res = infeasible_alloc.allocate(
        data, cov_matrix=cov_df, expected_returns=mu_ser
    )
    assert "INFEASIBLE" in inf_res.status
    assert np.allclose(inf_res.weights.to_numpy(dtype=float), 0.0)

    # Nonexistent explicit MIP solver raises informative ValueError referencing pyalloq[mip]
    bad_alloc = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_VOLATILITY,
        combinatorial_constraints=CombinatorialConstraintSpec(
            max_assets=3, mip_solver="NONEXISTENT_SOLVER"
        ),
    )
    with pytest.raises(ValueError, match=r"pyalloq\[mip\]"):
        bad_alloc.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)


def test_min_trade_deadband_and_max_trades_behavior() -> None:
    data, cov_df, mu_ser = _make_synthetic_market(n_assets=6, n_days=100, seed=23)
    trade_spec = CombinatorialConstraintSpec(min_trade=0.12, max_trades=2)
    alloc = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MIN_VOLATILITY,
        combinatorial_constraints=trade_spec,
    )

    # Without current_weights, trade-only spec gracefully uses continuous solve
    res_no_curr = alloc.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    assert "OPTIMAL" in res_no_curr.status

    w_prev = pd.Series([0.25, 0.25, 0.20, 0.15, 0.10, 0.05], index=data.assets)
    res_traded = alloc.allocate(
        data, cov_matrix=cov_df, expected_returns=mu_ser, current_weights=w_prev
    )
    assert "OPTIMAL" in res_traded.status
    delta = np.abs(
        res_traded.weights.to_numpy(dtype=float) - w_prev.to_numpy(dtype=float)
    )
    traded = delta > 1e-6
    assert int(np.sum(traded)) <= 2
    if np.any(traded):
        assert np.all(delta[traded] >= 0.12 - 1e-5)
    assert np.isclose(float(res_traded.weights.sum()), 1.0, atol=1e-5)


@pytest.mark.parametrize("l2_gamma", [0.0, 0.05])
def test_mean_cvar_combinatorial_milp_and_miqp(l2_gamma: float) -> None:
    data, cov_df, mu_ser = _make_synthetic_market(n_assets=6, n_days=90, seed=31)
    spec = CombinatorialConstraintSpec(max_assets=3, min_position=0.10, min_trade=0.10)
    w_prev = pd.Series([0.34, 0.33, 0.33, 0.0, 0.0, 0.0], index=data.assets)

    alloc = MeanCVaRAllocator(
        tickers=data.assets,
        beta=0.90,
        objective=ObjectiveFunction.MIN_CVAR,
        l2_gamma=l2_gamma,
        combinatorial_constraints=spec,
    )
    res = alloc.allocate(
        data, cov_matrix=cov_df, expected_returns=mu_ser, current_weights=w_prev
    )
    assert res.status == "OPTIMAL_CVAR"
    w = res.weights.to_numpy(dtype=float)
    active = np.abs(w) > 1e-6
    assert int(np.sum(active)) <= 3
    assert np.all(w[active] >= 0.10 - 1e-5)
    delta = np.abs(w - w_prev.to_numpy(dtype=float))
    traded = delta > 1e-6
    if np.any(traded):
        assert np.all(delta[traded] >= 0.10 - 1e-5)
    assert res.metadata["backend"] == (
        "milp_native" if l2_gamma == 0.0 else "cvar_mip_oa"
    )


def test_cdar_combinatorial_milp_and_walk_forward_integration() -> None:
    data, cov_df, mu_ser = _make_synthetic_market(n_assets=6, n_days=110, seed=55)
    spec = CombinatorialConstraintSpec(max_assets=3, min_position=0.10)

    cdar_alloc = CDaRAllocator(
        tickers=data.assets,
        beta=0.90,
        weight_bounds=(0.0, 0.70),
        combinatorial_constraints=spec,
    )
    res_cdar = cdar_alloc.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    assert res_cdar.status == "OPTIMAL_CDAR"
    w_cdar = res_cdar.weights.to_numpy(dtype=float)
    active_cdar = np.abs(w_cdar) > 1e-6
    assert int(np.sum(active_cdar)) <= 3
    assert np.all(w_cdar[active_cdar] >= 0.10 - 1e-5)
    assert res_cdar.metadata["backend"] == "cdar_milp"

    # End-to-end WalkForwardEngine integration with Markowitz + cardinality + min_trade
    wf_spec = CombinatorialConstraintSpec(
        max_assets=3, min_position=0.10, min_trade=0.05
    )
    pipe = StrategyPipeline(
        allocator=MarkowitzAllocator(
            tickers=data.assets,
            objective=ObjectiveFunction.MIN_VOLATILITY,
            combinatorial_constraints=wf_spec,
        )
    )
    engine = WalkForwardEngine(
        pipeline=pipe,
        splitter=RollingWindowSplitter(lookback_window=40),
        rebalance_freq="ME",
        track_trial=False,
    )
    bt = engine.run(data)
    w_df = bt.target_weights if bt.target_weights is not None else bt.weights
    assert not w_df.empty
    for _, row in w_df.dropna().iterrows():
        vals = row.to_numpy(dtype=float)
        act = np.abs(vals) > 1e-6
        assert int(np.sum(act)) <= 3
        assert np.all(vals[act] >= 0.10 - 1e-5)


def test_markowitz_combinatorial_max_sharpe_all_cash_fallback() -> None:
    import pyalloq as pq

    data, cov_df, _ = _make_synthetic_market(n_assets=6, n_days=120, seed=11)
    mu_low = pd.Series(-0.02, index=data.assets)
    spec = CombinatorialConstraintSpec(max_assets=3)
    alloc = MarkowitzAllocator(
        tickers=data.assets,
        objective=ObjectiveFunction.MAX_SHARPE,
        combinatorial_constraints=spec,
    )
    res = alloc.allocate(data, cov_matrix=cov_df, expected_returns=mu_low)
    assert res.status == "ALL_CASH_FALLBACK"
    assert np.allclose(res.weights.to_numpy(dtype=float), 0.0)
    assert res.expected_return == data.risk_free_rate
    assert res.volatility == 0.0
    assert res.sharpe_ratio == 0.0

    sample = pq.load_sample_etfs()
    bt = pq.backtest(sample, "max_sharpe", combinatorial_constraints=spec)
    assert not bt.returns.empty
