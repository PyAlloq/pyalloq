"""Unit tests for Markowitz linear borrow_rates and CentralBookOptimizer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import RollingWindowSplitter, WalkForwardEngine
from pyalloq_core import (
    BaseAllocator,
    CombinatorialConstraintSpec,
    MarketData,
    ObjectiveFunction,
    OptimizationResult,
    StrategyPipeline,
)

from pyalloq import CentralBookOptimizer, MarkowitzAllocator


class _StaticPodAllocator(BaseAllocator):
    requires_cov = False
    requires_returns = False

    def __init__(self, weights_map: dict[str, float], name: str = "StaticPod") -> None:
        super().__init__(list(weights_map.keys()))
        self._weights = weights_map
        self._name = name

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        return OptimizationResult(
            name=self._name,
            weights=pd.Series(self._weights),
            status="OPTIMAL",
        )


def _make_market(
    n_days: int = 120, seed: int = 101
) -> tuple[MarketData, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    spy_r = rng.normal(0.0005, 0.01, size=n_days)
    betas = np.array([1.2, 0.9, 1.1, 0.8, 1.0])
    alphas = np.array([0.0010, 0.0006, -0.0008, -0.0008, 0.0])
    idio = rng.normal(0.0, 0.006, size=(n_days, 5))
    idio[:, 4] = 0.0  # Asset 4 ("SPY") is exact market factor
    rets = alphas[None, :] + np.outer(spy_r, betas) + idio
    assets = ["A1", "A2", "HTB", "GC", "SPY"]
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets
    )
    ret_df = prices.pct_change().dropna()
    cov_df = ret_df.cov() * 252.0
    mu_ser = ret_df.mean() * 252.0
    borrow_feat = pd.DataFrame(
        {"A1": 0.004, "A2": 0.004, "HTB": 0.35, "GC": 0.004, "SPY": 0.003},
        index=dates,
    )
    data = MarketData(
        prices=prices,
        features={"borrow_rates": borrow_feat},
        risk_free_rate=0.02,
        risk_aversion=2.0,
    )
    return data, cov_df, mu_ser


@pytest.mark.parametrize(
    "objective",
    [
        ObjectiveFunction.MAX_RETURN,
        ObjectiveFunction.MAX_SHARPE,
        ObjectiveFunction.EFFICIENT_RETURN,
        ObjectiveFunction.EFFICIENT_RISK,
    ],
)
def test_markowitz_borrow_rates_continuous_and_feature_lookup(
    objective: ObjectiveFunction,
) -> None:
    data, cov_df, _ = _make_market(n_days=100, seed=12)
    assets = ["A1", "A2", "HTB", "GC"]
    cov_sub = cov_df.loc[assets, assets]
    # Identical negative expected return for HTB and GC so GC is strictly preferred for shorting
    mu_ser = pd.Series({"A1": 0.16, "A2": 0.14, "HTB": -0.10, "GC": -0.10})
    sub_data = MarketData(
        prices=data.prices[assets],
        features={"borrow_rates": data.features["borrow_rates"][assets]},
        risk_free_rate=0.02,
        risk_aversion=2.0,
    )

    kwargs_obj: dict[str, Any] = {}
    if objective == ObjectiveFunction.EFFICIENT_RETURN:
        kwargs_obj["target_return"] = 0.06
    elif objective == ObjectiveFunction.EFFICIENT_RISK:
        kwargs_obj["target_volatility"] = 0.25

    alloc_no_borrow = MarkowitzAllocator(
        tickers=assets,
        objective=objective,
        market_neutral=True,
        max_leverage=1.0,
        weight_bounds=(-0.5, 0.5),
        **kwargs_obj,
    )
    alloc_htb = MarkowitzAllocator(
        tickers=assets,
        objective=objective,
        market_neutral=True,
        max_leverage=1.0,
        weight_bounds=(-0.5, 0.5),
        borrow_rate_feature_key="borrow_rates",
        **kwargs_obj,
    )

    res_free = alloc_no_borrow.allocate(
        sub_data, cov_matrix=cov_sub, expected_returns=mu_ser
    )
    res_htb = alloc_htb.allocate(sub_data, cov_matrix=cov_sub, expected_returns=mu_ser)

    assert "OPTIMAL" in res_free.status
    assert "OPTIMAL" in res_htb.status
    # Expensive 35% HTB short must be avoided in favor of 40 bps GC short
    assert (
        abs(float(res_htb.weights["HTB"])) < abs(float(res_free.weights["HTB"])) + 1e-6
    )
    assert float(res_htb.weights["GC"]) <= float(res_htb.weights["HTB"]) + 1e-4
    assert "annualized_borrow_drag" in res_htb.metadata
    expected_drag = float(
        np.dot(
            np.array([0.004, 0.004, 0.35, 0.004]),
            np.maximum(0.0, -res_htb.weights.to_numpy(dtype=float)),
        )
    )
    assert res_htb.metadata["annualized_borrow_drag"] == pytest.approx(
        expected_drag, abs=1e-6
    )


@pytest.mark.parametrize(
    "objective",
    [ObjectiveFunction.MAX_RETURN, ObjectiveFunction.MAX_SHARPE],
)
def test_markowitz_borrow_rates_with_combinatorial_constraints(
    objective: ObjectiveFunction,
) -> None:
    data, cov_df, _ = _make_market(n_days=90, seed=17)
    assets = ["A1", "A2", "HTB", "GC"]
    cov_sub = cov_df.loc[assets, assets]
    mu_ser = pd.Series({"A1": 0.16, "A2": 0.14, "HTB": -0.10, "GC": -0.10})
    sub_data = MarketData(
        prices=data.prices[assets], risk_free_rate=0.02, risk_aversion=2.0
    )

    alloc = MarkowitzAllocator(
        tickers=assets,
        objective=objective,
        market_neutral=True,
        max_leverage=1.0,
        weight_bounds=(-0.5, 0.5),
        combinatorial_constraints=CombinatorialConstraintSpec(
            max_assets=3, min_position=0.10
        ),
        borrow_rates={"A1": 0.004, "A2": 0.004, "HTB": 0.40, "GC": 0.004},
    )
    res = alloc.allocate(sub_data, cov_matrix=cov_sub, expected_returns=mu_ser)
    assert "OPTIMAL" in res.status
    w = res.weights.to_numpy(dtype=float)
    assert int(np.sum(np.abs(w) > 1e-6)) <= 3
    # HTB should not be shorted given equal -10% return and 40% borrow fee
    assert float(res.weights["HTB"]) >= -1e-5
    assert float(res.weights["GC"]) < -0.10 + 1e-5


def test_central_book_crossing_crowding_throttle_and_factor_hedge() -> None:
    data, cov_df, mu_ser = _make_market(n_days=140, seed=99)

    # Pod 1 & Pod 2 are nearly identical (crowded); Pod 3 trades opposite on A1/A2/HTB -> crossing!
    pod_a = _StaticPodAllocator(
        {"A1": 0.60, "A2": 0.30, "HTB": -0.20, "GC": 0.10, "SPY": 0.0}, "PodA"
    )
    pod_b = _StaticPodAllocator(
        {"A1": 0.58, "A2": 0.28, "HTB": -0.18, "GC": 0.10, "SPY": 0.0}, "PodB"
    )
    pod_c = _StaticPodAllocator(
        {"A1": -0.50, "A2": -0.20, "HTB": 0.30, "GC": 0.20, "SPY": 0.0}, "PodC"
    )

    cb = CentralBookOptimizer(
        pods={"alpha": pod_a, "beta": pod_b, "contrarian": pod_c},
        pod_capital_weights={"alpha": 1 / 3, "beta": 1 / 3, "contrarian": 1 / 3},
        crowding_penalty=2.0,
        overlap_threshold=0.10,
        renormalize_after_throttle=False,
        crossing_cost_bps=10.0,
        hedge_instruments=["SPY"],
        target_factor_exposure=0.0,
        factor_tolerance=0.02,
    )
    res = cb.allocate(data, cov_matrix=cov_df, expected_returns=mu_ser)
    assert res.status == "OPTIMAL_CENTRAL_BOOK"

    # 1. Crowding throttle penalized crowded pods (alpha, beta) much more than contrarian pod
    mults = res.metadata["pod_throttle_multipliers"]
    assert mults["alpha"] < mults["contrarian"]
    assert mults["beta"] < mults["contrarian"]
    assert (
        res.metadata["effective_pod_weights"]["contrarian"]
        > res.metadata["effective_pod_weights"]["alpha"]
    )

    # 2. Internal crossing savings are strictly positive and recorded in crossing_ledger_df
    assert res.metadata["internal_position_netting"] > 0.2
    assert res.metadata["internal_crossing_turnover_saved"] > 0.2
    assert res.metadata["estimated_crossing_savings_bps"] == pytest.approx(
        res.metadata["internal_crossing_turnover_saved"] * 10.0
    )
    assert len(cb.crossing_ledger_df) == 1

    # 3. SPY hedge neutralized book-level market beta near 0.0 while keeping pre-hedge beta non-zero
    pre_beta = abs(res.metadata["pre_hedge_factor_exposure"]["beta_SPY"])
    post_beta = abs(res.metadata["post_hedge_factor_exposure"]["beta_SPY"])
    assert pre_beta > 0.05
    assert post_beta <= 0.02 + 1e-6
    assert abs(res.metadata["hedge_weights"]["SPY"]) > 0.01

    # 4. WalkForwardEngine integration runs smoothly across multiple rebalances
    bt = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=cb),
        splitter=RollingWindowSplitter(lookback_window=60),
        rebalance_freq="ME",
        track_trial=False,
    ).run(data)
    assert not bt.returns.empty
    assert len(cb.crossing_ledger_df) >= 2
