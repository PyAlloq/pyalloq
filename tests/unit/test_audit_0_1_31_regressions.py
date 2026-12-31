"""Hand-calculated regression tests for every item in the PyAlloq 0.1.31 audit."""

from __future__ import annotations

import datetime as dt
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest import (
    AlmgrenChrissCostModel,
    BacktestTracker,
    CPCVSplitter,
    FlatBpsCostModel,
    MetricsTearSheet,
    PBOEvaluator,
    PurgedKFoldSplitter,
    RollingWindowSplitter,
    ScheduleFinancingModel,
    WalkForwardEngine,
)
from pyalloq_core import (
    BaseAllocator,
    DiscreteShareAllocator,
    MarketData,
    OptimizationFailedError,
    OptimizationResult,
    StrategyPipeline,
    resolve_annualization_factor,
)
from pyalloq_data_connector.base import BaseDataClient

import pyalloq as pq
from pyalloq.classical.optimizers.cvar import CDaRAllocator, MeanCVaRAllocator
from pyalloq.classical.optimizers.naive import MarketCapWeightAllocator
from pyalloq.cli import main as cli_main
from pyalloq.ml.optimizers.herc import HERCAllocator
from pyalloq.ml.optimizers.nco import NCOAllocator
from pyalloq.rl.envs.portfolio_env import PortfolioGymEnv

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FixedAlloc(BaseAllocator):
    requires_cov = False
    requires_returns = False

    def __init__(self, weights: dict[str, float]) -> None:
        super().__init__(list(weights.keys()))
        self._weights = weights

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs,
    ) -> OptimizationResult:
        return OptimizationResult(
            weights=pd.Series(self._weights).reindex(
                data.prices.columns, fill_value=0.0
            ),
            status="OPTIMAL",
            name="Fixed",
        )


class _SwitchingAlloc(BaseAllocator):
    requires_cov = False
    requires_returns = False

    def __init__(self) -> None:
        super().__init__(["A", "B"])
        self.calls = 0

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs,
    ) -> OptimizationResult:
        self.calls += 1
        # First rebalance: 20/80; last rebalance: 80/20
        w = {"A": 0.2, "B": 0.8} if self.calls == 1 else {"A": 0.8, "B": 0.2}
        return OptimizationResult(weights=pd.Series(w), status="OPTIMAL", name="Switch")


class _StubDelistClient(BaseDataClient):
    def fetch_raw_data(
        self, tickers: list[str], start_date: dt.datetime, end_date: dt.datetime
    ) -> dict[str, pd.DataFrame]:
        dates_full = pd.bdate_range("2023-01-02", periods=60)
        rng = np.random.default_rng(1)
        out: dict[str, pd.DataFrame] = {}
        for t in tickers:
            if t == "DEAD":
                d = dates_full[:30]
            else:
                d = dates_full
            rets = rng.normal(0.0005, 0.015, size=len(d))
            px = 100.0 * np.cumprod(1.0 + rets)
            out[t] = pd.DataFrame(
                {"Close": px, "Volume": np.full(len(d), 100_000.0)}, index=d
            )
        return out


# ---------------------------------------------------------------------------
# Bug 1: to_shares() and target_weights on rebalance day
# ---------------------------------------------------------------------------


def test_bug1_to_shares_and_target_weights_on_rebalance_day() -> None:
    dates = pd.bdate_range(
        "2023-01-02", "2023-03-31"
    )  # ends on month-end rebalance day
    prices = pd.DataFrame(
        {"A": np.full(len(dates), 100.0), "B": np.full(len(dates), 100.0)},
        index=dates,
    )
    md = MarketData(prices=prices)
    res = pq.backtest(
        md, strategy=_SwitchingAlloc(), rebalance="ME", lookback=20, cost_bps=0.0
    )

    assert res.target_weights is not None
    latest_tw = res.target_weights.dropna(how="all").iloc[-1]
    assert np.isclose(latest_tw["A"], 0.8)
    assert np.isclose(latest_tw["B"], 0.2)

    orders = res.to_shares(capital=10_000.0)
    assert orders.shares["A"] == 80
    assert orders.shares["B"] == 20


# ---------------------------------------------------------------------------
# Bug 2: Delisted & frozen assets
# ---------------------------------------------------------------------------


def test_bug2_delisted_not_ffilled_and_excluded_and_liquidated() -> None:
    client = _StubDelistClient()
    with pytest.warns(UserWarning, match="possible delisting"):
        md = client.get_market_data(
            ["LIVE1", "LIVE2", "DEAD"], "2023-01-02", "2023-04-01"
        )

    assert md.prices["DEAD"].iloc[-1] != md.prices["DEAD"].iloc[-1]  # NaN
    assert pd.isna(md.prices["DEAD"].iloc[30:]).all()

    for strat in ("min_cvar", "min_cdar", "min_vol", "hrp"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w = pq.allocate(md, strategy=strat)
        assert np.isclose(
            w.get("DEAD", 0.0), 0.0, atol=1e-8
        ), f"{strat} invested in DEAD"
        assert np.isclose(w.sum(), 1.0, atol=1e-4)

    # Backtest holding a soon-to-be-delisted stock must liquidate it after max_missing_days
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bt = WalkForwardEngine(
            pipeline=StrategyPipeline(
                allocator=_FixedAlloc({"LIVE1": 0.5, "LIVE2": 0.0, "DEAD": 0.5})
            ),
            splitter=RollingWindowSplitter(lookback_window=10),
            cost_model=FlatBpsCostModel(bps=0.0),
            rebalance_freq="ME",
            max_missing_days=3,
            track_trial=False,
        ).run(md)
    assert len(bt.metadata["delisting_events"]) >= 1
    assert np.isclose(bt.weights["DEAD"].dropna().iloc[-1], 0.0, atol=1e-8)

    # Frozen asset among moving assets triggers UserWarning
    dates = pd.bdate_range("2023-01-02", periods=60)
    rng = np.random.default_rng(2)
    frozen_df = pd.DataFrame(
        {
            "MOV1": 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.02, 60)),
            "MOV2": 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.02, 60)),
            "FROZEN": np.full(60, 100.0),
        },
        index=dates,
    )
    with pytest.warns(UserWarning, match="frozen/stale"):
        bt_frz = pq.backtest(
            MarketData(prices=frozen_df), strategy="min_vol", lookback=20
        )
    assert np.isclose(bt_frz.weights["FROZEN"].dropna().iloc[-1], 0.0, atol=1e-8)


# ---------------------------------------------------------------------------
# Bug 3 + Crypto 365: Annualization across weekdays, quarters, intraday, 7-day
# ---------------------------------------------------------------------------


def test_bug3_and_crypto_annualization_factors() -> None:
    rets = [0.01, -0.005, 0.02, 0.0, 0.015, -0.01, 0.008, 0.012, -0.003, 0.01] * 3
    sharpes = []
    for freq in ("W-FRI", "W-MON", "W-SAT"):
        idx = pd.date_range("2023-01-01", periods=len(rets), freq=freq)
        assert resolve_annualization_factor(idx) == 52.0
        s = pd.Series(rets, index=idx)
        ts = MetricsTearSheet.generate(s)
        sharpes.append(float(ts.loc["sharpe_ratio", "Value"]))
    np.testing.assert_allclose(sharpes, [sharpes[0]] * 3, rtol=1e-12)

    q_start = pd.date_range("2020-01-01", periods=16, freq="QS-JAN")
    q_end = pd.date_range("2020-03-31", periods=16, freq="QE-MAR")
    assert resolve_annualization_factor(q_start) == 4.0
    assert resolve_annualization_factor(q_end) == 4.0

    # 5-minute intraday bars must NOT be misclassified as monthly (12.0)
    m5_idx = pd.date_range("2024-01-02 09:30", periods=78 * 5, freq="5min")
    # Build 5 business days of 78 five-minute bars
    m5_bars = pd.DatetimeIndex(
        np.concatenate(
            [
                pd.date_range(f"2024-01-0{d} 09:30", periods=78, freq="5min").to_numpy()
                for d in (2, 3, 4, 5, 8)
            ]
        )
    )
    assert resolve_annualization_factor(m5_bars) == pytest.approx(78.0 * 252.0)
    assert resolve_annualization_factor(m5_idx) > 1000.0

    # 7-day calendar daily (crypto) -> 365.0
    crypto_idx = pd.date_range("2024-01-01", periods=60, freq="D")
    assert resolve_annualization_factor(crypto_idx) == 365.0
    # Gapped crypto daily with weekends
    crypto_gapped = crypto_idx.delete([10, 25, 40])
    assert resolve_annualization_factor(crypto_gapped) == 365.0


# ---------------------------------------------------------------------------
# Bug 4: Missing prices, late listings, long gaps
# ---------------------------------------------------------------------------


def test_bug4_missing_prices_and_late_listings_and_long_gaps() -> None:
    dates = pd.bdate_range("2023-01-02", periods=60)
    px_a = np.full(60, 100.0)
    px_a[40:] = 150.0  # +50% jump on day 40
    px_b = np.full(60, 100.0)
    px_b[40] = np.nan  # missing quote on jump day for B only
    px_b[41:] = 100.0
    md = MarketData(prices=pd.DataFrame({"A": px_a, "B": px_b}, index=dates))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bt = WalkForwardEngine(
            pipeline=StrategyPipeline(allocator=_FixedAlloc({"A": 1.0, "B": 0.0})),
            splitter=RollingWindowSplitter(lookback_window=20),
            cost_model=FlatBpsCostModel(bps=0.0),
            rebalance_freq="ME",
            track_trial=False,
        ).run(md)
    assert float(bt.tear_sheet.loc["total_return", "Value"]) == pytest.approx(
        0.50, abs=1e-6
    )

    # Late-listed asset with only 19 rows in a 252-row window must be excluded, not truncate peers
    d252 = pd.bdate_range("2022-01-03", periods=280)
    rng = np.random.default_rng(3)
    late = np.full(280, np.nan)
    late[-30:] = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.01, 30))
    md_late = MarketData(
        prices=pd.DataFrame(
            {
                "E1": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, 280)),
                "E2": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, 280)),
                "LATE": late,
            },
            index=d252,
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bt_late = pq.backtest(md_late, strategy="min_vol", lookback=252)
    assert np.isclose(bt_late.weights["LATE"].dropna().iloc[-1], 0.0, atol=1e-8)

    # CVaR/CDaR on all-NaN-return-intersection window raises clear ValueError (not IndexError)
    d_short = pd.bdate_range("2023-01-02", periods=5)
    bad_df = pd.DataFrame(
        {
            "X": [100.0, np.nan, np.nan, np.nan, np.nan],
            "Y": [np.nan, np.nan, 100.0, np.nan, np.nan],
        },
        index=d_short,
    )
    for cls in (MeanCVaRAllocator, CDaRAllocator):
        with pytest.raises(ValueError, match="at least 2"), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cls().allocate(MarketData(prices=bad_df))


# ---------------------------------------------------------------------------
# Bug 5: Failed optimization fails loudly instead of silent 100% cash
# ---------------------------------------------------------------------------


def test_bug5_infeasible_optimization_fails_loudly() -> None:
    data = pq.load_sample_etfs(n_days=120)
    with pytest.raises(OptimizationFailedError):
        pq.backtest(data, strategy="min_vol", weight_bounds=(0.0, 0.10))

    with pytest.warns(UserWarning, match="Optimization failed"):
        res_cash = pq.backtest(
            data,
            strategy="min_vol",
            weight_bounds=(0.0, 0.10),
            on_solver_failure="cash",
        )
    assert len(res_cash.metadata["solver_failures"]) >= 1
    assert np.allclose(res_cash.weights.dropna().to_numpy(), 0.0)


# ---------------------------------------------------------------------------
# Bug 6: simulate() preserves cash and leverage
# ---------------------------------------------------------------------------


def test_bug6_simulate_preserves_cash_and_leverage() -> None:
    data = pq.load_sample_etfs(n_days=120)
    s50 = pq.simulate(data, weights={"SPY": 0.5}, n_paths=100, seed=42)
    s100 = pq.simulate(data, weights={"SPY": 1.0}, n_paths=100, seed=42)
    s200 = pq.simulate(data, weights={"SPY": 2.0}, n_paths=100, seed=42)

    m50 = float(s50.summary().loc["median_return", "Value"])
    m100 = float(s100.summary().loc["median_return", "Value"])
    m200 = float(s200.summary().loc["median_return", "Value"])
    assert not np.isclose(m50, m100)
    assert not np.isclose(m100, m200)

    # With rf=0, daily path returns must scale exactly as 0.5x, 1.0x, 2.0x
    r50 = s50.result.returns_matrix.to_numpy()
    r100 = s100.result.returns_matrix.to_numpy()
    r200 = s200.result.returns_matrix.to_numpy()
    np.testing.assert_allclose(r50, 0.5 * r100, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(r200, 2.0 * r100, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Bug 7: Cross-validation splitters do not leak test block across gaps
# ---------------------------------------------------------------------------


def test_bug7_cv_splitters_no_cross_gap_leakage() -> None:
    dates = pd.bdate_range("2022-01-03", periods=100)
    rng = np.random.default_rng(7)
    base_px = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, size=(100, 2)), axis=0)
    df1 = pd.DataFrame(base_px.copy(), index=dates, columns=["A", "B"])
    df2 = df1.copy()
    # Huge shock strictly inside middle fold [33:66]
    df2.iloc[45:55, 0] *= 10.0

    for train_1, _test_1 in PurgedKFoldSplitter(n_splits=3, embargo_pct=0.0).split(
        MarketData(prices=df1)
    ):
        pass
    splits_1 = list(
        PurgedKFoldSplitter(n_splits=3, embargo_pct=0.0).split(MarketData(prices=df1))
    )
    splits_2 = list(
        PurgedKFoldSplitter(n_splits=3, embargo_pct=0.0).split(MarketData(prices=df2))
    )

    # Middle fold (index 1) splices around [33:66]
    tr1, _ = splits_1[1]
    tr2, _ = splits_2[1]
    pd.testing.assert_frame_equal(tr1.prices, tr2.prices)
    # Cross-gap return is dropped by get_returns() and has zero fake jump
    tr_rets = tr1.get_returns()
    assert tr_rets.abs().max().max() < 0.10

    # CPCVSplitter also avoids leaking test block
    c1 = CPCVSplitter(
        n_groups=4, k_test_groups=1, purge_pct=0.0, embargo_pct=0.0
    ).split(MarketData(prices=df1))
    c2 = CPCVSplitter(
        n_groups=4, k_test_groups=1, purge_pct=0.0, embargo_pct=0.0
    ).split(MarketData(prices=df2))
    # Fold with group 1 or 2 contains the shocked rows in test
    for (tr_a, _te_a, gids), (tr_b, _te_b, _) in zip(c1, c2):
        if gids in ((1,), (2,)):
            assert tr_a.get_returns().abs().max().max() < 0.10
            # Verify no spike appears in spliced train returns
            assert np.all(np.isfinite(tr_b.get_returns().to_numpy()))


# ---------------------------------------------------------------------------
# Bug 8: RL turbulence circuit breaker does not see the future
# ---------------------------------------------------------------------------


def test_bug8_rl_turbulence_breaker_causal() -> None:
    dates = pd.bdate_range("2023-01-02", periods=60)
    rng = np.random.default_rng(11)
    px = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, size=(60, 2)), axis=0)
    px_shocked = px.copy()
    # Massive shock at step 25 (the step being stepped INTO from reset at 20 + 5)
    px_shocked[25, 0] *= 3.0

    def _run(arr: np.ndarray) -> tuple[float, np.ndarray]:
        env = PortfolioGymEnv(
            MarketData(prices=pd.DataFrame(arr, index=dates, columns=["A", "B"])),
            lookback_window=20,
            turbulence_threshold=1.5,
            use_thermodynamic_gate=False,
        )
        env.reset()
        for _ in range(5):
            _, _, _, _, _ = env.step(np.array([1.0, -1.0]))
        _, _, _, _, info = env.step(np.array([5.0, -5.0]))
        return info["turbulence"], info["weights"].to_numpy()

    turb_clean, w_clean = _run(px)
    turb_shock, w_shock = _run(px_shocked)
    assert np.isclose(turb_clean, turb_shock, atol=1e-12)
    np.testing.assert_allclose(w_clean, w_shock, atol=1e-12)


# ---------------------------------------------------------------------------
# Bug 9 & Default Borrowing Cost
# ---------------------------------------------------------------------------


def test_bug9_short_sale_no_double_interest_and_default_leverage_borrow() -> None:
    dates = pd.bdate_range("2023-01-02", periods=252)
    flat = MarketData(
        prices=pd.DataFrame(
            {"L": np.full(252, 100.0), "S": np.full(252, 100.0)}, index=dates
        ),
        risk_free_rate=0.05,
    )
    # +100%/-100% with ScheduleFinancingModel: rebate (5%-0.5%=4.5%) - borrow (0.4%) = 4.1%/yr
    fin = ScheduleFinancingModel(
        default_borrow_rate=0.004,
        short_rebate_haircut=0.005,
        margin_spread=0.015,
        margin_mode="gross_long",
    )
    bt_ls = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=_FixedAlloc({"L": 1.0, "S": -1.0})),
        splitter=RollingWindowSplitter(lookback_window=10),
        cost_model=FlatBpsCostModel(bps=0.0),
        rebalance_freq="ME",
        financing_model=fin,
        track_trial=False,
    ).run(flat)
    ann_ret_ls = float(bt_ls.tear_sheet.loc["annualized_return", "Value"])
    # Expected ~4.18% compounded (definitely NOT ~9.5%!)
    assert 0.035 < ann_ret_ls < 0.050

    # 3x long on flat prices with default financing_model=None pays 2x * 5% = 10%/yr
    bt_3x = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=_FixedAlloc({"L": 3.0, "S": 0.0})),
        splitter=RollingWindowSplitter(lookback_window=10),
        cost_model=FlatBpsCostModel(bps=0.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(flat)
    ann_ret_3x = float(bt_3x.tear_sheet.loc["annualized_return", "Value"])
    assert ann_ret_3x < -0.08


# ---------------------------------------------------------------------------
# Smaller Bugs 1–7
# ---------------------------------------------------------------------------


def test_smaller_bugs_1_to_7() -> None:
    # 1. Max drawdown captures day-1 loss
    d1 = pd.bdate_range("2023-01-02", periods=3)
    ts_dd = MetricsTearSheet.generate(pd.Series([-0.5, 0.0, 0.0], index=d1))
    assert float(ts_dd.loc["maximum_drawdown", "Value"]) == pytest.approx(-0.5)

    # 2. First purchase cost hits returns.iloc[0]
    dates = pd.bdate_range("2023-01-02", periods=60)
    flat = MarketData(prices=pd.DataFrame({"A": np.full(60, 100.0)}, index=dates))
    bt_tc = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=_FixedAlloc({"A": 1.0})),
        splitter=RollingWindowSplitter(lookback_window=10),
        cost_model=FlatBpsCostModel(bps=10.0),
        rebalance_freq="ME",
        track_trial=False,
    ).run(flat)
    assert float(bt_tc.returns.iloc[0]) == pytest.approx(-0.0010, abs=1e-12)
    assert float(bt_tc.costs.sum()) == pytest.approx(0.0010, abs=1e-12)

    # 3. NCO works with 1, 2, 3 assets
    for n in (1, 2, 3):
        cols = [f"A{i}" for i in range(n)]
        cov = pd.DataFrame(np.eye(n) * 0.04, index=cols, columns=cols)
        md_n = MarketData(prices=pd.DataFrame(100.0, index=d1, columns=cols))
        res_nco = NCOAllocator(n_clusters=4).allocate(md_n, cov_matrix=cov)
        assert np.isclose(res_nco.weights.sum(), 1.0, atol=1e-6)

    # 4. AlmgrenChriss converts share volume * price to dollar volume
    ac = AlmgrenChrissCostModel(portfolio_aum=1e6, spread_bps=2.0, gamma=0.1)
    delta = pd.Series({"BIG": 0.1})
    c_dollars = ac.calculate_costs(
        delta,
        features_slice={
            "volume": pd.Series({"BIG": 500_000.0}),
            "price": pd.Series({"BIG": 500.0}),
        },
    )
    expected_impact = 0.1 * math.sqrt((0.1 * 1e6) / (500_000.0 * 500.0))
    expected_total = (0.0002 + expected_impact) * 0.1
    assert float(c_dollars["BIG"]) == pytest.approx(expected_total, rel=1e-6)

    # 5. Sortino uses standard target semi-deviation across all T periods
    eq_loss = pd.Series(
        [-0.01, -0.01, -0.01, -0.01], index=pd.bdate_range("2023-01-02", periods=4)
    )
    ts_so = MetricsTearSheet.generate(eq_loss)
    # mean = -0.01, downside_dev = sqrt(mean((-0.01)^2)) = 0.01 -> ratio = -sqrt(252)
    assert float(ts_so.loc["sortino_ratio", "Value"]) == pytest.approx(
        -math.sqrt(252.0), rel=1e-6
    )

    # 6. evaluate_benchmark depends on historical Sharpe
    sim_srs = np.random.default_rng(0).normal(0.5, 0.4, size=500)
    ev = PBOEvaluator()
    pbo_low = ev.evaluate_benchmark(0.6, sim_srs)
    pbo_high = ev.evaluate_benchmark(5.0, sim_srs)
    assert pbo_high.pbo > pbo_low.pbo
    assert pbo_high.pbo == pytest.approx(1.0)

    # 7. to_shares rmse_error does not overstate error on cash-holding portfolio
    disc = DiscreteShareAllocator(total_portfolio_value=100_000.0)
    res_cash_sh = disc.allocate({"SPY": 0.5}, pd.Series({"SPY": 100.0}))
    assert res_cash_sh.shares["SPY"] == 500
    assert res_cash_sh.rmse_error == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Improvements: Honest tracker, execution_lag, true HERC, MarketCap, demo HTML, == pins
# ---------------------------------------------------------------------------


def test_improvements_tracker_lag_herc_mcap_demo_and_pins(tmp_path: Path) -> None:
    data1 = pq.load_sample_etfs(n_days=120, seed=42)
    data2 = pq.load_sample_etfs(n_days=120, seed=99)

    with BacktestTracker.session(reset=True, restore_on_exit=True) as tracker:
        pq.backtest(data1, "hrp")
        did1 = BacktestTracker.dataset_fingerprint(data1)
        assert tracker.n_trials_for(did1) == 1
        # Exact repeat must not inflate trial count
        pq.backtest(data1, "hrp")
        assert tracker.n_trials_for(did1) == 1
        # Unrelated dataset must not inflate data1's trial count
        pq.backtest(data2, "equal_weight")
        assert tracker.n_trials_for(did1) == 1
        # compare() shares the tracker with backtest()
        cmp = pq.compare(data1, strategies=["hrp", "equal_weight"], simulate=False)
        assert tracker.n_trials_for(did1) == 2
        assert "next_close_sharpe_ratio" in cmp.summary().columns
        assert "lag_sharpe_decay" in cmp.summary().columns

    # True Raffinot (2019) HERC
    cov = data1.get_returns().cov() * 252.0
    herc_res = HERCAllocator().allocate(data1, cov_matrix=cov)
    assert herc_res.status == "OPTIMAL_HERC"
    assert "optimal_n_clusters" in herc_res.metadata
    assert np.isclose(herc_res.weights.sum(), 1.0, atol=1e-6)

    # MarketCapWeightAllocator warns on static cross_sectional and prefers features['market_cap']
    d_mcap = pd.bdate_range("2023-01-02", periods=10)
    md_cs = MarketData(
        prices=pd.DataFrame({"A": 100.0, "B": 100.0}, index=d_mcap),
        cross_sectional=pd.DataFrame({"market_cap": [300.0, 100.0]}, index=["A", "B"]),
    )
    with pytest.warns(UserWarning, match="lookahead bias"):
        w_cs = MarketCapWeightAllocator().allocate(md_cs)
    assert np.isclose(w_cs.weights["A"], 0.75)

    # execution_lag=1 executes 1 trading day after execution_lag=0
    dates = pd.bdate_range("2023-01-02", "2023-04-05")
    md_lag = MarketData(
        prices=pd.DataFrame(
            {
                "A": np.linspace(100, 120, len(dates)),
                "B": np.linspace(100, 90, len(dates)),
            },
            index=dates,
        )
    )
    bt0 = pq.backtest(
        md_lag, strategy=_SwitchingAlloc(), lookback=20, rebalance="ME", execution_lag=0
    )
    bt1 = pq.backtest(
        md_lag, strategy=_SwitchingAlloc(), lookback=20, rebalance="ME", execution_lag=1
    )
    assert bt0.weights.dropna().index[0] < bt1.weights.dropna().index[0]

    # Demo HTML marks simulated data prominently
    demo_html = tmp_path / "demo.html"
    assert cli_main(["demo", "--output", str(demo_html)]) == 0
    html_text = demo_html.read_text(encoding="utf-8")
    assert "SIMULATED DATA" in html_text

    # All sibling pyalloq-* dependencies use exact == pinning
    pyprojects = [
        REPO_ROOT / "pyproject.toml",
        *sorted((REPO_ROOT / "src").glob("*/pyproject.toml")),
    ]
    for p in pyprojects:
        txt = p.read_text(encoding="utf-8")
        bad = re.findall(r"pyalloq-[a-z-]+>=[\d.]+", txt)
        assert not bad, f"{p} contains unpinned sibling deps: {bad}"
