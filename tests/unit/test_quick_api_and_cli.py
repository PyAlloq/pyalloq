"""Unit tests for the PyAlloq Express API, datasets, presets, CLI, and starter examples."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import pyalloq as pq
from pyalloq import (
    BacktestResult,
    BaseAllocator,
    EqualWeightAllocator,
    HERCAllocator,
    MarketData,
    OptimizationResult,
    QuickBacktestResult,
    QuickComparisonResult,
    QuickSimulationResult,
    ScenarioMarketData,
    StrategyPipeline,
)
from pyalloq.cli import main as cli_main
from pyalloq.presets import STRATEGY_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_market_data_from_prices_and_csv(tmp_path: Path) -> None:
    dates = ["2023-01-04", "2023-01-02", "2023-01-03"]
    df = pd.DataFrame(
        {"AAA": [101.0, 100.0, 100.5], "BBB": [52.0, 50.0, 51.0]},
        index=dates,
    )
    md = MarketData.from_prices(df, sectors={"AAA": "Tech", "BBB": "Bonds"})
    assert isinstance(md.prices.index, pd.DatetimeIndex)
    assert md.prices.index.is_monotonic_increasing
    assert md.assets == ["AAA", "BBB"]
    assert md.cross_sectional is not None
    assert md.cross_sectional.loc["AAA", "sector"] == "Tech"

    csv_path = tmp_path / "prices.csv"
    df.to_csv(csv_path)
    md_csv = pq.from_csv(csv_path, sectors={"AAA": "Tech", "BBB": "Bonds"})
    assert isinstance(md_csv.prices.index, pd.DatetimeIndex)
    assert md_csv.assets == ["AAA", "BBB"]

    with pytest.raises(ValueError, match="non-empty"):
        MarketData.from_prices(pd.DataFrame())


def test_load_sample_etfs_deterministic() -> None:
    d1 = pq.load_sample_etfs(n_days=120, seed=42)
    d2 = pq.load_sample_data(n_days=120, seed=42)
    assert d1.assets == ["SPY", "QQQ", "TLT", "GLD", "EFA", "VNQ"]
    assert d1.prices.shape == (120, 6)
    assert d1.cross_sectional is not None
    assert "sector" in d1.cross_sectional.columns
    pd.testing.assert_frame_equal(d1.prices, d2.prices)

    with pytest.raises(ValueError, match="at least 2"):
        pq.load_sample_etfs(n_days=1)


def test_list_strategies_and_make_pipeline() -> None:
    all_df = pq.list_strategies()
    assert set(all_df["strategy"]) == set(STRATEGY_REGISTRY.keys())
    assert pq.catalog().equals(all_df)

    beg_df = pq.list_strategies(level="beginner")
    assert not beg_df.empty
    assert set(beg_df["level"]) == {"beginner"}

    with pytest.raises(ValueError, match="Unknown level"):
        pq.list_strategies(level="phd")  # type: ignore[arg-type]

    for preset_name in STRATEGY_REGISTRY:
        pipe = pq.make_pipeline(preset_name)
        assert isinstance(pipe, StrategyPipeline)

    custom_pipe = pq.make_pipeline(EqualWeightAllocator())
    assert isinstance(custom_pipe, StrategyPipeline)
    assert pq.make_pipeline(custom_pipe) is custom_pipe

    with pytest.raises(ValueError, match="Unknown strategy preset"):
        pq.make_pipeline("non_existent_strategy")


def test_herc_optional_tickers() -> None:
    data = pq.load_sample_etfs(n_days=90)
    herc = HERCAllocator()
    pipe = pq.make_pipeline(herc)
    weights = pipe.generate_weights(data)
    assert np.isclose(weights.sum(), 1.0, atol=1e-4)
    assert list(weights.index) == data.assets


@pytest.mark.parametrize(
    "preset",
    ["equal_weight", "random", "inverse_vol", "risk_parity", "hrp", "min_vol"],
)
def test_allocate_presets_with_market_data_and_dataframe(preset: str) -> None:
    data = pq.load_sample_etfs(n_days=150)
    w_md = pq.allocate(data, strategy=preset)
    w_df = pq.allocate(data.prices, strategy=preset)
    assert list(w_md.index) == data.assets
    assert np.isclose(w_md.sum(), 1.0, atol=1e-4)
    assert np.all(w_md >= -1e-6)
    pd.testing.assert_series_equal(w_md, w_df, atol=1e-6)


def test_to_shares_from_series_and_optimization_result() -> None:
    data = pq.load_sample_etfs(n_days=60)
    w = pq.allocate(data, strategy="equal_weight")
    orders_series = pq.to_shares(w, data, capital=50_000.0)
    assert orders_series.total_portfolio_value == 50_000.0
    assert orders_series.leftover_cash >= 0.0
    assert sum(orders_series.shares.values()) > 0

    opt_res = OptimizationResult(weights=w, status="OPTIMAL")
    orders_opt = pq.to_shares(opt_res, data.prices, capital=50_000.0)
    assert orders_opt.shares == orders_series.shares


def test_quick_backtest_and_tearsheet(tmp_path: Path) -> None:
    data = pq.load_sample_etfs(n_days=120)
    res = pq.backtest(data, strategy="hrp", rebalance="ME", cost_bps=10.0)
    assert isinstance(res, QuickBacktestResult)
    assert isinstance(res, BacktestResult)
    assert not res.summary().empty
    pd.testing.assert_frame_equal(res.summary(), res["tear_sheet"])

    orders = res.to_shares(capital=100_000.0)
    assert sum(orders.shares.values()) > 0

    html_path = tmp_path / "bt.html"
    html = res.to_html(path=html_path)
    assert html_path.exists()
    assert "<html" in html.lower()

    fig = res.plot()
    assert len(fig.data) > 0

    with pytest.raises(ValueError, match="smaller than the number of price rows"):
        pq.backtest(data, strategy="hrp", lookback=252)


def test_quick_compare_with_custom_allocator(tmp_path: Path) -> None:
    class SimpleInvVol(BaseAllocator):
        requires_cov = False
        requires_returns = False

        def allocate(
            self,
            data: MarketData,
            cov_matrix: pd.DataFrame | None = None,
            expected_returns: pd.Series | None = None,
            **kwargs: Any,
        ) -> OptimizationResult:
            vols = data.prices.pct_change().dropna().std()
            inv = 1.0 / vols.replace(0.0, np.nan).fillna(1.0)
            return OptimizationResult(weights=inv / inv.sum(), status="OPTIMAL")

    data = pq.load_sample_etfs(n_days=120)
    report = pq.compare(
        data,
        strategies={
            "Equal Weight": "equal_weight",
            "HRP": "hrp",
            "Custom InvVol": SimpleInvVol(),
        },
        rebalance="ME",
    )
    assert isinstance(report, QuickComparisonResult)
    summary = report.summary()
    assert list(summary.index) == ["Equal Weight", "HRP", "Custom InvVol"]

    html_path = tmp_path / "cmp.html"
    html = report.to_html(path=html_path)
    assert html_path.exists()
    assert "<html" in html.lower()

    fig = report.plot()
    assert len(fig.data) > 0


def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list", "--level", "beginner"]) == 0
    out_list = capsys.readouterr().out
    assert "risk_parity" in out_list
    assert "multi_period" not in out_list

    demo_html = tmp_path / "demo.html"
    assert cli_main(["demo", "--output", str(demo_html)]) == 0
    assert demo_html.exists()
    out_demo = capsys.readouterr().out
    assert "PyAlloq Offline ETF Demo" in out_demo

    bt_html = tmp_path / "cli_bt.html"
    assert (
        cli_main(
            ["backtest", "--sample", "--strategy", "hrp", "--output", str(bt_html)]
        )
        == 0
    )
    assert bt_html.exists()
    out_bt = capsys.readouterr().out
    assert "Latest Target Weights" in out_bt

    assert cli_main(["backtest"]) == 2


@pytest.mark.parametrize(
    "script_name",
    [
        "01_first_portfolio.py",
        "02_backtest_and_compare.py",
        "03_real_world_constraints.py",
        "04_custom_strategy.py",
    ],
)
def test_beginner_examples_run_offline(script_name: str, tmp_path: Path) -> None:
    script_path = REPO_ROOT / "examples" / script_name
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\n{proc.stderr}"


def test_quickstart_notebook_valid_nbformat() -> None:
    nb_path = REPO_ROOT / "examples" / "00_quickstart.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_quick_fama_french_wrappers_and_factor_exposures(tmp_path: Path) -> None:
    dates = pd.bdate_range("2022-01-03", periods=150)
    rng = np.random.default_rng(11)
    ff5 = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.0004, 0.01, size=len(dates)),
            "SMB": rng.normal(0.0001, 0.005, size=len(dates)),
            "HML": rng.normal(0.0001, 0.005, size=len(dates)),
            "RMW": rng.normal(0.0001, 0.004, size=len(dates)),
            "CMA": rng.normal(0.0001, 0.004, size=len(dates)),
        },
        index=dates,
    )
    asset_rets = ff5.to_numpy()[:, :3] @ rng.normal(0.5, 0.2, size=(3, 4)) + rng.normal(
        0.0, 0.006, size=(len(dates), 4)
    )
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + asset_rets, axis=0),
        index=dates,
        columns=["IndA", "IndB", "IndC", "IndD"],
    )
    mock_md = MarketData(
        prices=prices,
        features={"ff5_factors": ff5},
        risk_free_rate=pd.Series(0.02, index=dates),
    )

    with patch(
        "pyalloq_data_connector.ken_french.KenFrenchClient.get_industry_market_data",
        return_value=mock_md,
    ) as mock_load:
        loaded = pq.load_fama_french_industries(
            10, start="2022-01-03", cache_dir=tmp_path
        )
        assert loaded is mock_md
        mock_load.assert_called_once()

    with patch(
        "pyalloq_data_connector.ken_french.KenFrenchClient.get_factors",
        return_value=ff5.assign(RF=0.02 / 252.0),
    ) as mock_fac:
        fac_df = pq.load_fama_french_factors("ff5", cache_dir=tmp_path)
        assert "RF" in fac_df.columns
        mock_fac.assert_called_once()

    report = pq.compare(
        loaded,
        strategies=["equal_weight", "hrp"],
        rebalance="ME",
    )
    assert report.factor_returns is not None
    assert list(report.factor_returns.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]

    excess_exp = report.factor_exposures("hrp")
    assert list(excess_exp.index) == ["Alpha", "Mkt-RF", "SMB", "HML", "RMW", "CMA"]
    assert {"exposure", "t_stat", "p_value"}.issubset(excess_exp.columns)

    active_exp = report.factor_exposures("hrp", active=True)
    assert list(active_exp.index) == ["Alpha", "Mkt-RF", "SMB", "HML", "RMW", "CMA"]

    with pytest.raises(KeyError, match="Unknown strategy"):
        report.factor_exposures("missing_strategy")


def test_fama_french_scaling_example_offline(tmp_path: Path) -> None:
    script_path = REPO_ROOT / "examples" / "05_fama_french_scaling.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--offline"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"05_fama_french_scaling.py failed:\n{proc.stderr}"
    assert "10 Industry Portfolios" in proc.stdout
    assert "49 Industry Portfolios" in proc.stdout
    assert "49-Industry HRP Fama-French 5-Factor Exposures" in proc.stdout


def test_quick_simulate_scenarios_and_single_strategy(tmp_path: Path) -> None:
    daily = pq.load_sample_etfs(n_days=120)
    scen_1 = pq.simulate(daily, n_paths=50, seed=42)
    scen_2 = pq.simulate(daily, n_paths=50, seed=42)
    assert isinstance(scen_1, ScenarioMarketData)
    assert scen_1.returns.shape == (50, 252, len(daily.assets))
    np.testing.assert_allclose(scen_1.returns, scen_2.returns)

    monthly_dates = pd.date_range("2020-01-31", periods=48, freq="ME")
    monthly_prices = pd.DataFrame(
        100.0
        * np.cumprod(
            1.0 + np.random.default_rng(7).normal(0.005, 0.03, (48, 3)), axis=0
        ),
        index=monthly_dates,
        columns=["A", "B", "C"],
    )
    monthly_md = pq.from_prices(monthly_prices)
    scen_m = pq.simulate(monthly_md, n_paths=30, seed=42)
    assert scen_m.returns.shape == (30, 12, 3)

    sim_res = pq.simulate(daily, strategy="risk_parity", n_paths=40, seed=42)
    assert isinstance(sim_res, QuickSimulationResult)
    summary = sim_res.summary()
    assert list(summary.columns) == ["Value"]
    assert {
        "expected_return",
        "median_return",
        "p10_return",
        "p90_return",
        "cvar_95",
        "median_sharpe",
        "median_max_drawdown",
        "prob_gain",
        "prob_ruin_20pct",
    }.issubset(summary.index)
    fig = sim_res.plot()
    assert len(fig.data) > 0
    html_path = tmp_path / "sim.html"
    html = sim_res.to_html(path=html_path)
    assert html_path.exists()
    assert "<html" in html.lower()

    custom_w = {a: 1.0 / len(daily.assets) for a in daily.assets}
    sim_w = pq.simulate(daily, weights=custom_w, n_paths=40, seed=42)
    assert isinstance(sim_w, QuickSimulationResult)
    assert sim_w.name == "Custom Weights"

    with pytest.raises(ValueError, match="not both"):
        pq.simulate(daily, strategy="risk_parity", weights=custom_w)


def test_quick_compare_defaults_include_random_and_1y_simulation(
    tmp_path: Path,
) -> None:
    data = pq.load_sample_etfs(n_days=120)
    report = pq.compare(data, n_paths=60, simulation_seed=42)
    assert "random" in report.summary().index
    assert report.scenario_results is not None
    assert set(report.scenario_results.keys()) == set(report.summary().index)

    for col in ("sim_median_return", "sim_cvar_95", "sim_prob_gain"):
        assert col in report.summary().columns

    sim_tbl = report.simulation_summary()
    assert sim_tbl.index.name == "Strategy"
    assert list(sim_tbl.index) == list(report.summary().index)
    assert {
        "median_return",
        "mean_return",
        "p10_return",
        "p90_return",
        "cvar_95",
        "median_max_drawdown",
        "prob_gain",
        "median_sharpe",
    }.issubset(sim_tbl.columns)

    html_path = tmp_path / "comparison_report.html"
    html = report.to_html(path=html_path)
    assert html_path.exists()
    assert "1Y" in html
    assert "Sim Median" in html

    no_sim = pq.compare(data, simulate=False)
    assert no_sim.scenario_results is None
    with pytest.raises(ValueError, match="No simulation results available"):
        no_sim.simulation_summary()


def test_max_sharpe_all_cash_simulate_compare_and_tearsheet_no_warnings(
    tmp_path: Path,
) -> None:
    import warnings

    data_252 = pq.load_sample_etfs(n_days=252)
    sim_cash = pq.simulate(data_252, strategy="max_sharpe", n_paths=40, seed=42)
    assert isinstance(sim_cash, QuickSimulationResult)
    assert np.allclose(sim_cash.weights.to_numpy(dtype=float), 0.0)
    assert np.isclose(float(sim_cash.summary().loc["expected_return", "Value"]), 0.0)
    html_sim = sim_cash.to_html(path=tmp_path / "sim_cash.html")
    assert "<html" in html_sim.lower()

    data_rf = pq.from_prices(data_252.prices, risk_free_rate=0.04)
    sim_rf = pq.simulate(data_rf, strategy="max_sharpe", n_paths=20, seed=42)
    expected_term = (1.0 + 0.04 / 252.0) ** 252 - 1.0
    assert np.isclose(
        float(sim_rf.summary().loc["expected_return", "Value"]),
        expected_term,
        atol=1e-6,
    )

    data_500 = pq.load_sample_etfs(n_days=500)
    data_756 = pq.load_sample_etfs()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        bt_html = pq.backtest(data_500, "max_sharpe").to_html(
            path=tmp_path / "bt_cash.html"
        )
        bt_html_low = bt_html.lower()
        assert "<html" in bt_html_low
        if "effective bets" in bt_html_low:
            assert "inf" not in bt_html_low.split("effective bets", maxsplit=1)[1][:60]

        cmp_res = pq.compare(
            data_756, strategies=["equal_weight", "max_sharpe"], n_paths=40
        )
        assert "max_sharpe" in cmp_res.summary().index


def test_quick_api_custom_weights_allocate_backtest_compare_and_simulate(
    tmp_path: Path,
) -> None:
    data = pq.load_sample_etfs(n_days=120)

    pipe = pq.make_pipeline({"SPY": 0.6, "TLT": 0.4})
    assert isinstance(pipe.allocator, pq.CustomWeightAllocator)

    # Cash allocation (sum = 0.8) preserved cleanly through StrategyPipeline
    w_cash = pq.allocate(data, {"SPY": 0.5, "TLT": 0.3})
    assert np.isclose(w_cash["SPY"], 0.5)
    assert np.isclose(w_cash["TLT"], 0.3)
    assert np.isclose(w_cash.sum(), 0.8)

    bt = pq.backtest(data, {"SPY": 0.6, "TLT": 0.4}, rebalance="ME")
    assert isinstance(bt, QuickBacktestResult)
    assert not bt.summary().empty

    bt_norm = pq.backtest(
        data, {"SPY": 3.0, "TLT": 2.0}, rebalance="ME", normalize=True
    )
    valid_tw = bt_norm.target_weights.dropna(how="all")
    assert np.isclose(valid_tw.iloc[-1]["SPY"], 0.6)
    assert np.isclose(valid_tw.iloc[-1]["TLT"], 0.4)

    report = pq.compare(
        data,
        strategies={
            "My 60/40": {"SPY": 0.6, "TLT": 0.4},
            "Custom 80/20": pq.CustomWeightAllocator(
                {"SPY": 0.8, "TLT": 0.2}, name="80/20"
            ),
            "Risk Parity": "risk_parity",
            "Equal Weight": "equal_weight",
        },
        n_paths=40,
    )
    assert list(report.summary().index) == [
        "My 60/40",
        "Custom 80/20",
        "Risk Parity",
        "Equal Weight",
    ]
    sim_tbl = report.simulation_summary()
    assert list(sim_tbl.index) == list(report.summary().index)

    html = report.to_html(path=tmp_path / "custom_cmp.html")
    assert "<html" in html.lower()
    fig = report.plot()
    assert len(fig.data) > 0

    seq_report = pq.compare(
        data,
        strategies=[
            pq.CustomWeightAllocator({"SPY": 0.6, "TLT": 0.4}, name="My60_40"),
            "equal_weight",
        ],
        simulate=False,
    )
    assert list(seq_report.summary().index) == ["My60_40", "equal_weight"]

    sim_res = pq.simulate(data, strategy={"SPY": 0.6, "TLT": 0.4}, n_paths=30)
    assert isinstance(sim_res, QuickSimulationResult)
    assert np.isclose(sim_res.weights["SPY"], 0.6)
    assert np.isclose(sim_res.weights["TLT"], 0.4)


def test_quick_backtest_to_shares_ends_on_month_end_rebalance_day() -> None:
    dates = pd.bdate_range("2023-01-02", "2023-03-31")
    n = len(dates)
    prices = pd.DataFrame(
        {
            "A": 100.0 * (1.005 ** np.arange(n)),
            "B": 100.0 * (0.995 ** np.arange(n)),
        },
        index=dates,
    )
    md = MarketData(prices=prices)
    sched = pd.DataFrame(
        {"A": [0.2, 0.2, 0.8], "B": [0.8, 0.8, 0.2]},
        index=pd.to_datetime(["2023-01-31", "2023-02-28", "2023-03-31"]),
    )
    strat = pq.CustomWeightAllocator(sched, name="ScheduledSwitch")

    res = pq.backtest(md, strategy=strat, rebalance="ME", lookback=20, cost_bps=0.0)
    assert res.target_weights is not None
    assert np.isclose(res.target_weights.iloc[-1]["A"], 0.8)
    assert np.isclose(res.target_weights.iloc[-1]["B"], 0.2)
    # weights.iloc[-1] stores the old drifted weights entering the rebalance day
    assert res.weights.iloc[-1]["A"] < 0.35

    orders = res.to_shares(capital=10_000.0)
    expected_from_target = pq.to_shares(
        res.target_weights.iloc[-1], md, capital=10_000.0
    )
    stale_from_held = pq.to_shares(res.weights.iloc[-1], md, capital=10_000.0)
    assert orders.shares == expected_from_target.shares
    assert orders.shares != stale_from_held.shares

    # Same contract holds under execution_lag=1
    res_lag = pq.backtest(
        md,
        strategy=strat,
        rebalance="ME",
        lookback=20,
        cost_bps=0.0,
        execution_lag=1,
    )
    assert res_lag.target_weights is not None
    orders_lag = res_lag.to_shares(capital=10_000.0)
    assert orders_lag.shares == expected_from_target.shares


def test_quick_backtest_to_shares_ends_between_rebalances() -> None:
    from pyalloq_backtest import (
        FlatBpsCostModel,
        RollingWindowSplitter,
        WalkForwardEngine,
    )

    # Subcase A: data ends mid-month (2023-03-15) under pq.backtest(..., rebalance="ME").
    # WalkForwardEngine's resample("ME").last() treats the partial month's last trading day
    # as a rebalance date, so target_weights.iloc[-1] holds the new 2023-03-15 target while
    # weights.iloc[-1] still holds the drifted Feb 28 allocation.
    dates = pd.bdate_range("2023-01-02", "2023-03-15")
    n = len(dates)
    prices = pd.DataFrame(
        {
            "A": 100.0 * (1.02 ** np.arange(n)),
            "B": 100.0 * (0.98 ** np.arange(n)),
        },
        index=dates,
    )
    md = MarketData(prices=prices)
    sched_mid = pd.DataFrame(
        {"A": [0.2, 0.2, 0.8], "B": [0.8, 0.8, 0.2]},
        index=pd.to_datetime(["2023-01-31", "2023-02-28", "2023-03-15"]),
    )
    res_mid = pq.backtest(
        md,
        strategy=pq.CustomWeightAllocator(sched_mid, name="MidMonthSwitch"),
        rebalance="ME",
        lookback=20,
        cost_bps=0.0,
    )
    assert res_mid.target_weights is not None
    assert np.isclose(res_mid.target_weights.iloc[-1]["A"], 0.8)
    assert res_mid.weights.iloc[-1]["A"] < 0.4

    orders_mid = res_mid.to_shares(capital=10_000.0)
    assert (
        orders_mid.shares
        == pq.to_shares(res_mid.target_weights.iloc[-1], md, capital=10_000.0).shares
    )
    assert (
        orders_mid.shares
        != pq.to_shares(res_mid.weights.iloc[-1], md, capital=10_000.0).shares
    )

    # Subcase B: true between-rebalances (no rebalance occurs on the final day 2023-03-15).
    # target_weights is forward-filled at 50/50 from 2023-02-28 while held weights drift strongly.
    class _CutoffSplitter(RollingWindowSplitter):
        def split(self, data: MarketData, rebalance_dates: pd.DatetimeIndex):  # type: ignore[override]
            cutoff = pd.Timestamp("2023-02-28")
            capped = rebalance_dates[rebalance_dates <= cutoff]
            yield from super().split(data, capped)

    pipe = pq.make_pipeline({"A": 0.5, "B": 0.5})
    bt_raw = WalkForwardEngine(
        pipeline=pipe,
        splitter=_CutoffSplitter(lookback_window=20),
        cost_model=FlatBpsCostModel(bps=0.0),
        rebalance_freq="ME",
    ).run(md)
    qres = QuickBacktestResult(
        name="EqualCut",
        returns=bt_raw.returns,
        weights=bt_raw.weights,
        tear_sheet=bt_raw.tear_sheet,
        target_weights=bt_raw.target_weights,
        turnover=bt_raw.turnover,
        costs=bt_raw.costs,
        pipeline=pipe,
        market_data=md,
    )
    assert qres.target_weights is not None
    assert np.isclose(qres.target_weights.iloc[-1]["A"], 0.5)
    assert qres.weights.iloc[-1]["A"] > 0.58

    orders_between = qres.to_shares(capital=10_000.0)
    assert (
        orders_between.shares
        == pq.to_shares(qres.target_weights.iloc[-1], md, capital=10_000.0).shares
    )
    assert (
        orders_between.shares
        != pq.to_shares(qres.weights.iloc[-1], md, capital=10_000.0).shares
    )

    # Subcase C: fallback to weights when target_weights is None, and ValueError when both empty
    qres_fallback = QuickBacktestResult(
        name="Fallback",
        returns=bt_raw.returns,
        weights=bt_raw.weights,
        tear_sheet=bt_raw.tear_sheet,
        target_weights=None,
        market_data=md,
    )
    assert (
        qres_fallback.to_shares(capital=10_000.0).shares
        == pq.to_shares(
            bt_raw.weights.dropna(how="all").iloc[-1], md, capital=10_000.0
        ).shares
    )

    empty_df = pd.DataFrame(np.nan, index=dates[:3], columns=["A", "B"])
    qres_empty = QuickBacktestResult(
        name="Empty",
        returns=pd.Series(dtype=float),
        weights=empty_df,
        tear_sheet=pd.DataFrame(),
        target_weights=empty_df,
        market_data=md,
    )
    with pytest.raises(ValueError, match="No valid weights"):
        qres_empty.to_shares(capital=10_000.0)
