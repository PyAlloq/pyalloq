"""Tests verifying frequency-aware annualization across core, backtest, estimators, and Express API."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pyalloq_backtest import (
    FlatBpsCostModel,
    MetricsTearSheet,
    RollingWindowSplitter,
    WalkForwardEngine,
    compute_deflated_sharpe_ratio,
    compute_minimum_track_record_length,
)
from pyalloq_core import MarketData, StrategyPipeline
from pyalloq_core.utils import resolve_annualization_factor

import pyalloq as pq
from pyalloq import (
    EmpiricalCovariance,
    EqualWeightAllocator,
    EWMACovariance,
    EWMAReturnEstimator,
    JamesSteinReturnEstimator,
    LedoitWolfShrinkage,
    MeanHistoricalReturnEstimator,
    RandomMatrixTheoryEstimator,
    SemiCovariance,
)


def test_resolve_annualization_factor_with_holidays_and_cadences() -> None:
    # Regular daily
    daily_idx = pd.bdate_range("2024-01-02", periods=30)
    assert resolve_annualization_factor(daily_idx) == 252.0

    # Holiday-gapped daily (pd.infer_freq returns None)
    gapped_daily = daily_idx.delete([5, 14, 21])
    assert pd.infer_freq(gapped_daily) is None
    assert resolve_annualization_factor(gapped_daily) == 252.0

    # Weekly & holiday-gapped weekly
    weekly_idx = pd.date_range("2024-01-05", periods=25, freq="W-FRI")
    assert resolve_annualization_factor(weekly_idx) == 52.0
    assert resolve_annualization_factor(weekly_idx.delete([4, 12])) == 52.0

    # Monthly (month-end, month-start, irregular month-end)
    monthly_me = pd.date_range("2021-01-31", periods=36, freq="ME")
    monthly_ms = pd.date_range("2021-01-01", periods=36, freq="MS")
    irregular_monthly = monthly_me.delete([6, 18])
    assert resolve_annualization_factor(monthly_me) == 12.0
    assert resolve_annualization_factor(monthly_ms) == 12.0
    assert resolve_annualization_factor(irregular_monthly) == 12.0

    # Quarterly & Annual
    assert (
        resolve_annualization_factor(pd.date_range("2020-03-31", periods=12, freq="QE"))
        == 4.0
    )
    assert (
        resolve_annualization_factor(pd.date_range("2015-12-31", periods=8, freq="YE"))
        == 1.0
    )

    # Non-DatetimeIndex falls back to 252.0 unless explicitly overridden
    int_series = pd.Series([0.01] * 20, index=pd.RangeIndex(20))
    assert resolve_annualization_factor(int_series) == 252.0
    assert resolve_annualization_factor(int_series, "MONTHLY") == 12.0


def test_metrics_tearsheet_and_dsr_monthly_math() -> None:
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    # Constant 1% monthly return over 36 months (3.0 years)
    const_ret = pd.Series(0.01, index=dates)
    ts = MetricsTearSheet.generate(const_ret, risk_free_rate=0.02)

    expected_ann = (1.01**12) - 1.0
    assert np.isclose(
        float(ts.loc["annualized_return", "Value"]), expected_ann, atol=1e-6
    )
    assert np.isclose(
        float(ts.loc["total_return", "Value"]), (1.01**36) - 1.0, atol=1e-6
    )

    # Variable monthly returns -> volatility must scale by sqrt(12), NOT sqrt(252)
    rng = np.random.default_rng(7)
    monthly_rets = pd.Series(
        0.008 + rng.normal(0.0, 0.03, size=60),
        index=pd.date_range("2019-01-31", periods=60, freq="ME"),
    )
    ts_var = MetricsTearSheet.generate(monthly_rets, risk_free_rate=0.02)
    expected_vol = float(monthly_rets.std() * math.sqrt(12.0))
    assert np.isclose(
        float(ts_var.loc["annualized_volatility", "Value"]), expected_vol, atol=1e-8
    )

    # Standalone DSR and MinTRL also auto-infer 12.0 for monthly Series
    dsr_auto, sr0_auto = compute_deflated_sharpe_ratio(
        monthly_rets, n_trials=5, risk_free_rate=0.02
    )
    dsr_12, sr0_12 = compute_deflated_sharpe_ratio(
        monthly_rets, n_trials=5, risk_free_rate=0.02, ann_factor=12.0
    )
    assert np.isclose(dsr_auto, dsr_12)
    assert np.isclose(sr0_auto, sr0_12)

    mtrl_auto = compute_minimum_track_record_length(monthly_rets, risk_free_rate=0.02)
    mtrl_12 = compute_minimum_track_record_length(
        monthly_rets, risk_free_rate=0.02, ann_factor=12.0
    )
    assert np.isclose(mtrl_auto, mtrl_12)


def test_walk_forward_engine_monthly_rf_and_default_splitter() -> None:
    dates = pd.date_range("2015-01-31", periods=96, freq="ME")
    # Two assets growing at exact 1% / month; RF = 6% / yr (= 0.5% / month)
    prices = pd.DataFrame(
        {
            "A": 100.0 * (1.01 ** np.arange(len(dates))),
            "B": 100.0 * (1.01 ** np.arange(len(dates))),
        },
        index=dates,
    )
    md = MarketData(prices=prices, risk_free_rate=0.06)

    # No explicit splitter passed -> engine should auto-pick monthly lookback (not 252!)
    pipe = StrategyPipeline(allocator=EqualWeightAllocator(tickers=["A", "B"]))
    engine = WalkForwardEngine(
        pipeline=pipe,
        cost_model=FlatBpsCostModel(bps=0.0),
        rebalance_freq="ME",
        track_trial=False,
    )
    res = engine.run(md)
    assert not res.returns.empty
    assert res.metadata["ann_factor"] == 12.0
    expected_ann = (1.01**12) - 1.0
    assert np.isclose(
        float(res.tear_sheet.loc["annualized_return", "Value"]), expected_ann, atol=1e-5
    )

    # Monthly cash return check: 0% invested -> portfolio must earn RF / 12 per month
    class ZeroWeightAllocator(EqualWeightAllocator):
        def allocate(self, data, cov_matrix=None, expected_returns=None, **kwargs):
            res_base = super().allocate(data, cov_matrix, expected_returns, **kwargs)
            res_base.weights = pd.Series(0.0, index=data.prices.columns)
            return res_base

    cash_engine = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=ZeroWeightAllocator()),
        splitter=RollingWindowSplitter(lookback_window=12),
        cost_model=FlatBpsCostModel(bps=0.0),
        rebalance_freq="ME",
        track_trial=False,
    )
    cash_res = cash_engine.run(md)
    assert np.allclose(cash_res.returns.to_numpy(), 0.06 / 12.0, atol=1e-12)


def test_monthly_factor_attribution_alpha_recovery() -> None:
    dates = pd.date_range("2012-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(123)
    mkt_rf = pd.Series(rng.normal(0.007, 0.04, size=len(dates)), index=dates)
    smb = pd.Series(rng.normal(0.002, 0.02, size=len(dates)), index=dates)
    hml = pd.Series(rng.normal(0.001, 0.02, size=len(dates)), index=dates)
    ff3 = pd.DataFrame({"Mkt-RF": mkt_rf, "SMB": smb, "HML": hml}, index=dates)

    rf_annual = 0.03
    rf_monthly = rf_annual / 12.0
    # True alpha = 0.002/month = 2.4%/year; beta_Mkt = 1.0, beta_SMB = 0.5, beta_HML = 0.0
    true_monthly_ret = rf_monthly + 0.002 + 1.0 * mkt_rf + 0.5 * smb
    prices = pd.DataFrame(
        {
            "PortA": 100.0 * (1.0 + true_monthly_ret).cumprod(),
            "PortB": 100.0 * (1.0 + true_monthly_ret).cumprod(),
        },
        index=dates,
    )
    md = MarketData(
        prices=prices, features={"ff3_factors": ff3}, risk_free_rate=rf_annual
    )

    report = pq.compare(
        md,
        strategies={"EW": "equal_weight"},
        rebalance="ME",
        lookback=12,
        cost_bps=0.0,
    )
    exp_df = report.factor_exposures("EW")
    # Alpha must be ~0.024 annualized (NOT 0.024 * 21 = 0.504!)
    assert np.isclose(
        float(exp_df.loc["Alpha", "annualized_contribution"]), 0.024, atol=1e-4
    )
    assert np.isclose(float(exp_df.loc["Mkt-RF", "exposure"]), 1.0, atol=1e-4)
    assert np.isclose(float(exp_df.loc["SMB", "exposure"]), 0.5, atol=1e-4)
    assert np.isclose(float(exp_df.loc["HML", "exposure"]), 0.0, atol=1e-4)


def test_classical_estimators_auto_infer_monthly_vs_daily() -> None:
    rng = np.random.default_rng(99)
    n_obs = 60
    rets = rng.normal(0.005, 0.03, size=(n_obs, 4))
    prices_arr = 100.0 * np.cumprod(1.0 + rets, axis=0)

    monthly_md = MarketData(
        prices=pd.DataFrame(
            prices_arr,
            index=pd.date_range("2019-01-31", periods=n_obs, freq="ME"),
            columns=["A", "B", "C", "D"],
        )
    )
    daily_md = MarketData(
        prices=pd.DataFrame(
            prices_arr,
            index=pd.bdate_range("2024-01-02", periods=n_obs),
            columns=["A", "B", "C", "D"],
        )
    )

    for cov_est in (
        LedoitWolfShrinkage(),
        EmpiricalCovariance(),
        EWMACovariance(span=24),
        SemiCovariance(),
        RandomMatrixTheoryEstimator(),
    ):
        cov_m = cov_est.estimate(monthly_md)
        cov_d = cov_est.estimate(daily_md)
        # Same underlying returns matrix -> daily scaled cov must equal monthly * (252 / 12)
        np.testing.assert_allclose(
            cov_d.to_numpy(), cov_m.to_numpy() * (252.0 / 12.0), rtol=1e-6
        )

    for ret_est in (
        EWMAReturnEstimator(span=24),
        MeanHistoricalReturnEstimator(),
    ):
        mu_m = ret_est.estimate(monthly_md)
        mu_d = ret_est.estimate(daily_md)
        np.testing.assert_allclose(
            mu_d.to_numpy(), mu_m.to_numpy() * (252.0 / 12.0), rtol=1e-6
        )

    js_auto_m = JamesSteinReturnEstimator().estimate(monthly_md)
    js_explicit_m = JamesSteinReturnEstimator(frequency="MONTHLY").estimate(monthly_md)
    js_auto_d = JamesSteinReturnEstimator().estimate(daily_md)
    js_explicit_d = JamesSteinReturnEstimator(frequency="DAILY").estimate(daily_md)
    np.testing.assert_allclose(
        js_auto_m.to_numpy(), js_explicit_m.to_numpy(), rtol=1e-12
    )
    np.testing.assert_allclose(
        js_auto_d.to_numpy(), js_explicit_d.to_numpy(), rtol=1e-12
    )
    # Frequency-invariance: daily annualized JS estimate must equal monthly * (252 / 12)
    np.testing.assert_allclose(
        js_auto_d.to_numpy(), js_auto_m.to_numpy() * (252.0 / 12.0), rtol=1e-6
    )

    # Explicit override still wins
    forced_cov = LedoitWolfShrinkage(annualization_factor=252.0).estimate(monthly_md)
    daily_cov = LedoitWolfShrinkage().estimate(daily_md)
    np.testing.assert_allclose(forced_cov.to_numpy(), daily_cov.to_numpy(), rtol=1e-6)


def test_quick_api_monthly_demiguel_49_assets() -> None:
    rng = np.random.default_rng(77)
    n_months = 180
    dates = pd.date_range("2009-01-31", periods=n_months, freq="ME")
    ff5 = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.008, 0.04, size=n_months),
            "SMB": rng.normal(0.002, 0.02, size=n_months),
            "HML": rng.normal(0.002, 0.02, size=n_months),
            "RMW": rng.normal(0.002, 0.015, size=n_months),
            "CMA": rng.normal(0.001, 0.015, size=n_months),
        },
        index=dates,
    )
    betas = rng.normal(0.8, 0.3, size=(49, 5))
    asset_rets = ff5.to_numpy() @ betas.T + rng.normal(0.0, 0.03, size=(n_months, 49))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + asset_rets, axis=0),
        index=dates,
        columns=[f"Ind_{i + 1:02d}" for i in range(49)],
    )
    md = MarketData(prices=prices, features={"ff5_factors": ff5}, risk_free_rate=0.02)

    # Auto-lookback on 180 monthly rows should work out-of-the-box without hitting 252
    bt = pq.backtest(md, strategy="hrp", rebalance="ME")
    assert bt.metadata["ann_factor"] == 12.0

    # DeMiguel 10-year (120-month) lookback works cleanly on 180 monthly rows
    cmp = pq.compare(
        md,
        strategies=["equal_weight", "risk_parity", "hrp", "min_vol"],
        lookback=120,
        rebalance="ME",
    )
    assert len(cmp.summary()) == 4
    exp = cmp.factor_exposures("hrp")
    assert list(exp.index) == ["Alpha", "Mkt-RF", "SMB", "HML", "RMW", "CMA"]


def test_pbo_and_cpcv_frequency_aware_annualization() -> None:
    from pyalloq_backtest.overfitting import CPCVSplitter, PBOEvaluator
    from pyalloq_core.results import BacktestResult

    rng = np.random.default_rng(42)
    n_months = 48
    dates = pd.date_range("2018-01-31", periods=n_months, freq="ME")
    mat = rng.normal(0.008, 0.035, size=(n_months, 4))
    df_monthly = pd.DataFrame(mat, index=dates, columns=["S1", "S2", "S3", "S4"])

    pbo_auto = PBOEvaluator(n_partitions=4).evaluate_cscv(df_monthly)
    pbo_12 = PBOEvaluator(n_partitions=4, ann_factor=12.0).evaluate_cscv(mat)
    pbo_252 = PBOEvaluator(n_partitions=4, ann_factor=252.0).evaluate_cscv(mat)

    assert pbo_auto.historical_sharpe is not None
    assert pbo_12.historical_sharpe is not None
    assert pbo_252.historical_sharpe is not None
    np.testing.assert_allclose(
        pbo_auto.historical_sharpe, pbo_12.historical_sharpe, rtol=1e-12
    )
    np.testing.assert_allclose(pbo_auto.is_sharpes, pbo_12.is_sharpes, rtol=1e-12)
    np.testing.assert_allclose(pbo_auto.oos_sharpes, pbo_12.oos_sharpes, rtol=1e-12)
    np.testing.assert_allclose(
        pbo_auto.historical_sharpe,
        pbo_252.historical_sharpe * math.sqrt(12.0 / 252.0),
        rtol=1e-12,
    )

    # Sequence[BacktestResult] respects metadata["ann_factor"]
    bt_list = [
        BacktestResult(
            name=col,
            returns=df_monthly[col],
            weights=pd.DataFrame(),
            tear_sheet=pd.DataFrame(),
            metadata={"ann_factor": 12.0},
        )
        for col in df_monthly.columns
    ]
    pbo_bt = PBOEvaluator(n_partitions=4).evaluate_cscv(bt_list)
    np.testing.assert_allclose(
        pbo_bt.historical_sharpe, pbo_12.historical_sharpe, rtol=1e-12
    )

    # CPCVSplitter auto-infers 12.0 for monthly returns
    s_monthly = df_monthly["S1"]
    cpcv_res = CPCVSplitter(
        n_groups=4, max_paths=6, random_state=42
    ).scramble_timelines(s_monthly)
    expected_hist_sr = float(
        (s_monthly.mean() / s_monthly.std(ddof=1)) * math.sqrt(12.0)
    )
    assert cpcv_res.historical_sharpe is not None
    np.testing.assert_allclose(cpcv_res.historical_sharpe, expected_hist_sr, rtol=1e-10)
