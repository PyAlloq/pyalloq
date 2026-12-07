from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureScope
from pyalloq_features.diagnostics import CausalLeakageAuditor
from pyalloq_features.transformers import (
    COTPositioningTransformer,
    CreditAndCrossAssetTransformer,
    CrowdingAndFlowTransformer,
    DealerGEXAndOITransformer,
    EventDecayKernelTransformer,
    FundamentalQualityValueTransformer,
    MacroSurpriseTransformer,
    VarianceRiskPremiumTransformer,
    YieldCurveNelsonSiegelTransformer,
)


def _make_base_md(n_days: int = 40) -> MarketData:
    rng = np.random.default_rng(10)
    idx = pd.date_range("2025-01-06", periods=n_days, freq="B")
    assets = ["AAPL", "MSFT"]
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=(n_days, 2)), axis=0)),
        index=idx,
        columns=assets,
    )
    iv = pd.DataFrame(0.28, index=idx, columns=assets)
    return MarketData(prices=prices, features={"implied_vol": iv})


def test_derivatives_vrp_surface_and_dealer_gex_oi() -> None:
    md = _make_base_md(35)
    idx = md.prices.index
    clock = DecisionClock(market_close="16:00", tz="America/New_York")

    # Surface with a leaked future quote_timestamp on day 5 (22:00 UTC > 21:00 UTC close)
    surface_df = pd.DataFrame(
        {
            "date": [idx[5], idx[5], idx[5], idx[5]],
            "ticker": ["AAPL", "AAPL", "AAPL", "AAPL"],
            "tau_years": [0.08, 0.25, 0.50, 1.0],
            "iv": [0.20, 0.24, 0.28, 0.99],  # 1.0y has quote_timestamp after close!
            "quote_timestamp": [
                f"{idx[5].date()}T18:00:00Z",
                f"{idx[5].date()}T19:00:00Z",
                f"{idx[5].date()}T20:00:00Z",
                f"{idx[5].date()}T22:00:00Z",
            ],
        }
    )
    vrp_tf = VarianceRiskPremiumTransformer(
        rv_window=10, surface_df=surface_df, clock=clock
    )
    out_vrp = vrp_tf.transform(md)
    assert "vrp" in out_vrp.features
    assert "iv_rv_ratio" in out_vrp.features
    # The 0.99 IV quote was discarded -> slope is 0.28 - 0.20 == 0.08
    assert np.isclose(out_vrp.features["vol_surface_slope"].loc[idx[5], "AAPL"], 0.08)
    CausalLeakageAuditor().assert_causal(
        VarianceRiskPremiumTransformer(rv_window=10), md, cutoffs=(0.5, 0.75)
    )

    # Dealer GEX & Put/Call OI/Volume ratios (BS gamma fallback when gamma omitted)
    exp_date = idx[10] + pd.Timedelta(days=30)
    chains = pd.DataFrame(
        {
            "date": [idx[10], idx[10], idx[10]],
            "ticker": ["AAPL", "AAPL", "AAPL"],
            "strike": [100.0, 100.0, 105.0],
            "expiration": [exp_date, exp_date, exp_date],
            "option_type": ["call", "put", "call"],
            "open_interest": [1000.0, 400.0, 500.0],
            "volume": [200.0, 100.0, 50.0],
            "iv": [0.25, 0.25, 0.25],
            "quote_timestamp": [
                f"{idx[10].date()}T18:00:00Z",
                f"{idx[10].date()}T18:00:00Z",
                f"{idx[10].date()}T23:00:00Z",  # After close -> discarded!
            ],
        }
    )
    gex_tf = DealerGEXAndOITransformer(chains, clock=clock)
    out_gex = gex_tf.transform(md)
    # Net OI is +1000 call - 400 put -> positive dealer GEX, P/C OI = 400/1000 = 0.4, P/C Vol = 0.5
    assert out_gex.features["dealer_gex"].loc[idx[10], "AAPL"] > 0.0
    assert np.isclose(out_gex.features["put_call_oi_ratio"].loc[idx[10], "AAPL"], 0.4)
    assert np.isclose(out_gex.features["put_call_vol_ratio"].loc[idx[10], "AAPL"], 0.5)


def test_macro_nelson_siegel_credit_and_alfred_surprises() -> None:
    md = _make_base_md(40)
    idx = md.prices.index

    # Exact Nelson-Siegel yields from known (beta0=4.2, beta1=-1.5, beta2=0.8)
    lam = 0.7308
    maturities = {"y3m": 0.25, "y2y": 2.0, "y5y": 5.0, "y10y": 10.0, "y30y": 30.0}
    b0, b1, b2 = 4.2, -1.5, 0.8
    yield_rows = {}
    for col, tau in maturities.items():
        l1 = (1.0 - np.exp(-lam * tau)) / (lam * tau)
        l2 = l1 - np.exp(-lam * tau)
        yield_rows[col] = np.full(len(idx), b0 + b1 * l1 + b2 * l2)
    yields_df = pd.DataFrame(yield_rows, index=idx)

    ns_tf = YieldCurveNelsonSiegelTransformer(yields_df, maturities, decay_lambda=lam)
    out_ns = ns_tf.transform(md)
    yc = out_ns.features["yield_curve"]
    assert out_ns.infer_feature_scope("yield_curve") == FeatureScope.MACRO
    assert np.isclose(yc["ns_level"].iloc[-1], b0, atol=1e-6)
    assert np.isclose(yc["ns_slope"].iloc[-1], b1, atol=1e-6)
    assert np.isclose(yc["ns_curvature"].iloc[-1], b2, atol=1e-6)
    assert np.isclose(
        yc["slope_10y_2y"].iloc[-1],
        yields_df["y10y"].iloc[-1] - yields_df["y2y"].iloc[-1],
        atol=1e-8,
    )

    # Credit & Cross-Asset
    macro_df = pd.DataFrame(
        {
            "hy_oas": np.linspace(3.5, 5.0, len(idx)),
            "ig_oas": np.linspace(1.0, 1.3, len(idx)),
            "copper": np.linspace(4.0, 4.5, len(idx)),
            "gold": np.full(len(idx), 2000.0),
            "dxy": np.linspace(102.0, 105.0, len(idx)),
            "front_future": np.full(len(idx), 72.0),
            "second_future": np.full(len(idx), 70.0),
        },
        index=idx,
    )
    cc_tf = CreditAndCrossAssetTransformer(macro_df, zscore_window=15)
    out_cc = cc_tf.transform(md)
    cc_df = out_cc.features["credit_cross_asset"]
    assert {
        "hy_ig_oas_spread",
        "copper_gold_ratio",
        "dxy_trend_zscore",
        "commodity_roll_yield",
    }.issubset(cc_df.columns)
    assert np.isclose(cc_df["commodity_roll_yield"].iloc[-1], 72.0 / 70.0 - 1.0)
    CausalLeakageAuditor().assert_causal(cc_tf, md, cutoffs=(0.5, 0.75))

    # ALFRED Macro Surprise with bitemporal revision
    surp_df = pd.DataFrame(
        {
            "observation_date": ["2024-12-31", "2024-12-31", "2025-01-31"],
            "release_timestamp": [
                "2025-01-08T13:30:00Z",
                "2025-01-13T22:00:00Z",  # After close -> visible Jan 14
                "2025-02-05T13:30:00Z",
            ],
            "actual": [3.2, 3.6, 2.8],
            "consensus": [3.0, 3.0, 3.1],
        }
    )
    ms_tf = MacroSurpriseTransformer(surp_df, norm_window=10)
    out_ms = ms_tf.transform(md)
    ms_df = out_ms.features["macro_surprise"]
    assert np.isclose(ms_df.loc[pd.Timestamp("2025-01-08"), "surprise"], 0.2)
    assert np.isclose(ms_df.loc[pd.Timestamp("2025-01-13"), "surprise"], 0.2)
    assert np.isclose(ms_df.loc[pd.Timestamp("2025-01-14"), "surprise"], 0.6)
    assert "macro_surprise_age_days" in out_ms.features
    assert "macro_surprise_revision_delta" in out_ms.features


def test_positioning_flows_fundamentals_and_event_decay() -> None:
    md = _make_base_md(30)
    # Jan 6 (Mon), Jan 7 (Tue snapshot) -> Friday Jan 10 15:30 ET release!
    cot_df = pd.DataFrame(
        {
            "observation_date": ["2025-01-07", "2025-01-14"],
            "noncomm_long": [200.0, 250.0],
            "noncomm_short": [100.0, 80.0],
            "comm_long": [150.0, 120.0],
            "comm_short": [220.0, 260.0],
            "open_interest": [1000.0, 1000.0],
        }
    )
    cot_tf = COTPositioningTransformer(cot_df, cot_index_window=15)
    out_cot = cot_tf.transform(md)
    pos = out_cot.features["cot_positioning"]
    # Tuesday snapshot 2025-01-07 must NOT be visible on Wed Jan 8 or Thu Jan 9!
    assert np.isnan(pos.loc[pd.Timestamp("2025-01-08"), "net_spec_pct"])
    assert np.isnan(pos.loc[pd.Timestamp("2025-01-09"), "net_spec_pct"])
    assert np.isclose(pos.loc[pd.Timestamp("2025-01-10"), "net_spec_pct"], 0.10)
    assert "cot_positioning_age_days" in out_cot.features

    # Crowding & Flow
    flow_df = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "MSFT"],
            "observation_date": ["2025-01-05", "2025-01-12", "2025-01-06"],
            "release_timestamp": [
                "2025-01-06T12:00:00Z",
                "2025-01-14T12:00:00Z",
                "2025-01-07T12:00:00Z",
            ],
            "short_interest_pct": [0.02, 0.06, 0.03],
            "days_to_cover": [1.5, 4.2, 2.0],
        }
    )
    flow_tf = CrowdingAndFlowTransformer(flow_df, zscore_window=10)
    out_flow = flow_tf.transform(md)
    assert "flow_short_interest_pct" in out_flow.features
    assert "flow_short_interest_pct_z" in out_flow.features
    assert "flow_short_interest_pct_age_days" in out_flow.features

    # Fundamental Quality, Value & Earnings SUE
    filings_df = pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT"],
            "fiscal_period_end": ["2024-12-31", "2024-12-31"],
            "acceptance_datetime": ["2025-01-15T21:30:00Z", "2025-01-16T14:00:00Z"],
            "fcf": [25.0, 20.0],
            "market_cap": [500.0, 400.0],
            "net_income": [30.0, 22.0],
            "operating_cf": [35.0, 25.0],
            "total_assets": [350.0, 300.0],
            "revenue": [120.0, 90.0],
            "cogs": [65.0, 30.0],
            "working_capital": [40.0, 50.0],
            "retained_earnings": [80.0, 90.0],
            "ebit": [38.0, 28.0],
            "total_liabilities": [200.0, 150.0],
            "eps_actual": [2.40, 3.10],
            "eps_consensus": [2.25, 3.00],
            "eps_std": [0.05, 0.05],
            "rev_up": [12, 8],
            "rev_down": [2, 4],
            "rev_unchanged": [1, 3],
        }
    )
    fund_tf = FundamentalQualityValueTransformer(filings_df)
    out_fund = fund_tf.transform(md)
    # AAPL filed 21:30 UTC on Jan 15 (after 16:00 ET = 21:00 UTC) -> visible Jan 16
    assert np.isnan(
        out_fund.features["fund_fcf_yield"].loc[pd.Timestamp("2025-01-15"), "AAPL"]
    )
    assert np.isclose(
        out_fund.features["fund_fcf_yield"].loc[pd.Timestamp("2025-01-16"), "AAPL"],
        0.05,
    )
    assert np.isclose(
        out_fund.features["fund_sue"].loc[pd.Timestamp("2025-01-16"), "AAPL"],
        3.0,
        atol=1e-5,
    )
    assert "fund_altman_z" in out_fund.features
    assert "fund_revision_breadth" in out_fund.features
    assert "fund_fcf_yield_age_days" in out_fund.features

    # EventDecayKernelTransformer
    ev_tf = EventDecayKernelTransformer(
        {
            "fomc": pd.DataFrame({"event_timestamp": ["2025-01-15T19:00:00Z"]}),
        },
        post_half_life_days=4.0,
        pre_half_life_days=4.0,
    )
    out_ev = ev_tf.transform(md)
    assert "fomc_post_decay" in out_ev.features
    assert "fomc_pre_decay" in out_ev.future_features
    assert (
        out_ev.features["fomc_post_decay"].loc[
            pd.Timestamp("2025-01-15"), "fomc_post_decay"
        ]
        > 0.9
    )
