"""Unit and causality tests for PointInTimeAligner.from_exogenous and ExogenousFeatureBridge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_core import ExogenousDataset, FeatureRole, FeatureScope, MarketData
from pyalloq_features import (
    CausalLeakageAuditor,
    ExogenousFeatureBridge,
    PointInTimeAligner,
)


def _equity_market_data() -> MarketData:
    dates = pd.bdate_range("2024-01-02", "2024-01-19")
    prices = pd.DataFrame(
        {
            "AAPL": np.full(len(dates), 180.0),
            "MSFT": np.full(len(dates), 400.0),
        },
        index=dates,
    )
    return MarketData(prices=prices)


def test_point_in_time_aligner_from_exogenous_and_weekend_calendar_alignment() -> None:
    # Weekend release (Saturday 2024-01-06T12:00Z): must NOT appear on Friday 2024-01-05,
    # and MUST appear on Monday 2024-01-08 (equity 252-day calendar).
    macro_ds = ExogenousDataset(
        data=pd.DataFrame(
            {
                "observation_date": ["2024-01-05"],
                "release_timestamp": ["2024-01-06T12:00:00Z"],
                "funding_stress": [0.42],
            }
        ),
        value_cols=("funding_stress",),
        scope=FeatureScope.MACRO,
        role=FeatureRole.REGIME,
        source="ofr_stfm",
        frequency="daily",
    )
    data = _equity_market_data()
    aligner = PointInTimeAligner.from_exogenous(macro_ds)
    out = aligner.transform(data)

    fri_val = out.features["funding_stress"].loc[
        pd.Timestamp("2024-01-05"), "funding_stress"
    ]
    mon_val = out.features["funding_stress"].loc[
        pd.Timestamp("2024-01-08"), "funding_stress"
    ]
    assert np.isnan(fri_val)
    assert mon_val == pytest.approx(0.42)


def test_exogenous_feature_bridge_macro_and_pit_market_cap_is_causal() -> None:
    macro_ds = ExogenousDataset(
        data=pd.DataFrame(
            {
                "observation_date": ["2024-01-02", "2024-01-09"],
                "release_timestamp": ["2024-01-03T13:00:00Z", "2024-01-10T13:00:00Z"],
                "sofr_rate": [0.0531, 0.0530],
                "sofr_bgcr_spread": [0.0002, 0.0001],
            }
        ),
        value_cols=("sofr_rate", "sofr_bgcr_spread"),
        scope=FeatureScope.MACRO,
        role=FeatureRole.REGIME,
        source="nyfed_markets",
        frequency="daily",
    )
    shares_ds = ExogenousDataset(
        data=pd.DataFrame(
            {
                "observation_date": ["2023-12-31", "2023-12-31"],
                "release_timestamp": ["2024-01-08T22:30:00Z", "2024-01-11T22:30:00Z"],
                "ticker": ["AAPL", "MSFT"],
                "shares_outstanding": [15_000_000_000.0, 7_400_000_000.0],
            }
        ),
        value_cols=("shares_outstanding",),
        scope=FeatureScope.ASSET,
        role=FeatureRole.CONTEXT,
        source="sec_edgar_companyfacts",
        frequency="quarterly",
        ticker_col="ticker",
    )

    data = _equity_market_data()
    bridge = ExogenousFeatureBridge(
        [macro_ds, shares_ds],
        compute_market_cap=True,
    )
    out = bridge.transform(data)

    # Multi-column macro dataset keyed by source name so no macro_pit collision
    assert "nyfed_markets" in out.features
    assert out.feature_metadata["nyfed_markets"].scope == FeatureScope.MACRO

    # AAPL shares filed 2024-01-08 22:30Z (after US 16:00 close on 2024-01-08):
    # invisible on 2024-01-08, visible on 2024-01-09
    assert np.isnan(out.features["market_cap"].loc[pd.Timestamp("2024-01-08"), "AAPL"])
    assert out.features["market_cap"].loc[
        pd.Timestamp("2024-01-09"), "AAPL"
    ] == pytest.approx(15_000_000_000.0 * 180.0)

    # Full causal leakage audit must pass
    report = CausalLeakageAuditor().assert_causal(bridge, data)
    assert report.passed
