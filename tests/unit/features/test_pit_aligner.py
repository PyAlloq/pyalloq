from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope
from pyalloq_features.aligners import EventScheduleAligner, PointInTimeAligner
from pyalloq_features.transformers.mergers import MultiFrequencyFeatureMerger


def _make_daily_md(start: str = "2025-01-06", periods: int = 20) -> MarketData:
    idx = pd.date_range(start, periods=periods, freq="B")
    prices = pd.DataFrame(
        np.tile(100.0 + np.arange(periods)[:, None], (1, 2)),
        index=idx,
        columns=["AAPL", "MSFT"],
    )
    return MarketData(prices=prices)


def test_pit_aligner_macro_bitemporal_revisions_and_staleness() -> None:
    md = _make_daily_md("2025-01-06", periods=15)
    clock = DecisionClock(
        market_close="16:00", tz="America/New_York", availability_lag_minutes=0
    )

    # CPI-like series with a revision for the 2024-12-31 observation date:
    # - Initial print (3.1) released on 2025-01-08 13:30 UTC (before 16:00 ET close)
    # - Revised print (3.4) released on 2025-01-13 22:00 UTC (AFTER 16:00 ET = 21:00 UTC close -> visible 2025-01-14!)
    # - New obs_date 2025-01-15 (2.9) released on 2025-01-20 13:30 UTC
    raw = pd.DataFrame(
        {
            "observation_date": ["2024-12-31", "2024-12-31", "2025-01-15"],
            "release_timestamp": [
                "2025-01-08T13:30:00Z",
                "2025-01-13T22:00:00Z",
                "2025-01-20T13:30:00Z",
            ],
            "cpi_yoy": [3.1, 3.4, 2.9],
        }
    )

    aligner = PointInTimeAligner(
        raw,
        value_cols=["cpi_yoy"],
        clock=clock,
        emit_age=True,
        emit_revision_delta=True,
        max_staleness_days=16.0,
        emit_stale_flag=True,
        role=FeatureRole.MACRO
        if hasattr(FeatureRole, "MACRO")
        else FeatureRole.CONTEXT,
        out_name="cpi_macro",
    )
    out = aligner.transform(md)

    vals = out.features["cpi_macro"]["cpi_yoy"]
    ages = out.features["cpi_macro_age_days"]["cpi_macro_age_days"]
    revs = out.features["cpi_macro_revision_delta"]["cpi_yoy_revision_delta"]
    stale = out.features["cpi_macro_is_stale"]["cpi_macro_is_stale"]

    assert out.infer_feature_scope("cpi_macro") == FeatureScope.MACRO
    # Before 2025-01-08 -> NaN
    assert np.isnan(vals.loc[pd.Timestamp("2025-01-07")])
    # On 2025-01-08 -> 3.1 visible, rev_delta == 0.0
    assert vals.loc[pd.Timestamp("2025-01-08")] == 3.1
    assert revs.loc[pd.Timestamp("2025-01-08")] == 0.0
    # On 2025-01-13 (16:00 ET = 21:00 UTC) -> still 3.1 (revision at 22:00 UTC not visible yet!)
    assert vals.loc[pd.Timestamp("2025-01-13")] == 3.1
    # On 2025-01-14 -> 3.4 visible with revision_delta == +0.3
    assert np.isclose(vals.loc[pd.Timestamp("2025-01-14")], 3.4)
    assert np.isclose(revs.loc[pd.Timestamp("2025-01-14")], 0.3)
    # On 2025-01-17: age from 2024-12-31 (~17.875 days) > 16.0 -> expired to NaN, stale == 1.0
    assert ages.loc[pd.Timestamp("2025-01-17")] > 16.0
    assert np.isnan(vals.loc[pd.Timestamp("2025-01-17")])
    assert stale.loc[pd.Timestamp("2025-01-17")] == 1.0
    # On 2025-01-20 -> new obs_date 2025-01-15 (2.9) becomes fresh, rev_delta == 0.0
    assert vals.loc[pd.Timestamp("2025-01-20")] == 2.9
    assert revs.loc[pd.Timestamp("2025-01-20")] == 0.0
    assert stale.loc[pd.Timestamp("2025-01-20")] == 0.0


def test_pit_aligner_asset_scope_lag_and_future_perturbation_invariance() -> None:
    md = _make_daily_md("2025-01-06", periods=10)
    # Availability lag of 60 minutes: 20:30 UTC release only visible after 21:30 UTC
    clock = DecisionClock(
        market_close="16:00", tz="America/New_York", availability_lag_minutes=60
    )
    raw = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "MSFT"],
            "observation_date": ["2025-01-06", "2025-01-10", "2025-01-07"],
            "release_timestamp": [
                "2025-01-07T20:30:00Z",  # 20:30 + 60m = 21:30 UTC > 21:00 UTC (Jan 7 close) -> visible Jan 8
                "2025-01-14T15:00:00Z",
                "2025-01-08T15:00:00Z",
            ],
            "sue": [1.5, 2.5, -0.8],
        }
    )

    out_base = PointInTimeAligner(
        raw, value_cols="sue", ticker_col="ticker", clock=clock, prefix="fund_"
    ).transform(md)

    assert np.isnan(
        out_base.features["fund_sue"].loc[pd.Timestamp("2025-01-07"), "AAPL"]
    )
    assert out_base.features["fund_sue"].loc[pd.Timestamp("2025-01-08"), "AAPL"] == 1.5
    assert out_base.features["fund_sue"].loc[pd.Timestamp("2025-01-08"), "MSFT"] == -0.8

    # Future perturbation invariance: mutate rows with release_timestamp > cutoff t0
    cutoff = pd.Timestamp("2025-01-10")
    raw_perturbed = raw.copy()
    raw_perturbed.loc[1, "sue"] = 999.0
    raw_perturbed = pd.concat(
        [
            raw_perturbed,
            pd.DataFrame(
                {
                    "ticker": ["MSFT"],
                    "observation_date": ["2025-01-12"],
                    "release_timestamp": ["2025-01-13T12:00:00Z"],
                    "sue": [-50.0],
                }
            ),
        ],
        ignore_index=True,
    )
    out_pert = PointInTimeAligner(
        raw_perturbed,
        value_cols="sue",
        ticker_col="ticker",
        clock=clock,
        prefix="fund_",
    ).transform(md)

    pd.testing.assert_frame_equal(
        out_base.features["fund_sue"].loc[:cutoff],
        out_pert.features["fund_sue"].loc[:cutoff],
    )


def test_event_schedule_aligner_and_merger() -> None:
    md = _make_daily_md("2025-01-06", periods=10)
    events = pd.DataFrame(
        {
            "event_timestamp": ["2025-01-08T19:00:00Z", "2025-01-15T19:00:00Z"],
            "known_from_timestamp": ["2024-12-01T00:00:00Z", "2025-01-13T12:00:00Z"],
        }
    )
    ev_aligner = EventScheduleAligner(
        events,
        known_from_col="known_from_timestamp",
        prefix="fomc",
        post_half_life_days=3.0,
        pre_half_life_days=3.0,
    )
    macro_raw = pd.DataFrame(
        {
            "observation_date": ["2025-01-05"],
            "release_timestamp": ["2025-01-06T12:00:00Z"],
            "spread": [1.2],
        }
    )
    pit_aligner = PointInTimeAligner(macro_raw, value_cols="spread")

    merged = MultiFrequencyFeatureMerger([ev_aligner, pit_aligner]).transform(md)
    assert "fomc_post_decay" in merged.features
    assert "fomc_pre_decay" in merged.future_features
    assert "spread" in merged.features

    # Second FOMC event on 2025-01-15 is only known from 2025-01-13, so on 2025-01-10 it is NOT in future_features!
    days_to_next = merged.future_features["fomc_days_to_next"]["fomc_days_to_next"]
    assert np.isnan(days_to_next.loc[pd.Timestamp("2025-01-10")])
    assert np.isfinite(days_to_next.loc[pd.Timestamp("2025-01-13")])
    # Post decay turns positive after 2025-01-08 19:00 UTC (<= 21:00 UTC close)
    post_dec = merged.features["fomc_post_decay"]["fomc_post_decay"]
    assert post_dec.loc[pd.Timestamp("2025-01-07")] == 0.0
    assert post_dec.loc[pd.Timestamp("2025-01-08")] > 0.9
