from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from pyalloq_agents.config import DecisionClock as AgentsDecisionClock
from pyalloq_core import (
    CausalityClock,
    CovariateMode,
    DecisionClock,
    FeatureMeta,
    FeatureRole,
    FeatureScope,
    MarketData,
    RelationalTensor,
)
from scipy import sparse


def test_decision_clock_promoted_and_reexported() -> None:
    assert DecisionClock is AgentsDecisionClock
    clock = DecisionClock(
        market_close="16:00", tz="America/New_York", availability_lag_minutes=15
    )
    assert isinstance(clock, CausalityClock)

    # Midnight date resolves to 16:00 ET (21:00 UTC in January EST)
    dec_utc = clock.resolve_decision_time(pd.Timestamp("2025-01-15"))
    assert dec_utc == dt.datetime(2025, 1, 15, 21, 0, tzinfo=dt.UTC)

    # Published at 20:45 UTC + 15m lag == 21:00 UTC -> visible
    assert clock.is_visible("2025-01-15T20:45:00Z", dec_utc) is True
    # Published at 20:46 UTC + 15m lag == 21:01 UTC -> NOT visible
    assert clock.is_visible("2025-01-15T20:46:00Z", dec_utc) is False


def test_relational_tensor_asof_slice_dense_and_reindex() -> None:
    assets = ("AAPL", "MSFT", "NVDA")
    t1 = pd.Timestamp("2025-01-02")
    t2 = pd.Timestamp("2025-01-10")
    m1 = np.array([[1.0, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 1.0]])
    m2 = sparse.csr_matrix([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])

    rt = RelationalTensor({t2: m2, t1: m1}, assets=assets, name="corr")
    assert len(rt) == 2
    assert list(rt.timestamps) == [t1, t2]

    # Before first snapshot -> KeyError
    with pytest.raises(KeyError):
        rt.at(pd.Timestamp("2025-01-01"))

    # As-of lookup between t1 and t2 returns m1
    np.testing.assert_allclose(rt.at(pd.Timestamp("2025-01-06")), m1)
    # Exact missing raises KeyError
    with pytest.raises(KeyError):
        rt.at(pd.Timestamp("2025-01-06"), mode="exact")
    # At t2 returns dense m2
    np.testing.assert_allclose(rt.at(t2), m2.toarray())

    # slice_time preserves last prior snapshot for causal carry-forward & drops future
    sliced = rt.slice_time(
        end_date=pd.Timestamp("2025-01-08"),
        start_date=pd.Timestamp("2025-01-05"),
    )
    assert list(sliced.timestamps) == [t1]
    np.testing.assert_allclose(sliced.at(pd.Timestamp("2025-01-06")), m1)

    # to_dense materializes causally
    idx = pd.date_range("2025-01-01", "2025-01-12", freq="D")
    dense = rt.to_dense(idx, dtype=np.float32)
    assert dense.shape == (len(idx), 3, 3)
    np.testing.assert_allclose(dense[0], 0.0)  # 2025-01-01 before first snapshot
    np.testing.assert_allclose(dense[1], m1.astype(np.float32))  # 2025-01-02
    np.testing.assert_allclose(dense[9], m2.toarray().astype(np.float32))  # 2025-01-10

    # Memory guard
    with pytest.raises(MemoryError):
        rt.to_dense(idx, max_bytes=16)

    # Reindex assets
    reindexed = rt.reindex_assets(["NVDA", "AAPL", "GOOG"])
    mat_t1 = reindexed.at(t1)
    assert mat_t1.shape == (3, 3)
    assert mat_t1[0, 0] == 1.0  # NVDA
    assert mat_t1[0, 1] == 0.0  # NVDA-AAPL
    assert mat_t1[2, 2] == 0.0  # GOOG missing


def test_market_data_metadata_relational_validation_and_covariates() -> None:
    idx = pd.date_range("2025-01-01", periods=10, freq="B")
    assets = ["A", "B", "C"]
    prices = pd.DataFrame(100.0, index=idx, columns=assets)

    # Macro feature with 3 columns (same col count as assets, different names -> MACRO)
    macro_df = pd.DataFrame(
        {"vix": np.linspace(15, 25, 10), "slope": 0.5, "hy_oas": 3.2},
        index=idx,
    )
    asset_df = pd.DataFrame(1.0, index=idx, columns=assets)
    rel = RelationalTensor(
        {idx[0]: np.eye(3), idx[5]: np.full((3, 3), 0.5)},
        assets=assets,
        name="adj",
    )
    meta = {
        "macro_factors": FeatureMeta(
            name="macro_factors",
            scope=FeatureScope.MACRO,
            role=FeatureRole.REGIME,
        ),
        "mom": FeatureMeta(
            name="mom",
            scope=FeatureScope.ASSET,
            role=FeatureRole.ALPHA,
        ),
    }

    md = MarketData(
        prices=prices,
        features={"macro_factors": macro_df, "mom": asset_df},
        feature_metadata=meta,
        relational_features={"adj": rel},
    )
    assert md.infer_feature_scope("macro_factors") == FeatureScope.MACRO
    assert md.infer_feature_scope("mom") == FeatureScope.ASSET
    assert md.infer_feature_scope("adj") == FeatureScope.RELATIONAL

    # extract_covariates respects MACRO_ONLY vs ASSET_ONLY
    past_macro, _, macro_names = md.extract_covariates(
        mode=CovariateMode.MACRO_ONLY, return_channel_names=True
    )
    assert past_macro is not None
    assert past_macro.shape == (3, 10)
    assert macro_names == [
        "macro_factors:vix",
        "macro_factors:slope",
        "macro_factors:hy_oas",
    ]

    past_asset, _, asset_names = md.extract_covariates(
        mode=CovariateMode.ASSET_ONLY, return_channel_names=True
    )
    assert past_asset is not None
    assert past_asset.shape == (3, 10)
    assert asset_names == ["mom:A", "mom:B", "mom:C"]

    # slice_time slices relational features causally and preserves metadata
    sliced = md.slice_time(end_date=idx[4], lookback=3)
    assert sliced.feature_metadata == meta
    assert list(sliced.relational_features["adj"].timestamps) == [idx[0]]

    # Future relational snapshot past prices.index[-1] raises ValueError
    bad_rel = RelationalTensor(
        {idx[-1] + pd.Timedelta(days=5): np.eye(3)},
        assets=assets,
        name="bad_adj",
    )
    with pytest.raises(ValueError, match="future snapshot"):
        MarketData(prices=prices, relational_features={"bad_adj": bad_rel})
