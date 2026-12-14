"""Unit and leakage-audit tests for RegimeInvariantFeatureSelector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_core import FeatureMeta, FeatureRole, FeatureScope, MarketData
from pyalloq_features import (
    CausalLeakageAuditor,
    RegimeInvariantFeatureSelector,
    TemporalFeaturePipeline,
)


def _make_three_regime_features(n_days: int = 180) -> MarketData:
    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    assets = [f"S{i}" for i in range(6)]

    # 3 regimes: 0 (calm), 1 (inflation), 2 (stress)
    regime_labels = np.repeat([0.0, 1.0, 2.0], n_days // 3)
    stable_sig = rng.normal(0.0, 1.0, size=(n_days, 6))
    spurious_sig = rng.normal(0.0, 1.0, size=(n_days, 6))

    # Forward returns follow stable_sig across all 3 regimes,
    # while spurious_sig has +IC in regime 0 and -IC in regimes 1 & 2.
    rets = np.zeros((n_days, 6), dtype=np.float64)
    for t in range(1, n_days):
        reg = regime_labels[t - 1]
        spurious_coef = 0.015 if reg == 0.0 else -0.015
        rets[t] = (
            0.008 * stable_sig[t - 1]
            + spurious_coef * spurious_sig[t - 1]
            + rng.normal(0.0, 0.003, size=6)
        )

    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets
    )
    return MarketData(
        prices=prices,
        features={
            "stable_alpha": pd.DataFrame(stable_sig, index=dates, columns=assets),
            "spurious_alpha": pd.DataFrame(spurious_sig, index=dates, columns=assets),
            "regime_state": pd.DataFrame({"regime": regime_labels}, index=dates),
        },
        feature_metadata={
            "stable_alpha": FeatureMeta(
                name="stable_alpha", scope=FeatureScope.ASSET, role=FeatureRole.ALPHA
            ),
            "spurious_alpha": FeatureMeta(
                name="spurious_alpha", scope=FeatureScope.ASSET, role=FeatureRole.ALPHA
            ),
            "regime_state": FeatureMeta(
                name="regime_state", scope=FeatureScope.MACRO, role=FeatureRole.REGIME
            ),
        },
    )


def test_regime_invariant_selector_prunes_regime_flipping_signal() -> None:
    data = _make_three_regime_features()
    selector = RegimeInvariantFeatureSelector(
        horizon=1,
        regime_feature_key="regime_state",
        condition_on_market_vol=True,
        invariance_lambda=1.5,
        require_sign_consistency=True,
        top_k=1,
        min_features=1,
    )
    out = selector.fit_transform(data)

    assert selector.selected_features_ == ["stable_alpha"]
    assert selector.dropped_features_ == ["spurious_alpha"]
    assert selector.env_scores_["stable_alpha"]["sign_consistent"] is True
    assert selector.env_scores_["spurious_alpha"]["sign_consistent"] is False
    assert "stable_alpha" in out.features
    assert "spurious_alpha" not in out.features
    # MACRO regime context is preserved
    assert "regime_state" in out.features


def test_regime_invariant_selector_in_temporal_pipeline_and_leakage_audit() -> None:
    data = _make_three_regime_features()
    pipe = TemporalFeaturePipeline(
        [
            RegimeInvariantFeatureSelector(
                horizon=1,
                n_environments=3,
                top_k=1,
            )
        ]
    )
    assert pipe.steps[0].requires_fit
    fitted = pipe.fit_transform(data.slice_time(data.prices.index[120]))
    assert len(fitted.features) >= 2

    # Unfitted transform must raise clearly
    with pytest.raises(RuntimeError, match="fit"):
        RegimeInvariantFeatureSelector().transform(data)

    # Leakage audit on online steps passes (stateful step split cleanly)
    online_only, stateful_only = pipe.split_phases()
    assert len(stateful_only.steps) == 1
    assert CausalLeakageAuditor().assert_causal(online_only, data).passed
