from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope
from pyalloq_features.core import BaseFeatureTransformer, CausalityViolationError
from pyalloq_features.diagnostics import CausalLeakageAuditor, FeatureDiagnostics
from pyalloq_features.presets import (
    make_classical_feature_pipeline,
    make_dl_feature_pipeline,
    make_rl_feature_pipeline,
)
from pyalloq_features.scalers import (
    CausalWinsorizer,
    ExpandingZScoreScaler,
    RollingRobustScaler,
    RollingZScoreScaler,
)
from pyalloq_features.transformers import (
    AbsorptionRatioTransformer,
    CausalDenoisingTransformer,
    CausalMiniRocketTransformer,
    CointegrationOUTransformer,
    CrossSectionalRank,
    EntropyTransformer,
    FractionalDiffTransformer,
    GraphCentralitySpilloverTransformer,
    IBSAndTSMOMTransformer,
    InteractionSpec,
    InteractionTransformer,
    LiquidityMicrostructureTransformer,
    MarchenkoPasturExcessTransformer,
    RankGaussTransformer,
    RealizedVolatilityAndSemivarianceTransformer,
    SectorNeutralizer,
)

from pyalloq.dl.dataset import MarketDataset
from pyalloq.rl.envs.portfolio_env import PortfolioGymEnv


class _LeakyFutureMeanTransformer(BaseFeatureTransformer):
    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    produces = ("leaky_future",)

    def transform(self, data: MarketData) -> MarketData:
        # Uses global full-series mean and forward shift(-1) -> leaks future!
        global_z = (data.prices - data.prices.mean()) / (data.prices.std() + 1e-8)
        return self._attach(data, features={"leaky_future": global_z.shift(-1)})


def _make_full_ohlcv(
    n_days: int = 120, n_assets: int = 4, seed: int = 33
) -> MarketData:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-06-03", periods=n_days, freq="B")
    assets = [f"A{i}" for i in range(n_assets)]
    rets = rng.normal(0.0004, 0.015, size=(n_days, n_assets))
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    open_p = close * np.exp(rng.normal(0.0, 0.002, size=(n_days, n_assets)))
    high_p = np.maximum(close, open_p) * (
        1.0 + np.abs(rng.normal(0.003, 0.002, size=(n_days, n_assets)))
    )
    low_p = np.minimum(close, open_p) * (
        1.0 - np.abs(rng.normal(0.003, 0.002, size=(n_days, n_assets)))
    )
    vol = rng.uniform(2e5, 2e6, size=(n_days, n_assets))
    cs = pd.DataFrame({"sector": ["Tech", "Tech", "Fin", "Fin"]}, index=assets)
    return MarketData(
        prices=pd.DataFrame(close, index=idx, columns=assets),
        features={
            "open": pd.DataFrame(open_p, index=idx, columns=assets),
            "high": pd.DataFrame(high_p, index=idx, columns=assets),
            "low": pd.DataFrame(low_p, index=idx, columns=assets),
            "volume": pd.DataFrame(vol, index=idx, columns=assets),
        },
        cross_sectional=cs,
    )


def test_causal_leakage_auditor_catches_leaky_and_passes_all_online_transformers() -> (
    None
):
    md = _make_full_ohlcv(n_days=110, n_assets=4)
    auditor = CausalLeakageAuditor()

    # 1. Leaky transformer must fail both truncation and future perturbation
    leaky_report = auditor.audit(_LeakyFutureMeanTransformer(), md, cutoffs=(0.5, 0.75))
    assert leaky_report.passed is False
    assert len(leaky_report.violations) > 0
    with pytest.raises(CausalityViolationError):
        auditor.assert_causal(_LeakyFutureMeanTransformer(), md)

    # 2. All online Milestone 1-3 transformers must pass CausalLeakageAuditor
    online_transformers: list[BaseFeatureTransformer] = [
        FractionalDiffTransformer(d=0.4, weight_threshold=1e-3),
        LiquidityMicrostructureTransformer(window=15),
        RealizedVolatilityAndSemivarianceTransformer(window=15),
        CausalMiniRocketTransformer(
            dilations=(1, 2), ppv_window=12, n_kernels=4, bias_window=20
        ),
        EntropyTransformer(window=20),
        CausalDenoisingTransformer(levels=2, wavelet="haar", hp_window=25),
        IBSAndTSMOMTransformer(horizons=(10, 21), vol_window=15),
        AbsorptionRatioTransformer(window=30, update_every=5),
        MarchenkoPasturExcessTransformer(window=30, update_every=5),
        GraphCentralitySpilloverTransformer(window=30, update_every=5),
        CointegrationOUTransformer(window=40, min_obs=15, step=2),
        CrossSectionalRank("volume"),
        RankGaussTransformer("volume"),
        SectorNeutralizer("volume", method="zscore"),
        RollingZScoreScaler("volume", window=20),
        RollingRobustScaler("volume", window=20, method="mad"),
        ExpandingZScoreScaler("volume", min_periods=10, ewm_span=15),
        CausalWinsorizer("volume", window=20),
        InteractionTransformer([InteractionSpec("high", "low", "diff", "hl_range")]),
    ]
    for tf in online_transformers:
        rep = auditor.assert_causal(tf, md, cutoffs=(0.5, 0.75))
        assert rep.passed is True


def test_feature_diagnostics_report_and_flagging() -> None:
    rng = np.random.default_rng(7)
    n_days, n_assets = 80, 4
    idx = pd.date_range("2024-08-01", periods=n_days, freq="B")
    assets = [f"S{i}" for i in range(n_assets)]
    sig = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    rets = np.zeros((n_days, n_assets))
    for t in range(5, n_days):
        rets[t] = 0.01 * sig[t - 5] + rng.normal(0.0, 0.01, size=n_assets)
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=assets
    )

    stale_sig = pd.DataFrame(sig, index=idx, columns=assets)
    stale_sig.iloc[:50] = np.nan
    age_df = pd.DataFrame(
        np.linspace(1.0, 40.0, n_days)[:, None] * np.ones((1, n_assets)),
        index=idx,
        columns=assets,
    )

    md = MarketData(
        prices=prices,
        features={
            "sig": pd.DataFrame(sig, index=idx, columns=assets),
            "sig_copy": pd.DataFrame(sig * 1.001, index=idx, columns=assets),
            "sparse_sig": stale_sig,
            "sparse_sig_age_days": age_df,
        },
        feature_metadata={
            "sig": FeatureMeta("sig", FeatureScope.ASSET, FeatureRole.ALPHA),
            "sig_copy": FeatureMeta("sig_copy", FeatureScope.ASSET, FeatureRole.ALPHA),
            "sparse_sig": FeatureMeta(
                "sparse_sig",
                FeatureScope.ASSET,
                FeatureRole.ALPHA,
                staleness_key="sparse_sig_age_days",
            ),
            "sparse_sig_age_days": FeatureMeta(
                "sparse_sig_age_days", FeatureScope.ASSET, FeatureRole.STALENESS
            ),
        },
    )

    report = FeatureDiagnostics().evaluate(md, horizon=5)
    df = report.to_dataframe()
    assert {
        "name",
        "scope",
        "role",
        "nan_fraction",
        "mean_ic",
        "ic_ir",
        "vif",
        "p95_age_days",
    }.issubset(df.columns)

    sig_row = df[df["name"] == "sig"].iloc[0]
    assert sig_row["mean_ic"] > 0.10
    assert sig_row["vif"] > 10.0

    sparse_row = df[df["name"] == "sparse_sig"].iloc[0]
    assert sparse_row["nan_fraction"] > 0.5
    assert sparse_row["p95_age_days"] > 35.0

    flagged = report.flagged_features(max_nan=0.30, max_vif=10.0, max_p95_age_days=30.0)
    assert "sig" in flagged
    assert "sparse_sig" in flagged


def test_preset_pipelines_causality_and_consumer_integration() -> None:
    md = _make_full_ohlcv(n_days=120, n_assets=4)
    auditor = CausalLeakageAuditor()

    # 1. DL preset: 100% causal-online, passes auditor and feeds MarketDataset
    dl_pipe = make_dl_feature_pipeline(
        vol_window=15, spectral_window=30, scale_window=20
    )
    dl_online, dl_stateful = dl_pipe.split_phases()
    assert len(dl_stateful.steps) == 0
    auditor.assert_causal(dl_online, md, cutoffs=(0.6, 0.8))

    dl_md = dl_pipe.run(md)
    ds = MarketDataset(dl_md, lookback_window=10, horizon=1)
    x0, _ = ds[0]
    assert x0.shape[0] == 10 and x0.shape[1] == 4 and x0.shape[2] > 5

    # 2. Classical preset: online prefix passes auditor, stateful suffix fits cleanly
    cl_pipe = make_classical_feature_pipeline(
        horizons=(10, 21), vol_window=15, spectral_window=30, top_k_features=3
    )
    cl_online, cl_stateful = cl_pipe.split_phases()
    assert len(cl_stateful.steps) == 2
    auditor.assert_causal(cl_online, md, cutoffs=(0.6,))
    cl_md = cl_pipe.fit_transform(md)
    assert "absorption_ratio" in cl_md.features

    # 3. RL preset: fits orthogonalizer and feeds PortfolioGymEnv cleanly
    rl_pipe = make_rl_feature_pipeline(
        horizons=(10, 21),
        vol_window=15,
        spectral_window=30,
        scale_window=20,
        n_ortho_components=3,
    )
    rl_online, rl_stateful = rl_pipe.split_phases()
    assert len(rl_stateful.steps) == 1
    auditor.assert_causal(rl_online, md, cutoffs=(0.6,))
    rl_md = rl_pipe.fit_transform(md)
    env = PortfolioGymEnv(rl_md, lookback_window=10)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape
