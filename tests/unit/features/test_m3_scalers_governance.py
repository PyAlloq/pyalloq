from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope
from pyalloq_features.core import UnfittedTransformerError
from pyalloq_features.governance import (
    CausalOrthogonalizer,
    ClusteredMDASelector,
    RedundancyPruner,
    RollingRankICSelector,
)
from pyalloq_features.scalers import (
    CausalWinsorizer,
    ExpandingZScoreScaler,
    RollingRobustScaler,
)
from pyalloq_features.transformers import RankGaussTransformer, SectorNeutralizer


def _make_governance_md(
    n_days: int = 120, n_assets: int = 6, seed: int = 21
) -> MarketData:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-07-01", periods=n_days, freq="B")
    assets = [f"T{i}" for i in range(n_assets)]

    # Generate true predictive signal s_t predicting 5-day forward returns
    signal = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    daily_rets = np.zeros((n_days, n_assets), dtype=np.float64)
    for t in range(5, n_days):
        daily_rets[t] = 0.008 * signal[t - 5] + rng.normal(0.0, 0.01, size=n_assets)
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(daily_rets, axis=0)), index=idx, columns=assets
    )

    sig_collinear = signal + rng.normal(0.0, 0.05, size=(n_days, n_assets))
    noise_1 = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    noise_2 = noise_1 * 0.98 + rng.normal(0.0, 0.05, size=(n_days, n_assets))
    constant_f = np.ones((n_days, n_assets), dtype=np.float64)
    macro_f = pd.DataFrame({"vix": np.linspace(15.0, 22.0, n_days)}, index=idx)

    cs = pd.DataFrame(
        {"sector": ["Tech", "Tech", "Tech", "Health", "Health", "Energy"]},
        index=assets,
    )
    features = {
        "alpha_true": pd.DataFrame(signal, index=idx, columns=assets),
        "alpha_true_dup": pd.DataFrame(sig_collinear, index=idx, columns=assets),
        "noise_a": pd.DataFrame(noise_1, index=idx, columns=assets),
        "noise_b": pd.DataFrame(noise_2, index=idx, columns=assets),
        "const_feat": pd.DataFrame(constant_f, index=idx, columns=assets),
        "macro_vix": macro_f,
    }
    meta = {
        "alpha_true": FeatureMeta("alpha_true", FeatureScope.ASSET, FeatureRole.ALPHA),
        "alpha_true_dup": FeatureMeta(
            "alpha_true_dup", FeatureScope.ASSET, FeatureRole.ALPHA
        ),
        "noise_a": FeatureMeta("noise_a", FeatureScope.ASSET, FeatureRole.ALPHA),
        "noise_b": FeatureMeta("noise_b", FeatureScope.ASSET, FeatureRole.ALPHA),
        "const_feat": FeatureMeta("const_feat", FeatureScope.ASSET, FeatureRole.ALPHA),
        "macro_vix": FeatureMeta("macro_vix", FeatureScope.MACRO, FeatureRole.REGIME),
    }
    return MarketData(
        prices=prices,
        features=features,
        cross_sectional=cs,
        feature_metadata=meta,
    )


def test_causal_scalers_and_cross_sectional_normalizers() -> None:
    md = _make_governance_md(n_days=80, n_assets=6)
    # Inject an outlier and a ragged NaN into alpha_true
    raw_df = md.features["alpha_true"].copy()
    raw_df.iloc[40, 0] = 50.0
    raw_df.iloc[10, 5] = np.nan
    md_mod = MarketData(
        prices=md.prices,
        features={**md.features, "alpha_true": raw_df},
        cross_sectional=md.cross_sectional,
        feature_metadata=md.feature_metadata,
    )

    out_mad = RollingRobustScaler(
        "alpha_true", window=20, method="mad", clip=4.0
    ).transform(md_mod)
    out_iqr = RollingRobustScaler(
        "alpha_true", window=20, method="iqr", clip=4.0
    ).transform(md_mod)
    assert out_mad.features["alpha_true_robust_20"].max().max() <= 4.0
    assert out_iqr.features["alpha_true_robust_20"].min().min() >= -4.0

    out_exp = ExpandingZScoreScaler("alpha_true", min_periods=10, clip=4.0).transform(
        md_mod
    )
    out_ewm = ExpandingZScoreScaler(
        "alpha_true", min_periods=10, ewm_span=20, clip=4.0
    ).transform(md_mod)
    assert "alpha_true_exp_z" in out_exp.features
    assert "alpha_true_ewm_z_20" in out_ewm.features

    out_win = CausalWinsorizer(
        "alpha_true", window=25, lower_q=0.05, upper_q=0.95
    ).transform(md_mod)
    assert out_win.features["alpha_true_winsor_25"].iloc[40, 0] < 50.0

    # RankGauss preserves ragged NaN and maps finite values symmetrically
    out_rg = RankGaussTransformer("alpha_true", clip=4.0).transform(md_mod)
    rg_df = out_rg.features["alpha_true_rank_gauss"]
    assert np.isnan(rg_df.iloc[10, 5])
    assert np.isfinite(rg_df.iloc[10, :5]).all()
    assert abs(float(rg_df.iloc[30].mean())) < 1e-6

    # SectorNeutralizer: Tech (3) and Health (2) neutralized per sector, Energy (1) singleton fallback
    out_sn = SectorNeutralizer("alpha_true", method="demean").transform(md_mod)
    sn_df = out_sn.features["alpha_true_sector_neutral"]
    tech_mean = sn_df.loc[sn_df.index[20], ["T0", "T1", "T2"]].mean()
    health_mean = sn_df.loc[sn_df.index[20], ["T3", "T4"]].mean()
    assert abs(float(tech_mean)) < 1e-10
    assert abs(float(health_mean)) < 1e-10

    # Fallback when cross_sectional missing
    md_no_cs = MarketData(
        prices=md.prices, features=md.features, feature_metadata=md.feature_metadata
    )
    out_sn_mkt = SectorNeutralizer("alpha_true", method="zscore").transform(md_no_cs)
    row_z = out_sn_mkt.features["alpha_true_sector_neutral"].iloc[20]
    assert abs(float(row_z.mean())) < 1e-6


def test_rolling_rank_ic_and_clustered_mda_selectors() -> None:
    md = _make_governance_md(n_days=140, n_assets=6)

    ic_sel = RollingRankICSelector(
        horizon=5, min_abs_ic=0.05, top_k=2, roles=(FeatureRole.ALPHA,)
    )
    with pytest.raises(UnfittedTransformerError):
        ic_sel.transform(md)
    out_ic = ic_sel.fit_transform(md)
    assert "alpha_true" in ic_sel.selected_features_
    assert "alpha_true_dup" in ic_sel.selected_features_
    assert "noise_a" not in out_ic.features
    # Non-candidate macro feature preserved
    assert "macro_vix" in out_ic.features

    mda_sel = ClusteredMDASelector(
        horizon=5,
        corr_threshold=0.70,
        top_k_clusters=1,
        select_per_cluster="best",
        roles=(FeatureRole.ALPHA,),
        exclude_keys=("const_feat",),
    )
    out_mda = mda_sel.fit_transform(md)
    assert len(mda_sel.clusters_) >= 2
    assert len(mda_sel.selected_features_) == 1
    assert mda_sel.selected_features_[0] in ("alpha_true", "alpha_true_dup")
    assert "noise_a" not in out_mda.features
    assert "macro_vix" in out_mda.features


def test_causal_orthogonalizer_and_redundancy_pruner() -> None:
    md = _make_governance_md(n_days=120, n_assets=6)
    train = md.slice_time(md.prices.index[80])
    test = MarketData(
        prices=md.prices.iloc[81:],
        features={k: v.iloc[81:] for k, v in md.features.items()},
        feature_metadata=md.feature_metadata,
    )

    # 1. RedundancyPruner drops const_feat and collinear duplicates
    pruner = RedundancyPruner(
        max_corr=0.85,
        max_vif=5.0,
        rank_by_ic=True,
        roles=(FeatureRole.ALPHA,),
    )
    pruned_train = pruner.fit_transform(train)
    assert "const_feat" in pruner.dropped_features_
    assert (
        len(pruner.selected_features_) == 2
    )  # 1 from alpha cluster + 1 from noise cluster
    assert "macro_vix" in pruned_train.features

    # 2. CausalOrthogonalizer (Gram-Schmidt, PCA, ZCA)
    keys = ["alpha_true", "alpha_true_dup", "noise_a"]
    for method, kwargs in [
        ("gram_schmidt", {}),
        ("pca", {"n_components": 2}),
        ("pca", {"variance_threshold": 0.90}),
        ("zca", {}),
    ]:
        ortho = CausalOrthogonalizer(
            feature_keys=keys, method=method, drop_originals=True, **kwargs
        )
        out_tr = ortho.fit_transform(train)
        out_te = ortho.transform(test)
        for k in keys:
            assert k not in out_tr.features
            assert k not in out_te.features
        for ok in ortho.output_features_:
            assert ok in out_te.features
            assert out_te.features[ok].notna().all().all()

        # Check orthogonality on training output
        mat = np.column_stack(
            [
                out_tr.features[ok].to_numpy().reshape(-1)
                for ok in ortho.output_features_
            ]
        )
        corr_out = np.corrcoef(mat, rowvar=False)
        off_diag = corr_out - np.eye(corr_out.shape[0])
        tol = 1e-2 if method == "zca" else 1e-8
        assert float(np.max(np.abs(off_diag))) < tol
