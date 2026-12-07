from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope
from pyalloq_features.core import TemporalFeaturePipeline
from pyalloq_features.transformers import (
    AbsorptionRatioTransformer,
    CointegrationOUTransformer,
    EntropyTransformer,
    GraphCentralitySpilloverTransformer,
    IBSAndTSMOMTransformer,
    InteractionSpec,
    InteractionTransformer,
    MarchenkoPasturExcessTransformer,
)


def _make_panel_md(
    n_days: int = 130,
    n_assets: int = 5,
    factor_loading: float = 0.02,
    seed: int = 19,
) -> MarketData:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-06-03", periods=n_days, freq="B")
    assets = [f"S{i}" for i in range(n_assets)]
    mkt = rng.normal(0.0, factor_loading, size=(n_days, 1))
    idio = rng.normal(0.0, 0.01, size=(n_days, n_assets))
    rets = mkt + idio
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=assets
    )
    return MarketData(prices=prices)


def test_absorption_ratio_and_marchenko_pastur_shared_context_and_causality() -> None:
    md_low_corr = _make_panel_md(n_days=120, n_assets=6, factor_loading=0.001, seed=1)
    md_high_corr = _make_panel_md(n_days=120, n_assets=6, factor_loading=0.04, seed=2)

    ar_tf = AbsorptionRatioTransformer(window=40, top_fraction=0.25, update_every=5)
    mp_tf = MarchenkoPasturExcessTransformer(window=40, update_every=5)
    pipe = TemporalFeaturePipeline([ar_tf, mp_tf])

    out_low = pipe.run(md_low_corr)
    out_high = pipe.run(md_high_corr)

    assert out_high.infer_feature_scope("absorption_ratio") == FeatureScope.MACRO
    assert out_high.infer_feature_scope("mp_eigen_excess") == FeatureScope.MACRO

    ar_low = float(out_low.features["absorption_ratio"]["absorption_ratio"].iloc[-1])
    ar_high = float(out_high.features["absorption_ratio"]["absorption_ratio"].iloc[-1])
    assert ar_high > ar_low

    mp_low = float(out_low.features["mp_eigen_excess"]["mp_eigen_excess"].iloc[-1])
    mp_high = float(out_high.features["mp_eigen_excess"]["mp_eigen_excess"].iloc[-1])
    assert mp_high > mp_low

    # Future perturbation invariance
    cutoff_pos = 80
    cutoff = md_high_corr.prices.index[cutoff_pos]
    pert_p = md_high_corr.prices.copy()
    pert_p.iloc[cutoff_pos + 1 :] *= 4.0
    out_pert = pipe.run(MarketData(prices=pert_p))
    pd.testing.assert_frame_equal(
        out_high.features["absorption_ratio"].loc[:cutoff],
        out_pert.features["absorption_ratio"].loc[:cutoff],
    )
    pd.testing.assert_frame_equal(
        out_high.features["mp_eigen_excess"].loc[:cutoff],
        out_pert.features["mp_eigen_excess"].loc[:cutoff],
    )


def test_graph_centrality_laplacian_and_diebold_yilmaz_spillover() -> None:
    md = _make_panel_md(n_days=120, n_assets=5, factor_loading=0.02, seed=5)
    tf = GraphCentralitySpilloverTransformer(window=40, update_every=10, fevd_horizon=5)
    out = tf.transform(md)

    assert "precision_adjacency" in out.relational_features
    assert "graph_laplacian" in out.relational_features
    assert "dy_spillover_matrix" in out.relational_features

    last_ts = md.prices.index[-1]
    lap = out.relational_features["graph_laplacian"].at(last_ts)
    np.testing.assert_allclose(lap, lap.T, atol=1e-10)
    evals = np.linalg.eigvalsh(lap)
    assert np.min(evals) >= -1e-8  # PSD Laplacian

    dy_mat = out.relational_features["dy_spillover_matrix"].at(last_ts)
    np.testing.assert_allclose(np.sum(dy_mat, axis=1), 1.0, atol=1e-8)

    sys_df = out.features["graph_systemic_metrics"].dropna()
    assert (
        (sys_df["total_spillover_index"] >= 0.0)
        & (sys_df["total_spillover_index"] <= 1.0)
    ).all()
    assert (sys_df["fiedler_value"] >= 0.0).all()

    cent = out.features["graph_eigenvector_centrality"].dropna()
    np.testing.assert_allclose(cent.sum(axis=1), 1.0, atol=1e-6)

    # Future perturbation invariance
    cutoff_pos = 85
    cutoff = md.prices.index[cutoff_pos]
    pert_p = md.prices.copy()
    pert_p.iloc[cutoff_pos + 1 :] *= 0.25
    out_pert = tf.transform(MarketData(prices=pert_p))
    pd.testing.assert_frame_equal(
        out.features["dy_net_spillover"].loc[:cutoff],
        out_pert.features["dy_net_spillover"].loc[:cutoff],
    )
    np.testing.assert_allclose(
        out.relational_features["dy_spillover_matrix"].at(cutoff),
        out_pert.relational_features["dy_spillover_matrix"].at(cutoff),
    )


def test_cointegration_ou_on_synthetic_mean_reverting_pair() -> None:
    rng = np.random.default_rng(99)
    n_days = 150
    idx = pd.date_range("2024-06-03", periods=n_days, freq="B")
    log_b = np.cumsum(rng.normal(0.0, 0.015, size=n_days)) + math_log(100.0)
    # Ornstein-Uhlenbeck spread with phi = 0.7 (half-life ~ 1.94 bars)
    spread = np.zeros(n_days)
    for t in range(1, n_days):
        spread[t] = 0.7 * spread[t - 1] + rng.normal(0.0, 0.02)
    # Inject a positive deviation at the end to verify OU Z-score sign
    spread[-1] = 0.12
    log_a = log_b + spread

    md = MarketData(
        prices=pd.DataFrame(
            {"A": np.exp(log_a), "B": np.exp(log_b)},
            index=idx,
        )
    )
    ou_tf = CointegrationOUTransformer(window=60, min_obs=25)
    out = ou_tf.transform(md)

    hl = out.features["ou_half_life"]["A"].iloc[-1]
    z = out.features["ou_zscore"]["A"].iloc[-1]
    adf_s = out.features["eg_adf_stat"]["A"].iloc[-1]
    assert 0.5 < hl < 20.0
    assert z > 1.5
    assert adf_s < -2.0

    # Future perturbation invariance
    cutoff_pos = 90
    cutoff = idx[cutoff_pos]
    pert_p = md.prices.copy()
    pert_p.iloc[cutoff_pos + 1 :] *= 3.0
    out_pert = ou_tf.transform(MarketData(prices=pert_p))
    pd.testing.assert_frame_equal(
        out.features["ou_zscore"].loc[:cutoff],
        out_pert.features["ou_zscore"].loc[:cutoff],
    )


def math_log(v: float) -> float:
    return float(np.log(v))


def test_interactions_with_dag_ordering_across_asset_and_macro() -> None:
    md = _make_panel_md(n_days=100, n_assets=4, factor_loading=0.02, seed=12)

    # Register InteractionTransformer BEFORE its upstream producers to test DAG ordering
    inter = InteractionTransformer(
        specs=[
            InteractionSpec(
                left="tsmom_21d",
                right="entropy_perm",
                op="inv_mul",
                name="mom_over_entropy",
                role=FeatureRole.ALPHA,
            ),
            InteractionSpec(
                left="tsmom_21d",
                right="absorption_ratio",
                right_col="ar_shift",
                op="mul",
                name="mom_x_ar_shift",
                role=FeatureRole.REGIME,
            ),
        ]
    )
    pipe = TemporalFeaturePipeline(
        [
            inter,
            IBSAndTSMOMTransformer(horizons=(21,), vol_window=15),
            EntropyTransformer(window=20, include_apen=False, include_sampen=False),
            AbsorptionRatioTransformer(window=30, update_every=5),
        ]
    )
    out = pipe.run(md)

    assert out.infer_feature_scope("mom_over_entropy") == FeatureScope.ASSET
    assert out.infer_feature_scope("mom_x_ar_shift") == FeatureScope.ASSET
    assert out.feature_metadata["mom_over_entropy"].dependencies == (
        "tsmom_21d",
        "entropy_perm",
    )

    expected = out.features["tsmom_21d"] / (out.features["entropy_perm"].abs() + 1e-6)
    pd.testing.assert_frame_equal(out.features["mom_over_entropy"], expected)
