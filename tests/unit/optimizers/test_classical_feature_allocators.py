"""Comprehensive tests for classical non-Markowitz, geometric & feature-to-weights allocators."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest.costs import FlatBpsCostModel
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_features.core import TemporalFeaturePipeline
from pyalloq_features.transformers import (
    IBSAndTSMOMTransformer,
    RankGaussTransformer,
    RealizedVolatilityAndSemivarianceTransformer,
)

from pyalloq import (
    EllipsoidalRobustAllocator,
    EntropyPoolingAllocator,
    FactorEntropyPoolingAllocator,
    FeatureProjectionAllocator,
    MarkowitzAllocator,
    MAXSERAllocator,
    MinTorsionENBAllocator,
    MultiPeriodMPCAllocator,
    ParametricPolicyAllocator,
    PolytopeCenterAllocator,
    RiskParityAllocator,
    compute_minimum_torsion,
)
from pyalloq.classical.optimizers._feature_panel import (
    extract_cross_sectional_snapshot,
    extract_feature_panel,
)


def _build_factor_market_data(
    n_days: int = 180,
    n_assets: int = 8,
    seed: int = 42,
    include_noise_feature: bool = False,
) -> MarketData:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02", periods=n_days, freq="B")
    assets = [f"A{i}" for i in range(n_assets)]

    # Predictive alpha signal known at t-1 driving returns at t
    alpha_raw = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    risk_raw = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    common = rng.normal(0.0003, 0.008, size=(n_days, 1))
    idio = rng.normal(0.0, 0.01, size=(n_days, n_assets))

    rets = np.zeros((n_days, n_assets), dtype=np.float64)
    rets[1:] = common[1:] + 0.0025 * alpha_raw[:-1] + idio[1:]

    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)),
        index=idx,
        columns=assets,
    )
    alpha_df = pd.DataFrame(alpha_raw, index=idx, columns=assets)
    risk_df = pd.DataFrame(risk_raw, index=idx, columns=assets)
    macro_df = pd.DataFrame(
        {"vix": 20.0 + np.cumsum(rng.normal(0.0, 0.3, n_days))}, index=idx
    )

    features: dict[str, pd.DataFrame] = {
        "alpha_sig": alpha_df,
        "risk_sig": risk_df,
        "macro_vix": macro_df,
    }
    meta = {
        "alpha_sig": FeatureMeta(
            name="alpha_sig", scope=FeatureScope.ASSET, role=FeatureRole.ALPHA
        ),
        "risk_sig": FeatureMeta(
            name="risk_sig", scope=FeatureScope.ASSET, role=FeatureRole.RISK
        ),
        "macro_vix": FeatureMeta(
            name="macro_vix", scope=FeatureScope.MACRO, role=FeatureRole.REGIME
        ),
    }
    if include_noise_feature:
        noise_df = pd.DataFrame(
            rng.normal(0.0, 1.0, size=(n_days, n_assets)), index=idx, columns=assets
        )
        features["noise_sig"] = noise_df
        meta["noise_sig"] = FeatureMeta(
            name="noise_sig", scope=FeatureScope.ASSET, role=FeatureRole.ALPHA
        )

    sectors = {
        a: ("TECH" if i < n_assets // 2 else "FIN") for i, a in enumerate(assets)
    }
    mcaps = {a: float((i + 1) * 100.0) for i, a in enumerate(assets)}
    cs_df = pd.DataFrame({"sector": pd.Series(sectors), "market_cap": pd.Series(mcaps)})

    return MarketData(
        assets=assets,
        prices=prices,
        features=features,
        feature_metadata=meta,
        cross_sectional=cs_df,
        risk_aversion=2.0,
    )


def test_feature_panel_causal_lag_roles_and_macro_interactions() -> None:
    md = _build_factor_market_data(n_days=60, n_assets=6)
    p1 = extract_feature_panel(md, standardize="zscore")
    assert p1.X_hist.shape == (59, 6, 2)
    assert p1.X_decision.shape == (6, 2)
    # Cross-sectional sum == 0 for every time step
    np.testing.assert_allclose(np.sum(p1.X_hist, axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.sum(p1.X_decision, axis=0), 0.0, atol=1e-10)

    # Perturb ONLY the last row of alpha_sig -> X_decision changes, X_hist is untouched
    md_mod = _build_factor_market_data(n_days=60, n_assets=6)
    md_mod.features["alpha_sig"].iloc[-1] = np.arange(6, dtype=float) * 10.0
    p2 = extract_feature_panel(md_mod, standardize="zscore")
    np.testing.assert_allclose(p1.X_hist, p2.X_hist, atol=1e-12)
    assert not np.allclose(p1.X_decision[:, 0], p2.X_decision[:, 0])

    # Role filtering & rank mode & macro interactions
    p_alpha = extract_feature_panel(
        md,
        feature_roles=[FeatureRole.ALPHA],
        standardize="rank",
        include_macro_interactions=True,
    )
    assert p_alpha.feature_names == ["alpha_sig", "alpha_sig__x__macro_vix:vix"]
    assert np.all(np.abs(p_alpha.X_decision[:, 0]) <= 1.0 + 1e-10)


def test_parametric_policy_utilities_regularization_constraints_and_mpc() -> None:
    md = _build_factor_market_data(n_days=160, n_assets=8, include_noise_feature=True)

    # 1. MV fast path vs CRRA vs CVaR
    for util in ("mean_variance", "crra", "cvar"):
        alloc = ParametricPolicyAllocator(
            tickers=md.assets,
            utility=util,  # type: ignore[arg-type]
            risk_aversion=3.0 if util == "crra" else 5.0,
            l1_reg=1e-4,
            l2_reg=1e-3,
        )
        res = alloc.allocate(md)
        assert res.status in ("OPTIMAL", "OPTIMAL_INACCURATE")
        assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
        assert (res.weights >= -1e-6).all()
        assert "theta" in res.metadata
        assert (
            abs(res.metadata["theta"]["alpha_sig"])
            >= abs(res.metadata["theta"]["noise_sig"]) * 0.5
        )

    # 2. High L1 sparsity shrinks noise coefficient to ~0 while keeping alpha
    alloc_sparse = ParametricPolicyAllocator(
        tickers=md.assets,
        l1_reg=0.5,
        l2_reg=0.0,
        feature_roles=[FeatureRole.ALPHA],
    )
    res_sparse = alloc_sparse.allocate(md)
    assert abs(res_sparse.metadata["theta"]["noise_sig"]) < 1e-3
    assert abs(res_sparse.metadata["theta"]["alpha_sig"]) > 1e-2

    # 3. Turnover cost + market-neutral + market_cap benchmark + sector constraints
    alloc_tc = ParametricPolicyAllocator(
        tickers=md.assets,
        turnover_cost_bps=25.0,
        benchmark="market_cap",
        sector_upper={"TECH": 0.6},
        max_turnover=0.4,
    )
    prev_w = pd.Series(1.0 / len(md.assets), index=md.assets)
    res_tc = alloc_tc.allocate(md, current_weights=prev_w)
    assert np.isclose(res_tc.weights.sum(), 1.0, atol=1e-4)
    assert res_tc.weights[["A0", "A1", "A2", "A3"]].sum() <= 0.6 + 1e-4
    assert np.sum(np.abs(res_tc.weights - prev_w)) <= 0.4 + 1e-4

    alloc_mn = ParametricPolicyAllocator(
        tickers=md.assets, market_neutral=True, max_leverage=1.0
    )
    res_mn = alloc_mn.allocate(md)
    assert np.isclose(res_mn.weights.sum(), 0.0, atol=1e-4)
    assert np.sum(np.abs(res_mn.weights)) <= 1.0 + 1e-4

    # 4. Integration as reference_allocator inside MultiPeriodMPCAllocator
    mpc = MultiPeriodMPCAllocator(
        tickers=md.assets,
        horizon=3,
        reference_allocator=ParametricPolicyAllocator(tickers=md.assets),
        reference_penalty=0.5,
    )
    mpc_res = mpc.allocate(md, current_weights=prev_w)
    assert np.isclose(mpc_res.weights.sum(), 1.0, atol=1e-4)


def test_factor_entropy_pooling_allocator() -> None:
    md = _build_factor_market_data(n_days=140, n_assets=10)
    alloc_prior = FactorEntropyPoolingAllocator(tickers=md.assets, confidence=0.0)
    alloc_post = FactorEntropyPoolingAllocator(
        tickers=md.assets,
        confidence=1.0,
        min_sharpe_spread=0.25,
        feature_keys=["alpha_sig"],
    )
    res_0 = alloc_prior.allocate(md)
    res_1 = alloc_post.allocate(md)

    assert np.isclose(res_0.weights.sum(), 1.0, atol=1e-4)
    assert np.isclose(res_1.weights.sum(), 1.0, atol=1e-4)
    assert res_1.metadata["kl_divergence"] > 0.0
    assert res_1.metadata["n_views"] == 4
    # Posterior quintile Sharpe ratios satisfy monotone ordering & positive alignment
    scores = md.features["alpha_sig"].iloc[-1].to_numpy()
    vols = md.get_returns().std().to_numpy() * np.sqrt(252.0)
    post_sharpe = res_1.metadata["posterior_mean"].to_numpy() / vols
    order = np.argsort(scores)
    q_means = [
        float(np.mean(post_sharpe[order[2 * q : 2 * (q + 1)]])) for q in range(5)
    ]
    assert np.all(np.diff(q_means) >= 0.25 - 1e-4)
    delta_mu = (
        res_1.metadata["posterior_mean"] - res_1.metadata["prior_mean"]
    ).to_numpy()
    corr_delta = np.corrcoef(scores, delta_mu)[0, 1]
    assert corr_delta > 0.2


def test_min_torsion_enb_allocator_and_diagonalization() -> None:
    md = _build_factor_market_data(n_days=140, n_assets=6)
    cov = md.get_returns().cov().to_numpy() * 252.0
    t_mt = compute_minimum_torsion(cov)
    torsion_cov = t_mt @ cov @ t_mt.T
    off_diag = torsion_cov - np.diag(np.diag(torsion_cov))
    assert np.linalg.norm(off_diag) / np.linalg.norm(torsion_cov) < 1e-5

    alloc_assets = MinTorsionENBAllocator(tickers=md.assets, factor_source="assets")
    res_assets = alloc_assets.allocate(md)
    assert np.isclose(res_assets.weights.sum(), 1.0, atol=1e-4)
    assert (res_assets.weights >= -1e-6).all()
    assert res_assets.metadata["enb"] > 1.0
    assert res_assets.metadata["enb"] <= len(md.assets) + 1e-5

    alloc_feats = MinTorsionENBAllocator(
        tickers=md.assets,
        factor_source="features",
        sector_upper={"TECH": 0.65},
    )
    res_feats = alloc_feats.allocate(md)
    assert np.isclose(res_feats.weights.sum(), 1.0, atol=1e-4)
    assert res_feats.metadata["factor_source"] == "features"


def test_ellipsoidal_robust_allocator_shrinkage_and_objectives() -> None:
    md = _build_factor_market_data(n_days=140, n_assets=6)
    mu = md.get_returns().mean() * 252.0
    cov = md.get_returns().cov() * 252.0

    alloc_low = EllipsoidalRobustAllocator(
        tickers=md.assets, kappa_mu=0.05, risk_aversion=2.0
    )
    alloc_high = EllipsoidalRobustAllocator(
        tickers=md.assets, kappa_mu=3.0, risk_aversion=2.0
    )
    alloc_minvar = EllipsoidalRobustAllocator(
        tickers=md.assets, objective="min_variance"
    )
    alloc_sharpe = EllipsoidalRobustAllocator(
        tickers=md.assets, objective="max_sharpe", kappa_mu=0.1, kappa_sigma=0.2
    )

    r_low = alloc_low.allocate(md, cov_matrix=cov, expected_returns=mu)
    r_high = alloc_high.allocate(md, cov_matrix=cov, expected_returns=mu)
    r_mv = alloc_minvar.allocate(md, cov_matrix=cov, expected_returns=mu)
    r_ms = alloc_sharpe.allocate(md, cov_matrix=cov, expected_returns=mu)

    for res in (r_low, r_high, r_mv, r_ms):
        assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
        assert (res.weights >= -1e-6).all()

    # Larger uncertainty radius kappa_mu drives weights closer to min-variance & reduces worst-case penalty relative to nominal
    dist_low = np.linalg.norm(r_low.weights - r_mv.weights)
    dist_high = np.linalg.norm(r_high.weights - r_mv.weights)
    assert dist_high <= dist_low + 1e-4


def test_maxser_and_maxser_pr_and_high_dim_stability() -> None:
    md = _build_factor_market_data(n_days=180, n_assets=8)

    alloc_pure = MAXSERAllocator(
        tickers=md.assets, target_volatility=0.15, use_features=False
    )
    alloc_pr = MAXSERAllocator(
        tickers=md.assets,
        target_volatility=0.15,
        use_features=True,
        feature_keys=["alpha_sig"],
    )
    res_pure = alloc_pure.allocate(md)
    res_pr = alloc_pr.allocate(md)

    assert res_pure.metadata["mode"] == "maxser"
    assert res_pr.metadata["mode"] == "maxser_pr"
    assert np.all(np.isfinite(res_pure.weights))
    assert np.all(np.isfinite(res_pr.weights))
    # Volatility targeting within reasonable range of 0.15
    assert 0.05 <= res_pr.volatility <= 0.30

    # High-dimensional N > T regime must not crash on singular covariance
    md_hd = _build_factor_market_data(n_days=25, n_assets=40, seed=11)
    alloc_hd = MAXSERAllocator(tickers=md_hd.assets, target_volatility=0.12, cv_folds=3)
    res_hd = alloc_hd.allocate(md_hd)
    assert len(res_hd.weights) == 40
    assert np.all(np.isfinite(res_hd.weights))

    # Constrained long-only fully-invested mode
    alloc_lo = MAXSERAllocator(
        tickers=md.assets, fully_invested=True, long_only=True, target_volatility=0.15
    )
    res_lo = alloc_lo.allocate(md)
    assert np.isclose(res_lo.weights.sum(), 1.0, atol=1e-4)
    assert (res_lo.weights >= -1e-6).all()


def test_feature_projection_ols_gls_and_ipca() -> None:
    md = _build_factor_market_data(n_days=140, n_assets=10, include_noise_feature=True)

    # OLS exact projection properties: X^T P = I_K
    alloc_ols = FeatureProjectionAllocator(
        tickers=md.assets,
        mode="ols",
        ridge_reg=1e-8,
        meta_allocator=RiskParityAllocator(),
    )
    res_ols = alloc_ols.allocate(md)
    P_df = res_ols.metadata["projection_matrix"]
    panel = extract_feature_panel(md, standardize="zscore")
    gram_check = panel.X_decision.T @ P_df.to_numpy()
    np.testing.assert_allclose(gram_check, np.eye(len(panel.feature_names)), atol=1e-4)

    # GLS mode
    alloc_gls = FeatureProjectionAllocator(
        tickers=md.assets,
        mode="gls",
        meta_allocator=MarkowitzAllocator(),
        enforce_constraints=True,
    )
    res_gls = alloc_gls.allocate(md)
    assert np.isclose(res_gls.weights.sum(), 1.0, atol=1e-4)
    assert (res_gls.weights >= -1e-6).all()

    # IPCA compression K -> M with orthonormal Gamma
    alloc_ipca = FeatureProjectionAllocator(
        tickers=md.assets,
        mode="ipca",
        n_factors=2,
        enforce_constraints=True,
    )
    res_ipca = alloc_ipca.allocate(md)
    gamma = res_ipca.metadata["gamma"].to_numpy()
    assert gamma.shape == (len(panel.feature_names), 2)
    np.testing.assert_allclose(gamma.T @ gamma, np.eye(2), atol=1e-5)
    assert np.isclose(res_ipca.weights.sum(), 1.0, atol=1e-4)


def test_polytope_center_chebyshev_analytic_and_relaxation() -> None:
    md = _build_factor_market_data(n_days=80, n_assets=8)

    alloc_cheb = PolytopeCenterAllocator(
        tickers=md.assets,
        center_type="chebyshev",
        feature_lower_bounds={"alpha_sig": 0.25},
        neutralize_features=["risk_sig"],
        neutrality_tol=0.05,
    )
    res_cheb = alloc_cheb.allocate(md)
    assert np.isclose(res_cheb.weights.sum(), 1.0, atol=1e-4)
    assert (res_cheb.weights >= -1e-6).all()
    assert res_cheb.metadata["chebyshev_radius"] > 0.0
    assert res_cheb.metadata["feature_exposures"]["alpha_sig"] >= 0.25 - 1e-4
    assert abs(res_cheb.metadata["feature_exposures"]["risk_sig"]) <= 0.05 + 1e-4

    alloc_ana = PolytopeCenterAllocator(
        tickers=md.assets,
        center_type="analytic",
        feature_lower_bounds={"alpha_sig": 0.2},
        neutralize_features=["risk_sig"],
        neutrality_tol=0.05,
    )
    res_ana = alloc_ana.allocate(md)
    assert np.isclose(res_ana.weights.sum(), 1.0, atol=1e-4)
    assert (res_ana.weights > 0.0).all()  # strictly interior

    # Impossible lower bound triggers slack relaxation cleanly
    alloc_infeas = PolytopeCenterAllocator(
        tickers=md.assets,
        center_type="chebyshev",
        feature_lower_bounds={"alpha_sig": 50.0},
        allow_slack_relaxation=True,
    )
    res_rel = alloc_infeas.allocate(md)
    assert res_rel.metadata["relaxed"] is True
    assert res_rel.metadata["slack_total"] > 0.0
    assert np.isclose(res_rel.weights.sum(), 1.0, atol=1e-4)


@pytest.mark.integration
def test_walk_forward_backtest_with_causal_leakage_auditor() -> None:
    md_raw = _build_factor_market_data(n_days=140, n_assets=6)
    base_md = MarketData(
        assets=md_raw.assets,
        prices=md_raw.prices,
        cross_sectional=md_raw.cross_sectional,
    )
    feat_pipe = TemporalFeaturePipeline(
        [
            IBSAndTSMOMTransformer(horizons=(10, 21), vol_window=10),
            RealizedVolatilityAndSemivarianceTransformer(window=10),
            RankGaussTransformer(
                target_features=["tsmom_10d", "tsmom_21d"], suffix="rg"
            ),
        ]
    )

    allocators = [
        ParametricPolicyAllocator(tickers=base_md.assets, l1_reg=1e-3),
        FactorEntropyPoolingAllocator(tickers=base_md.assets, n_factors=3),
        MinTorsionENBAllocator(tickers=base_md.assets),
        EllipsoidalRobustAllocator(tickers=base_md.assets),
        MAXSERAllocator(tickers=base_md.assets, fully_invested=True, long_only=True),
        FeatureProjectionAllocator(
            tickers=base_md.assets, mode="ols", enforce_constraints=True
        ),
        PolytopeCenterAllocator(tickers=base_md.assets, center_type="chebyshev"),
    ]

    for alloc in allocators:
        pipeline = StrategyPipeline(allocator=alloc)
        engine = WalkForwardEngine(
            pipeline=pipeline,
            splitter=RollingWindowSplitter(lookback_window=60),
            cost_model=FlatBpsCostModel(bps=5.0),
            rebalance_freq="ME",
            feature_pipeline=feat_pipe,
            audit_features=True,
            track_trial=False,
        )
        bt = engine.run(base_md)
        assert len(bt.returns) > 0
        assert bt.returns.notna().all()
        assert np.all(np.isfinite(bt.equity_curve))
        assert not bt.tear_sheet.empty


def test_2d_cross_sectional_snapshot_and_return_free_polytope() -> None:
    assets = [f"S{i}" for i in range(10)]
    rng = np.random.default_rng(101)
    x_2d = pd.DataFrame(
        {
            "momentum": np.linspace(-1.5, 1.5, 10),
            "value": rng.normal(0.0, 1.0, 10),
            "volatility": np.linspace(0.4, 0.1, 10),
        },
        index=assets,
    )
    # Minimal 1-row MarketData (zero return history!)
    one_row_prices = pd.DataFrame(
        [np.full(10, 100.0)],
        index=pd.date_range("2025-01-02", periods=1, freq="B"),
        columns=assets,
    )
    md_no_hist = MarketData(assets=assets, prices=one_row_prices, cross_sectional=x_2d)

    snap_2d = extract_cross_sectional_snapshot(
        md_no_hist, features=x_2d, feature_directions={"volatility": -1}
    )
    assert snap_2d.source == "2d_dataframe"
    assert snap_2d.X_decision.shape == (10, 3)
    # Direction-flipped volatility is now positively aligned with index order
    assert snap_2d.X_decision[-1, 2] > snap_2d.X_decision[0, 2]

    snap_cs = extract_cross_sectional_snapshot(md_no_hist)
    assert snap_cs.source == "cross_sectional"
    assert snap_cs.X_decision.shape == (10, 3)

    poly = PolytopeCenterAllocator(
        tickers=assets,
        center_type="analytic",
        feature_bounds={"momentum": (0.25, None), "volatility": (None, 0.1)},
    )
    res_poly = poly.allocate(md_no_hist, features=x_2d)
    assert res_poly.metadata["snapshot_source"] == "2d_dataframe"
    assert np.isclose(res_poly.weights.sum(), 1.0, atol=1e-4)
    assert (res_poly.weights > 0.0).all()
    assert res_poly.metadata["feature_exposures"]["momentum"] >= 0.25 - 1e-4


def test_entropy_pooling_allocator_2d_and_hurdles() -> None:
    md = _build_factor_market_data(n_days=160, n_assets=10)
    x_2d = pd.DataFrame(
        {
            "momentum": md.features["alpha_sig"].iloc[-1],
            "risk_pen": md.features["risk_sig"].iloc[-1],
        },
        index=md.assets,
    )

    for solver_mode in ("weighted_cvar", "weighted_mv"):
        ep = EntropyPoolingAllocator(
            tickers=md.assets,
            n_scenarios=400,
            solver=solver_mode,  # type: ignore[arg-type]
            scenario_mode="bootstrap" if solver_mode == "weighted_mv" else "generator",
            feature_directions={"momentum": 1, "risk_pen": -1},
            feature_hurdles={"momentum": 0.002},
            confidence=1.0,
        )
        res = ep.allocate(md, features=x_2d)
        assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
        assert (res.weights >= -1e-6).all()
        assert res.metadata["kl_divergence"] >= 0.0
        assert res.metadata["effective_sample_size"] <= 400.0 + 1e-4
        assert res.metadata["snapshot_source"] == "2d_dataframe"
        assert (
            res.metadata["feature_posterior_means"]["momentum"]
            >= res.metadata["feature_hurdles"]["momentum"] - 1e-4
        )


def test_factor_entropy_hurdles_and_cov_update() -> None:
    md = _build_factor_market_data(n_days=140, n_assets=10)
    fep = FactorEntropyPoolingAllocator(
        tickers=md.assets,
        confidence=1.0,
        feature_directions={"alpha_sig": 1, "risk_sig": -1},
        feature_hurdles={"alpha_sig": 0.05},
        update_covariance=True,
    )
    res = fep.allocate(md)
    assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
    assert res.metadata["n_views"] >= 9


def test_min_torsion_residual_bet_factor_returns_and_tracking_error() -> None:
    md = _build_factor_market_data(n_days=140, n_assets=10)
    rets = md.get_returns()
    # Explicit (T, K) factor returns
    f_df = pd.DataFrame(
        {
            "f1": rets.mean(axis=1),
            "f2": rets.iloc[:, :5].mean(axis=1) - rets.iloc[:, 5:].mean(axis=1),
        },
        index=rets.index,
    )
    alloc_res = MinTorsionENBAllocator(
        tickers=md.assets,
        factor_returns=f_df,
        include_residual_bet=True,
    )
    res = alloc_res.allocate(md)
    assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
    assert "residual" in res.metadata["bet_contributions"].index
    assert (
        res.metadata["torsion_tracking_error"]
        <= res.metadata["zca_tracking_error"] + 1e-6
    )
    assert (
        res.metadata["torsion_tracking_error"]
        <= res.metadata["pca_tracking_error"] + 1e-6
    )


def test_ellipsoidal_robust_feature_disagreement_and_residual() -> None:
    md = _build_factor_market_data(n_days=120, n_assets=4)
    cov = pd.DataFrame(0.04 * np.eye(4), index=md.assets, columns=md.assets)
    mu = pd.Series(0.08, index=md.assets)

    # A0 has unanimous bullish features (+1, +1); A1 has conflicting features (+2, -2)
    x_2d = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 0.0, -1.0],
            "f2": [1.0, -2.0, 0.0, -1.0],
        },
        index=md.assets,
    )
    alloc_dis = EllipsoidalRobustAllocator(
        tickers=md.assets,
        uncertainty_cov_mode="feature_disagreement",
        kappa_mu=1.0,
        risk_aversion=2.0,
    )
    res_dis = alloc_dis.allocate(md, cov_matrix=cov, expected_returns=mu, features=x_2d)
    assert res_dis.weights["A1"] < res_dis.weights["A0"]
    assert (
        res_dis.metadata["feature_disagreement"]["A1"]
        > res_dis.metadata["feature_disagreement"]["A0"]
    )

    alloc_resid = EllipsoidalRobustAllocator(
        tickers=md.assets,
        uncertainty_cov_mode="feature_residual",
        use_features=True,
    )
    res_resid = alloc_resid.allocate(md, cov_matrix=cov)
    assert res_resid.metadata["used_features"] is True
    assert np.isclose(res_resid.weights.sum(), 1.0, atol=1e-4)


def test_ppp_annualized_and_auto_tune_ipca_alpha_and_maxser_simplex() -> None:
    md = _build_factor_market_data(n_days=180, n_assets=8, include_noise_feature=True)

    # 1. PPP with default l1_reg=1e-3 produces non-zero alpha theta when annualized
    ppp = ParametricPolicyAllocator(
        tickers=md.assets,
        l1_reg=1e-3,
        l2_reg=1e-2,
        annualize_objective=True,
        turnover_cost_bps=10.0,
        auto_tune_reg=True,
        l1_grid=(1e-4, 1e-3),
        l2_grid=(1e-3, 1e-2),
    )
    res_ppp = ppp.allocate(md)
    assert np.max(np.abs(res_ppp.metadata["theta"].to_numpy())) > 1e-3

    # 2. IPCA with include_alpha=True and equal-weight benchmark overlay
    ipca = FeatureProjectionAllocator(
        tickers=md.assets,
        mode="ipca",
        n_factors=2,
        include_alpha=True,
        benchmark="equal",
        active_scale=0.5,
        enforce_constraints=True,
    )
    res_ipca = ipca.allocate(md)
    assert "total_r2" in res_ipca.metadata
    assert "predictive_r2" in res_ipca.metadata
    assert "gamma_alpha" in res_ipca.metadata
    assert np.isclose(res_ipca.weights.sum(), 1.0, atol=1e-4)

    # 3. MAXSER-PR constrained simplex active-deviation & factor_augmented mode
    maxser_simplex = MAXSERAllocator(
        tickers=md.assets,
        fully_invested=True,
        long_only=True,
        pr_mode="conditional_mean",
    )
    res_simp = maxser_simplex.allocate(md)
    assert res_simp.metadata["simplex_active_regularization"] is True
    assert np.isclose(res_simp.weights.sum(), 1.0, atol=1e-4)
    # Weights should not trivially collapse to uniform 1/N
    assert np.std(res_simp.weights) > 1e-3

    maxser_fa = MAXSERAllocator(
        tickers=md.assets,
        use_features=True,
        pr_mode="factor_augmented",
    )
    res_fa = maxser_fa.allocate(md)
    assert res_fa.metadata["pr_mode"] == "factor_augmented"
    assert np.all(np.isfinite(res_fa.weights))


@pytest.mark.integration
def test_walk_forward_entropy_pooling_with_causal_auditor() -> None:
    md_raw = _build_factor_market_data(n_days=120, n_assets=6)
    base_md = MarketData(
        assets=md_raw.assets,
        prices=md_raw.prices,
        cross_sectional=md_raw.cross_sectional,
    )
    feat_pipe = TemporalFeaturePipeline(
        [
            IBSAndTSMOMTransformer(horizons=(10,), vol_window=10),
            RankGaussTransformer(target_features=["tsmom_10d"], suffix="rg"),
        ]
    )
    ep_alloc = EntropyPoolingAllocator(
        tickers=base_md.assets, n_scenarios=250, scenario_mode="bootstrap"
    )
    engine = WalkForwardEngine(
        pipeline=StrategyPipeline(allocator=ep_alloc),
        splitter=RollingWindowSplitter(lookback_window=60),
        cost_model=FlatBpsCostModel(bps=5.0),
        rebalance_freq="ME",
        feature_pipeline=feat_pipe,
        audit_features=True,
        track_trial=False,
    )
    bt = engine.run(base_md)
    assert len(bt.returns) > 0
    assert np.all(np.isfinite(bt.equity_curve))
