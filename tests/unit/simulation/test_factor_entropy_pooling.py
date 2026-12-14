"""Unit tests for Meucci Factor Entropy Pooling (FEP) and FeatureRankingViewBuilder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_simulation.views import (
    FactorEntropyPooler,
    FactorEntropyResult,
    FeatureRankingViewBuilder,
    RankingView,
)


def test_factor_entropy_pooler_low_rank_vs_dense_equivalence() -> None:
    rng = np.random.default_rng(7)
    n_assets, k_factors = 12, 3
    mu0 = np.full(n_assets, 0.05)
    B = rng.normal(0.0, 0.4, size=(n_assets, k_factors))
    Sigma_F = np.diag([0.04, 0.02, 0.01])
    d = np.full(n_assets, 0.01)
    Sigma_dense = B @ Sigma_F @ B.T + np.diag(d)

    pooler_lr = FactorEntropyPooler(
        prior_mean=mu0,
        factor_loadings=B,
        factor_cov=Sigma_F,
        idiosyncratic_var=d,
    )
    pooler_dense = FactorEntropyPooler(prior_mean=mu0, prior_cov=Sigma_dense)

    C_eq = np.zeros((1, n_assets))
    C_eq[0, 0] = 1.0
    C_eq[0, 1] = -1.0
    d_eq = np.array([0.04])

    A_ineq = np.zeros((1, n_assets))
    A_ineq[0, 2] = -1.0
    b_ineq = np.array([-0.08])

    res_lr = pooler_lr.fit(A_ineq=A_ineq, b_ineq=b_ineq, C_eq=C_eq, d_eq=d_eq)
    res_dense = pooler_dense.fit(A_ineq=A_ineq, b_ineq=b_ineq, C_eq=C_eq, d_eq=d_eq)

    assert isinstance(res_lr, FactorEntropyResult)
    assert res_lr.success
    assert res_lr.kl_divergence >= 0.0
    np.testing.assert_allclose(
        res_lr.posterior_mean, res_dense.posterior_mean, atol=1e-5
    )
    np.testing.assert_allclose(res_lr.kl_divergence, res_dense.kl_divergence, atol=1e-5)
    assert np.isclose(
        res_lr.posterior_mean[0] - res_lr.posterior_mean[1], 0.04, atol=1e-5
    )
    assert res_lr.posterior_mean[2] >= 0.08 - 1e-5


def test_factor_entropy_pooler_zero_kl_when_views_satisfied_and_confidence() -> None:
    mu0 = np.array([0.02, 0.06, 0.10])
    cov0 = np.diag([0.04, 0.04, 0.04])
    pooler = FactorEntropyPooler(prior_mean=mu0, prior_cov=cov0)

    # Prior already satisfies mu[0] <= mu[2] - 0.05
    A_ineq = np.array([[1.0, 0.0, -1.0]])
    b_ineq = np.array([-0.05])
    res_sat = pooler.fit(A_ineq=A_ineq, b_ineq=b_ineq)
    assert res_sat.kl_divergence < 1e-10
    np.testing.assert_allclose(res_sat.posterior_mean, mu0, atol=1e-6)

    # Active view: mu[0] >= 0.10 -> confidence interpolation c in {0, 0.5, 1}
    A_active = np.array([[-1.0, 0.0, 0.0]])
    b_active = np.array([-0.10])
    res_0 = pooler.fit(A_ineq=A_active, b_ineq=b_active, confidence=0.0)
    res_half = pooler.fit(A_ineq=A_active, b_ineq=b_active, confidence=0.5)
    res_1 = pooler.fit(A_ineq=A_active, b_ineq=b_active, confidence=1.0)

    assert res_1.kl_divergence > 0.0
    np.testing.assert_allclose(res_0.posterior_mean, mu0, atol=1e-8)
    np.testing.assert_allclose(
        res_half.posterior_mean,
        0.5 * (res_0.posterior_mean + res_1.posterior_mean),
        atol=1e-6,
    )
    assert res_1.posterior_mean[0] >= 0.10 - 1e-5


def test_feature_ranking_view_builder_adjacent_and_quantiles() -> None:
    assets = [f"A{i}" for i in range(10)]
    vols = np.linspace(0.10, 0.30, 10)
    scores = pd.Series(np.linspace(-2.0, 2.0, 10), index=assets)
    builder = FeatureRankingViewBuilder(
        asset_names=assets,
        asset_vols=vols,
        feature_scores={"mom": scores},
    )

    # Adjacent mode
    A_adj, b_adj = builder.build(
        [RankingView("mom", mode="adjacent", min_sharpe_spread=0.02)]
    )
    assert A_adj is not None and b_adj is not None
    assert A_adj.shape == (9, 10)

    mu0 = np.zeros(10)
    cov0 = np.diag(vols**2)
    pooler = FactorEntropyPooler(prior_mean=mu0, prior_cov=cov0)
    res_adj = pooler.fit(A_ineq=A_adj, b_ineq=b_adj)
    sharpe_adj = res_adj.posterior_mean / vols
    assert np.all(np.diff(sharpe_adj) >= 0.02 - 1e-5)

    # Quantiles mode
    A_q, b_q = builder.build(
        [RankingView("mom", mode="quantiles", n_quantiles=5, min_sharpe_spread=0.05)]
    )
    assert A_q is not None and b_q is not None
    assert A_q.shape == (4, 10)
    res_q = pooler.fit(A_ineq=A_q, b_ineq=b_q)
    sharpe_q = res_q.posterior_mean / vols
    q_means = [np.mean(sharpe_q[2 * q : 2 * (q + 1)]) for q in range(5)]
    assert np.all(np.diff(q_means) >= 0.05 - 1e-5)


def test_factor_entropy_pooler_large_universe_scalability() -> None:
    rng = np.random.default_rng(99)
    n_assets, k_factors = 150, 5
    assets = [f"STK_{i}" for i in range(n_assets)]
    mu0 = rng.normal(0.04, 0.01, size=n_assets)
    B = rng.normal(0.0, 0.25, size=(n_assets, k_factors))
    Sigma_F = np.diag([0.05, 0.03, 0.02, 0.015, 0.01])
    d = np.full(n_assets, 0.02)
    vols = np.sqrt(np.sum((B**2) * np.diag(Sigma_F)[None, :], axis=1) + d)

    scores = rng.normal(0.0, 1.0, size=n_assets)
    builder = FeatureRankingViewBuilder(assets, vols, {"signal": scores})
    A_ineq, b_ineq = builder.build(
        [RankingView("signal", mode="quantiles", n_quantiles=5, min_sharpe_spread=0.05)]
    )
    pooler = FactorEntropyPooler(
        prior_mean=mu0,
        factor_loadings=B,
        factor_cov=Sigma_F,
        idiosyncratic_var=d,
    )
    res = pooler.fit(A_ineq=A_ineq, b_ineq=b_ineq)
    assert res.success
    assert res.posterior_mean.shape == (n_assets,)
    assert res.posterior_cov.shape == (n_assets, n_assets)
    assert np.all(np.isfinite(res.posterior_mean))
    assert res.kl_divergence > 0.0


def test_factor_entropy_validation_errors() -> None:
    with pytest.raises(ValueError):
        RankingView("mom", mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RankingView("mom", n_quantiles=1)
    with pytest.raises(ValueError):
        FactorEntropyPooler(prior_mean=np.zeros(3))


def test_factor_entropy_pooler_covariance_update_psd_and_variance_reduction() -> None:
    mu0 = np.array([0.02, 0.04, 0.06, 0.08])
    B = np.array([[0.8, 0.2], [0.7, -0.1], [0.6, 0.3], [0.9, -0.2]])
    S_f = np.diag([0.04, 0.02])
    d = np.full(4, 0.01)
    pooler = FactorEntropyPooler(
        prior_mean=mu0, factor_loadings=B, factor_cov=S_f, idiosyncratic_var=d
    )

    C_eq = np.array([[1.0, -1.0, 0.0, 0.0]])
    d_eq = np.array([0.05])
    res_cov = pooler.fit(
        C_eq=C_eq,
        d_eq=d_eq,
        confidence=1.0,
        update_covariance=True,
        cov_reduction_strength=0.5,
    )
    eigvals = np.linalg.eigvalsh(res_cov.posterior_cov)
    assert np.all(eigvals > 0.0)
    # Spread variance C_eq @ Sigma @ C_eq^T strictly shrinks when update_covariance=True
    prior_spread_var = float((C_eq @ res_cov.prior_cov @ C_eq.T)[0, 0])
    post_spread_var = float((C_eq @ res_cov.posterior_cov @ C_eq.T)[0, 0])
    assert post_spread_var < prior_spread_var
