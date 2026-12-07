from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_core.data import MarketData
from pyalloq_features.core import BaseFeatureTransformer, UnfittedTransformerError
from pyalloq_features.transformers import (
    CausalDenoisingTransformer,
    CausalMiniRocketTransformer,
    EntropyTransformer,
    FractionalDiffTransformer,
    IBSAndTSMOMTransformer,
    LiquidityMicrostructureTransformer,
    RealizedVolatilityAndSemivarianceTransformer,
    adf_test_stat,
    ffd_weights,
)


def _make_ohlcv_market_data(
    n_days: int = 140, n_assets: int = 3, seed: int = 42
) -> MarketData:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-06-03", periods=n_days, freq="B")
    assets = [f"A{i}" for i in range(n_assets)]
    rets = rng.normal(0.0003, 0.015, size=(n_days, n_assets))
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    open_p = close * np.exp(rng.normal(0.0, 0.003, size=(n_days, n_assets)))
    high_p = np.maximum(close, open_p) * (
        1.0 + np.abs(rng.normal(0.004, 0.003, size=(n_days, n_assets)))
    )
    low_p = np.minimum(close, open_p) * (
        1.0 - np.abs(rng.normal(0.004, 0.003, size=(n_days, n_assets)))
    )
    vol = rng.uniform(1e5, 5e6, size=(n_days, n_assets))

    return MarketData(
        prices=pd.DataFrame(close, index=idx, columns=assets),
        features={
            "open": pd.DataFrame(open_p, index=idx, columns=assets),
            "high": pd.DataFrame(high_p, index=idx, columns=assets),
            "low": pd.DataFrame(low_p, index=idx, columns=assets),
            "volume": pd.DataFrame(vol, index=idx, columns=assets),
        },
    )


def _assert_future_perturbation_invariant(
    transformer: BaseFeatureTransformer,
    md: MarketData,
    cutoff_pos: int = 90,
) -> None:
    cutoff = md.prices.index[cutoff_pos]
    out_orig = transformer.transform(md)

    # Perturb prices and all features strictly after cutoff
    pert_prices = md.prices.copy()
    pert_prices.iloc[cutoff_pos + 1 :] *= 3.5
    pert_feats = {}
    for k, df in md.features.items():
        df_c = df.copy()
        df_c.iloc[cutoff_pos + 1 :] = df_c.iloc[cutoff_pos + 1 :] * 2.5 + 10.0
        pert_feats[k] = df_c
    md_pert = MarketData(prices=pert_prices, features=pert_feats)
    out_pert = transformer.transform(md_pert)

    for key in transformer.produces:
        pd.testing.assert_frame_equal(
            out_orig.features[key].loc[:cutoff],
            out_pert.features[key].loc[:cutoff],
            rtol=1e-12,
            atol=1e-12,
        )


def test_fractional_diff_weights_adf_and_calibration() -> None:
    w1 = ffd_weights(1.0, threshold=1e-4)
    np.testing.assert_allclose(w1, np.array([1.0, -1.0]))

    w04 = ffd_weights(0.4, threshold=1e-4, max_width=100)
    assert w04[0] == 1.0
    assert w04[1] < 0.0
    assert len(w04) > 2

    # Stationary white noise should reject unit root; random walk should not
    rng = np.random.default_rng(7)
    rw = np.cumsum(rng.normal(0.0, 1.0, size=200))
    wn = rng.normal(0.0, 1.0, size=200)
    t_rw, crit = adf_test_stat(rw, max_lags=1)
    t_wn, _ = adf_test_stat(wn, max_lags=1)
    assert t_wn < crit
    assert t_rw > crit

    md = _make_ohlcv_market_data(n_days=160, n_assets=2)
    fixed_fd = FractionalDiffTransformer(d=0.45, weight_threshold=1e-3)
    assert fixed_fd.requires_fit is False
    _assert_future_perturbation_invariant(fixed_fd, md, cutoff_pos=100)

    auto_fd = FractionalDiffTransformer(
        auto_calibrate=True, weight_threshold=1e-3, max_width=40
    )
    assert auto_fd.requires_fit is True
    with pytest.raises(UnfittedTransformerError):
        auto_fd.transform(md)
    out_auto = auto_fd.fit_transform(md)
    assert "fracdiff_price" in out_auto.features
    assert all(0.0 <= d <= 1.0 for d in auto_fd.calibrated_d_.values())


def test_liquidity_microstructure_and_semivariance_range_vols() -> None:
    md = _make_ohlcv_market_data(n_days=120, n_assets=3)

    liq = LiquidityMicrostructureTransformer(window=15)
    out_liq = liq.transform(md)
    for k in liq.produces:
        assert k in out_liq.features
    vpin = out_liq.features["vpin_proxy"].dropna()
    assert ((vpin >= 0.0) & (vpin <= 1.0)).all().all()
    assert (out_liq.features["spread_roll"].dropna() >= 0.0).all().all()
    assert (out_liq.features["spread_corwin_schultz"].dropna() >= 0.0).all().all()
    _assert_future_perturbation_invariant(liq, md, cutoff_pos=75)

    # Signed-volume VPIN branch and price-only fallback
    signed_feats = dict(md.features)
    signed_feats["buy_vol"] = md.features["volume"] * 0.6
    signed_feats["sell_vol"] = md.features["volume"] * 0.4
    md_signed = MarketData(prices=md.prices, features=signed_feats)
    out_signed = LiquidityMicrostructureTransformer(
        window=15, buy_volume_key="buy_vol", sell_volume_key="sell_vol"
    ).transform(md_signed)
    assert np.allclose(out_signed.features["vpin_proxy"].dropna(), 0.2, atol=1e-6)

    md_price_only = MarketData(prices=md.prices)
    out_po = liq.transform(md_price_only)
    assert out_po.features["liquidity_amihud"].isna().all().all()
    assert out_po.features["spread_roll"].notna().sum().sum() > 0

    rv_tf = RealizedVolatilityAndSemivarianceTransformer(window=20)
    out_rv = rv_tf.transform(md)
    asym = out_rv.features["semivar_asymmetry"].dropna()
    assert ((asym >= -1.0) & (asym <= 1.0)).all().all()
    assert (out_rv.features["vol_garman_klass"].dropna() > 0.0).all().all()
    assert (out_rv.features["vol_yang_zhang"].dropna() > 0.0).all().all()
    _assert_future_perturbation_invariant(rv_tf, md, cutoff_pos=75)


def test_causal_minirocket_entropy_denoising_and_ibs_tsmom() -> None:
    md = _make_ohlcv_market_data(n_days=140, n_assets=3)

    # 1. Causal MiniRocket (online & fitted)
    mr = CausalMiniRocketTransformer(
        dilations=(1, 2),
        ppv_window=15,
        n_kernels=6,
        bias_window=30,
        emit_individual=True,
    )
    out_mr = mr.transform(md)
    ppv_mean = out_mr.features["minirocket_ppv_mean"].dropna()
    assert ((ppv_mean >= 0.0) & (ppv_mean <= 1.0)).all().all()
    assert "minirocket_k0_d1" in out_mr.features
    _assert_future_perturbation_invariant(mr, md, cutoff_pos=95)

    mr_fit = CausalMiniRocketTransformer(
        dilations=(1, 2), ppv_window=15, n_kernels=4, bias_mode="fitted"
    )
    assert mr_fit.requires_fit is True
    with pytest.raises(UnfittedTransformerError):
        mr_fit.transform(md)
    out_mr_fit = mr_fit.fit_transform(md)
    assert out_mr_fit.features["minirocket_ppv_mean"].notna().sum().sum() > 0

    # 2. Entropy: random series has higher permutation entropy than monotonic trend
    ent_tf = EntropyTransformer(window=25)
    out_ent = ent_tf.transform(md)
    perm = out_ent.features["entropy_perm"].dropna()
    assert ((perm >= 0.0) & (perm <= 1.0)).all().all()
    _assert_future_perturbation_invariant(ent_tf, md, cutoff_pos=95)

    idx_e = pd.date_range("2025-01-01", periods=60, freq="B")
    rng = np.random.default_rng(11)
    trend_noise_md = MarketData(
        prices=pd.DataFrame(
            {
                "TREND": np.linspace(100.0, 200.0, 60),
                "NOISE": 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 60))),
            },
            index=idx_e,
        )
    )
    ent_cmp = EntropyTransformer(window=30, use_returns=False).transform(trend_noise_md)
    assert (
        ent_cmp.features["entropy_perm"]["NOISE"].iloc[-1]
        > ent_cmp.features["entropy_perm"]["TREND"].iloc[-1]
    )

    # 3. Causal MODWT + One-sided HP
    den_haar = CausalDenoisingTransformer(levels=3, wavelet="haar", hp_window=30)
    out_den = den_haar.transform(md)
    log_p = np.log(md.prices)
    np.testing.assert_allclose(
        (out_den.features["hp_trend"] + out_den.features["hp_cycle"]).dropna(),
        log_p.loc[out_den.features["hp_trend"].dropna().index],
        atol=1e-10,
    )
    _assert_future_perturbation_invariant(den_haar, md, cutoff_pos=95)

    den_db4 = CausalDenoisingTransformer(levels=2, wavelet="db4", include_hp=False)
    _assert_future_perturbation_invariant(den_db4, md, cutoff_pos=95)

    # 4. IBS & TSMOM
    ibs_ts = IBSAndTSMOMTransformer(horizons=(10, 21), vol_window=15, clip_z=3.0)
    out_it = ibs_ts.transform(md)
    ibs_v = out_it.features["ibs"].dropna()
    assert ((ibs_v >= 0.0) & (ibs_v <= 1.0)).all().all()
    mom_v = out_it.features["tsmom_21d"].dropna()
    assert ((mom_v >= -3.0) & (mom_v <= 3.0)).all().all()
    _assert_future_perturbation_invariant(ibs_ts, md, cutoff_pos=95)
