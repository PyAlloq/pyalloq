"""Opinionated preset feature pipelines for Classical, Deep Learning, and RL consumers."""

from __future__ import annotations

from collections.abc import Sequence

from pyalloq_core.features import FeatureRole

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.pipeline import TemporalFeaturePipeline
from pyalloq_features.governance import (
    CausalOrthogonalizer,
    RedundancyPruner,
    RollingRankICSelector,
)
from pyalloq_features.scalers.rolling import RollingRobustScaler
from pyalloq_features.transformers import (
    AbsorptionRatioTransformer,
    CausalDenoisingTransformer,
    EntropyTransformer,
    FractionalDiffTransformer,
    IBSAndTSMOMTransformer,
    LiquidityMicrostructureTransformer,
    LogSignatureTransformer,
    MarchenkoPasturExcessTransformer,
    RankGaussTransformer,
    RealizedVolatilityAndSemivarianceTransformer,
    SectorNeutralizer,
)


def make_classical_feature_pipeline(
    *,
    fracdiff_d: float = 0.4,
    horizons: Sequence[int] = (21, 63, 126),
    vol_window: int = 21,
    spectral_window: int = 60,
    include_sector_neutral: bool = True,
    include_governance: bool = True,
    top_k_features: int | None = None,
) -> TemporalFeaturePipeline:
    """Build a preset DAG pipeline for classical estimators, Black-Litterman, and convex solvers."""
    steps: list[BaseFeatureTransformer] = [
        FractionalDiffTransformer(d=fracdiff_d),
        IBSAndTSMOMTransformer(horizons=horizons, vol_window=vol_window),
        LiquidityMicrostructureTransformer(window=vol_window),
        RealizedVolatilityAndSemivarianceTransformer(window=vol_window),
        AbsorptionRatioTransformer(window=spectral_window),
        MarchenkoPasturExcessTransformer(window=spectral_window),
    ]
    alpha_targets = ["fracdiff_price", *(f"tsmom_{h}d" for h in horizons)]
    if include_sector_neutral:
        steps.append(
            SectorNeutralizer(
                target_features=alpha_targets, method="zscore", suffix="sn"
            )
        )
        steps.append(
            RankGaussTransformer(
                target_features=[f"{k}_sn" for k in alpha_targets], suffix="rg"
            )
        )
    else:
        steps.append(RankGaussTransformer(target_features=alpha_targets, suffix="rg"))

    if include_governance:
        steps.append(RedundancyPruner(max_corr=0.92, roles=(FeatureRole.ALPHA,)))
        steps.append(
            RollingRankICSelector(
                horizon=5, top_k=top_k_features, roles=(FeatureRole.ALPHA,)
            )
        )

    return TemporalFeaturePipeline(steps)


def make_dl_feature_pipeline(
    *,
    fracdiff_d: float = 0.4,
    wavelet_levels: int = 3,
    vol_window: int = 21,
    spectral_window: int = 60,
    scale_window: int = 63,
) -> TemporalFeaturePipeline:
    """Build a purely causal-online preset pipeline for Deep Learning (``MarketDataset``, TFT, ``TimesFM``)."""
    steps: list[BaseFeatureTransformer] = [
        FractionalDiffTransformer(d=fracdiff_d),
        CausalDenoisingTransformer(
            levels=wavelet_levels, wavelet="haar", hp_window=max(30, spectral_window)
        ),
        IBSAndTSMOMTransformer(horizons=(21, 63), vol_window=vol_window),
        LiquidityMicrostructureTransformer(window=vol_window),
        RealizedVolatilityAndSemivarianceTransformer(window=vol_window),
        LogSignatureTransformer(window=min(15, max(5, vol_window))),
        AbsorptionRatioTransformer(window=spectral_window),
        MarchenkoPasturExcessTransformer(window=spectral_window),
        RollingRobustScaler(
            target_features=["fracdiff_price", "hp_cycle", "logsig_norm"],
            window=scale_window,
            in_place=False,
        ),
    ]
    return TemporalFeaturePipeline(steps)


def make_rl_feature_pipeline(
    *,
    horizons: Sequence[int] = (21, 63),
    vol_window: int = 21,
    spectral_window: int = 60,
    scale_window: int = 63,
    n_ortho_components: int | None = 6,
) -> TemporalFeaturePipeline:
    """Build a compact stationary preset pipeline for RL environments (``PortfolioGymEnv`` / ``POMDPPortfolioEnv``)."""
    mom_keys = [f"tsmom_{h}d" for h in horizons]
    steps: list[BaseFeatureTransformer] = [
        IBSAndTSMOMTransformer(horizons=horizons, vol_window=vol_window),
        LiquidityMicrostructureTransformer(window=vol_window),
        RealizedVolatilityAndSemivarianceTransformer(window=vol_window),
        EntropyTransformer(
            window=max(20, vol_window), include_apen=False, include_sampen=False
        ),
        AbsorptionRatioTransformer(window=spectral_window),
        MarchenkoPasturExcessTransformer(window=spectral_window),
        RollingRobustScaler(
            target_features=[*mom_keys, "semivar_asymmetry"],
            window=scale_window,
            in_place=False,
        ),
    ]
    if n_ortho_components is not None:
        steps.append(
            CausalOrthogonalizer(
                method="pca",
                n_components=n_ortho_components,
                roles=(FeatureRole.ALPHA,),
                drop_originals=True,
            )
        )
    return TemporalFeaturePipeline(steps)


__all__ = [
    "make_classical_feature_pipeline",
    "make_dl_feature_pipeline",
    "make_rl_feature_pipeline",
]
