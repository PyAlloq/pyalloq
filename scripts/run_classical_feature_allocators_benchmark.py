"""Walk-forward benchmark comparing classical non-Markowitz feature & geometric allocators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_backtest.costs import FlatBpsCostModel
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq import (
    EllipsoidalRobustAllocator,
    EntropyPoolingAllocator,
    EqualWeightAllocator,
    FactorEntropyPoolingAllocator,
    FeatureProjectionAllocator,
    MarkowitzAllocator,
    MAXSERAllocator,
    MinTorsionENBAllocator,
    ParametricPolicyAllocator,
    PolytopeCenterAllocator,
    RiskParityAllocator,
)


def build_synthetic_multifactor_universe(
    n_days: int = 500,
    n_assets: int = 23,
    seed: int = 2026,
) -> MarketData:
    """Create a synthetic N=23 asset, K=10 feature multi-factor universe with macro VIX."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02", periods=n_days, freq="B")
    assets = [f"ASSET_{i:02d}" for i in range(n_assets)]

    feat_names = [f"alpha_{k}" for k in range(6)] + [f"risk_{k}" for k in range(4)]
    feat_arrays = {
        name: rng.normal(0.0, 1.0, size=(n_days, n_assets)) for name in feat_names
    }

    # Latent factor returns + signal-driven alpha + idiosyncratic noise
    f_mkt = rng.normal(0.0003, 0.008, size=(n_days, 1))
    f_style = rng.normal(0.0, 0.004, size=(n_days, 3))
    loadings = rng.normal(0.0, 0.5, size=(n_assets, 3))
    idio = rng.normal(0.0, 0.011, size=(n_days, n_assets))

    rets = np.zeros((n_days, n_assets), dtype=np.float64)
    rets[1:] = (
        f_mkt[1:]
        + f_style[1:] @ loadings.T
        + 0.0014 * feat_arrays["alpha_0"][:-1]
        + 0.0009 * feat_arrays["alpha_1"][:-1]
        - 0.0006 * feat_arrays["alpha_2"][:-1]
        + idio[1:]
    )

    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)),
        index=idx,
        columns=assets,
    )
    macro_vix = pd.DataFrame(
        {"vix": np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.35, n_days)), 10.0, 45.0)},
        index=idx,
    )
    features: dict[str, pd.DataFrame] = {
        name: pd.DataFrame(arr, index=idx, columns=assets)
        for name, arr in feat_arrays.items()
    }
    features["macro_vix"] = macro_vix

    feature_metadata = {
        name: FeatureMeta(
            name,
            FeatureScope.ASSET,
            FeatureRole.ALPHA if name.startswith("alpha_") else FeatureRole.RISK,
        )
        for name in feat_names
    }
    feature_metadata["macro_vix"] = FeatureMeta(
        "macro_vix", FeatureScope.MACRO, FeatureRole.REGIME
    )
    sectors = {a: f"SEC_{i % 4}" for i, a in enumerate(assets)}
    cs = pd.DataFrame({"sector": pd.Series(sectors)})
    return MarketData(
        assets=assets,
        prices=prices,
        features=features,
        feature_metadata=feature_metadata,
        cross_sectional=cs,
    )


def main() -> None:
    data = build_synthetic_multifactor_universe()
    assets = data.assets
    directions = {"alpha_0": 1, "alpha_1": 1, "alpha_2": -1}

    strategies = {
        "EqualWeight": EqualWeightAllocator(tickers=assets),
        "Markowitz": MarkowitzAllocator(tickers=assets),
        "PPP (MV + ElasticNet)": ParametricPolicyAllocator(
            tickers=assets,
            annualize_objective=True,
            l1_reg=1e-3,
            l2_reg=1e-2,
            turnover_cost_bps=5.0,
        ),
        "EntropyPooling (Scenario)": EntropyPoolingAllocator(
            tickers=assets,
            n_scenarios=400,
            solver="weighted_cvar",
            feature_keys=["alpha_0", "alpha_1", "alpha_2"],
            feature_directions=directions,
            hurdle_sharpe=0.10,
        ),
        "FactorEntropyPooling": FactorEntropyPoolingAllocator(
            tickers=assets,
            n_factors=4,
            confidence=0.75,
            feature_keys=["alpha_0", "alpha_1", "alpha_2"],
            feature_directions=directions,
            update_covariance=True,
        ),
        "MinTorsionENB (w/ Resid)": MinTorsionENBAllocator(
            tickers=assets,
            factor_source="features",
            include_residual_bet=True,
        ),
        "EllipsoidalRobust (Feat-Res)": EllipsoidalRobustAllocator(
            tickers=assets,
            ellipsoid_scale=0.25,
            kappa_sigma=0.1,
            uncertainty_cov_mode="feature_residual",
            use_features=True,
        ),
        "MAXSER-PR (Simplex)": MAXSERAllocator(
            tickers=assets,
            target_volatility=0.15,
            fully_invested=True,
            long_only=True,
        ),
        "FeatureProjection (IPCA+a)": FeatureProjectionAllocator(
            tickers=assets,
            mode="ipca",
            n_factors=3,
            include_alpha=True,
            benchmark="equal",
            active_scale=0.5,
            meta_allocator=RiskParityAllocator(),
            enforce_constraints=True,
        ),
        "PolytopeCenter (Chebyshev)": PolytopeCenterAllocator(
            tickers=assets,
            center_type="chebyshev",
            feature_directions=directions,
            default_feature_tilt=0.1,
        ),
    }

    rows = []
    for name, alloc in strategies.items():
        engine = WalkForwardEngine(
            pipeline=StrategyPipeline(allocator=alloc),
            splitter=RollingWindowSplitter(lookback_window=126),
            cost_model=FlatBpsCostModel(bps=5.0),
            rebalance_freq="ME",
            track_trial=False,
        )
        res = engine.run(data)
        ts = res.tear_sheet["Value"]
        avg_to = float(res.turnover.mean()) * 252.0 if res.turnover is not None else 0.0
        rows.append(
            {
                "Strategy": name,
                "Ann. Return": float(ts.get("annualized_return", 0.0)),
                "Ann. Vol": float(ts.get("annualized_volatility", 0.0)),
                "Sharpe": float(ts.get("sharpe_ratio", 0.0)),
                "Max Drawdown": float(ts.get("maximum_drawdown", 0.0)),
                "Ann. Turnover": avg_to,
            }
        )

    df_summary = pd.DataFrame(rows).set_index("Strategy")
    print(df_summary.to_string(float_format=lambda x: f"{x:8.4f}"))


if __name__ == "__main__":
    main()
