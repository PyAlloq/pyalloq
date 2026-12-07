from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.data import MarketData
from pyalloq_core.features import (
    FeatureMeta,
    FeatureRole,
    FeatureScope,
    RelationalTensor,
)
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_features.core import BaseFeatureTransformer, TemporalFeaturePipeline

from pyalloq.classical.estimators.returns.classical.ewma import EWMAReturnEstimator
from pyalloq.classical.optimizers.naive import EqualWeightAllocator
from pyalloq.dl.dataset import MarketDataset
from pyalloq.rl.envs.pomdp_env import POMDPPortfolioEnv
from pyalloq.rl.envs.portfolio_env import PortfolioGymEnv


def _build_multi_modal_market_data(n_days: int = 80) -> MarketData:
    idx = pd.date_range("2025-01-02", periods=n_days, freq="B")
    rng = np.random.default_rng(123)
    assets = ["AAPL", "MSFT", "NVDA"]
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=(n_days, 3)), axis=0)),
        index=idx,
        columns=assets,
    )
    alpha_df = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_days, 3)), index=idx, columns=assets
    )
    # Multi-column macro DataFrame (T x 3) with non-asset column names
    macro_df = pd.DataFrame(
        {
            "vix": np.linspace(15.0, 25.0, n_days),
            "yc_slope": np.linspace(-0.2, 0.8, n_days),
            "hy_oas": np.linspace(3.0, 4.5, n_days),
        },
        index=idx,
    )
    # Relational tensor updated monthly/every 20 bars
    rel_snaps = {
        idx[0]: np.eye(3),
        idx[20]: np.full((3, 3), 0.3) + 0.7 * np.eye(3),
        idx[40]: np.full((3, 3), 0.6) + 0.4 * np.eye(3),
    }
    rel = RelationalTensor(rel_snaps, assets=assets, name="corr_graph")
    meta = {
        "mom": FeatureMeta(
            name="mom", scope=FeatureScope.ASSET, role=FeatureRole.ALPHA
        ),
        "macro_panel": FeatureMeta(
            name="macro_panel", scope=FeatureScope.MACRO, role=FeatureRole.REGIME
        ),
        "corr_graph": FeatureMeta(
            name="corr_graph",
            scope=FeatureScope.RELATIONAL,
            role=FeatureRole.RELATIONAL,
        ),
    }
    return MarketData(
        prices=prices,
        features={"mom": alpha_df, "macro_panel": macro_df},
        feature_metadata=meta,
        relational_features={"corr_graph": rel},
    )


def test_market_dataset_multicolumn_macro_and_relational() -> None:
    md = _build_multi_modal_market_data(n_days=50)

    # 1. Default broadcast mode: returns (X, y) and broadcasts all 3 macro cols (no silent zeros!)
    ds_broadcast = MarketDataset(md, lookback_window=10, horizon=1)
    x0, y0 = ds_broadcast[0]
    # Channels: 1 (returns) + 1 (mom) + 3 (macro_panel) = 5
    assert x0.shape == (10, 3, 5)
    assert y0.shape == (1, 3)
    # Macro channels 2, 3, 4 must be non-zero and identical across assets
    assert torch.all(x0[:, :, 2] > 0.0)
    assert torch.allclose(x0[:, 0, 2], x0[:, 1, 2])
    assert torch.allclose(x0[:, 0, 4], x0[:, 2, 4])

    # 2. Separate macro + relational + get_sample_dict + role filtering
    ds_rich = MarketDataset(
        md,
        lookback_window=10,
        horizon=1,
        separate_macro=True,
        return_relational="corr_graph",
    )
    x_rich, y_rich = ds_rich[25]
    assert x_rich.shape == (10, 3, 2)  # returns + mom only
    assert y_rich.shape == (1, 3)
    sample = ds_rich.get_sample_dict(25)
    assert sample["x"].shape == (10, 3, 2)
    assert sample["macro"].shape == (10, 3)  # 3 macro columns separated
    assert sample["relational"].shape == (3, 3)
    # Decision date at idx=25 is dates[25 + 10 - 1] = idx[35] (since 1 row dropped for pct_change)
    assert torch.isclose(
        sample["relational"][0, 1], torch.tensor(0.3, dtype=torch.float32)
    )

    # Role filter keeping only REGIME (macro_panel)
    ds_regime = MarketDataset(
        md,
        lookback_window=10,
        horizon=1,
        feature_roles=(FeatureRole.REGIME,),
        separate_macro=True,
    )
    x_reg, _ = ds_regime[0]
    assert x_reg.shape == (10, 3, 1)  # returns only; macro went to macro_data
    assert ds_regime.get_macro_window(0).shape == (10, 3)


def test_rl_envs_handle_multicolumn_macro_without_duplication() -> None:
    md = _build_multi_modal_market_data(n_days=50)

    # PortfolioGymEnv packs ASSET once per asset (3) + MACRO once (3), NOT 3*3
    env = PortfolioGymEnv(md, lookback_window=10)
    expected_dim = (
        3 + (10 * 3) + (1 * 3) + 3 + 3 + 2
    )  # w + ret + mom + macro(3) + vols + 2
    assert env.state_dim == expected_dim
    obs, _ = env.reset()
    assert obs.shape == (expected_dim,)
    assert obs.shape == env.observation_space.shape
    assert np.all(np.isfinite(obs))

    # POMDPPortfolioEnv handles multi-column macro cleanly without np.tile wraparound
    pomdp = POMDPPortfolioEnv(md, lookback_window=10)
    # Channels: 1 (returns) + 1 (mom) + 3 (macro_panel) = 5
    assert pomdp.n_features == 5
    p_obs, _ = pomdp.reset()
    assert p_obs["market_state"].shape == (10, 3, 5)
    # Macro channel 2 (vix) should be constant across assets at each timestep
    np.testing.assert_allclose(
        p_obs["market_state"][:, 0, 2], p_obs["market_state"][:, 2, 2]
    )


class _SpyOnlineTransform(BaseFeatureTransformer):
    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires = ()
    produces = ("online_sig",)
    requires_fit = False

    def __init__(self) -> None:
        self.call_count = 0

    def transform(self, data: MarketData) -> MarketData:
        self.call_count += 1
        sig = data.prices.pct_change().fillna(0.0)
        return self._attach(data, features={"online_sig": sig})


class _SpyStatefulTransform(BaseFeatureTransformer):
    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires = ("online_sig",)
    produces = ("fold_z",)
    requires_fit = True

    def __init__(self, record_fit_ends: list[pd.Timestamp]) -> None:
        self.record_fit_ends = record_fit_ends
        self.mean_: pd.Series | None = None

    def __deepcopy__(self, memo: dict[int, object]) -> _SpyStatefulTransform:
        # Keep shared test-log reference while cloning isolated fitted state
        return _SpyStatefulTransform(self.record_fit_ends)

    def fit(self, data: MarketData, *, context=None) -> _SpyStatefulTransform:
        self.record_fit_ends.append(pd.Timestamp(data.prices.index[-1]))
        self.mean_ = data.features["online_sig"].mean(axis=0)
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        assert self.mean_ is not None
        return self._attach(
            data, features={"fold_z": data.features["online_sig"] - self.mean_}
        )


class _FeatureReadingAllocator(EqualWeightAllocator):
    def __init__(self, observed_means: list[float]) -> None:
        super().__init__()
        self.observed_means = observed_means

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame,
        expected_returns=None,
        **kwargs,
    ):
        assert "fold_z" in data.features
        self.observed_means.append(float(data.features["fold_z"].iloc[-1].mean()))
        return super().allocate(
            data, cov_matrix, expected_returns=expected_returns, **kwargs
        )


def test_walk_forward_engine_fits_stateful_pipeline_per_fold_without_leakage() -> None:
    md = _build_multi_modal_market_data(n_days=90)
    fit_ends: list[pd.Timestamp] = []
    obs_means_orig: list[float] = []

    spy_online = _SpyOnlineTransform()
    spy_stateful = _SpyStatefulTransform(fit_ends)
    feat_pipe = TemporalFeaturePipeline([spy_online, spy_stateful])

    strat = StrategyPipeline(
        allocator=_FeatureReadingAllocator(obs_means_orig),
        returns_estimator=EWMAReturnEstimator(),
    )
    engine = WalkForwardEngine(
        pipeline=strat,
        splitter=RollingWindowSplitter(lookback_window=30),
        rebalance_freq="ME",
        feature_pipeline=feat_pipe,
        track_trial=False,
    )
    res_orig = engine.run(md)
    assert spy_online.call_count == 1  # online prefix ran exactly once
    assert len(fit_ends) >= 2
    assert len(obs_means_orig) == len(fit_ends)

    # Corrupt prices strictly after the first rebalance fold -> fold 0 must be identical!
    first_fold_end = fit_ends[0]
    corrupted_prices = md.prices.copy()
    corrupted_prices.loc[corrupted_prices.index > first_fold_end] *= 5.0
    md_corrupted = MarketData(prices=corrupted_prices)

    fit_ends_corr: list[pd.Timestamp] = []
    obs_means_corr: list[float] = []
    pipe_corr = TemporalFeaturePipeline(
        [_SpyOnlineTransform(), _SpyStatefulTransform(fit_ends_corr)]
    )
    engine_corr = WalkForwardEngine(
        pipeline=StrategyPipeline(
            allocator=_FeatureReadingAllocator(obs_means_corr),
            returns_estimator=EWMAReturnEstimator(),
        ),
        splitter=RollingWindowSplitter(lookback_window=30),
        rebalance_freq="ME",
        feature_pipeline=pipe_corr,
        track_trial=False,
    )
    res_corr = engine_corr.run(md_corrupted)

    assert fit_ends[0] == fit_ends_corr[0]
    assert np.isclose(obs_means_orig[0], obs_means_corr[0])
    pd.testing.assert_series_equal(
        res_orig.weights.loc[first_fold_end],
        res_corr.weights.loc[first_fold_end],
    )
