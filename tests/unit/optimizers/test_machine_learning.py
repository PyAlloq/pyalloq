import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData

from pyalloq.classical.estimators.covariance.empirical import EmpiricalCovariance
from pyalloq.ml.optimizers.herc import HERCAllocator
from pyalloq.ml.optimizers.hrp import HRPAllocator
from pyalloq.ml.optimizers.nco import NCOAllocator
from pyalloq.presets import make_pipeline


class TestMachineLearningOptimizers:
    def test_hrp_allocator(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        hrp = HRPAllocator(tickers=sample_assets)
        res = hrp.allocate(synthetic_market_data, cov_matrix=cov)

        assert np.isclose(res.weights.sum(), 1.0, atol=1e-5)
        assert np.all(res.weights.values >= 0.0)
        assert list(res.weights.index) == sample_assets

    def test_hrp_collinear_asset_stability(
        self, collinear_market_data: MarketData
    ) -> None:
        cov = EmpiricalCovariance().estimate(collinear_market_data)
        tickers = list(collinear_market_data.prices.columns)
        hrp = HRPAllocator(tickers=tickers)
        res = hrp.allocate(collinear_market_data, cov_matrix=cov)

        # HRP should never produce negative or NaN weights, even with perfectly collinear assets
        assert not res.weights.isna().any()
        assert np.isclose(res.weights.sum(), 1.0, atol=1e-5)
        assert np.all(res.weights.values >= 0.0)

    def test_herc_allocator(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        herc = HERCAllocator(tickers=sample_assets)
        res = herc.allocate(synthetic_market_data, cov_matrix=cov)

        assert np.isclose(res.weights.sum(), 1.0, atol=1e-5)
        assert np.all(res.weights.values >= 0.0)
        assert list(res.weights.index) == sample_assets

    def test_nco_allocator(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        # 4 assets partitioned into 2 clusters
        nco = NCOAllocator(tickers=sample_assets, n_clusters=2)
        res = nco.allocate(synthetic_market_data, cov_matrix=cov)

        assert np.isclose(res.weights.sum(), 1.0, atol=1e-5)
        assert np.all(res.weights.values >= -1e-6)
        assert list(res.weights.index) == sample_assets

    def test_nco_deterministic_and_configurable_random_state(self) -> None:
        rng = np.random.default_rng(123)
        n_days, n_assets = 200, 10
        assets = [f"A{i}" for i in range(n_assets)]
        dates = pd.bdate_range("2023-01-02", periods=n_days)
        factors = rng.normal(0.0, 0.01, size=(n_days, 3))
        loadings = rng.normal(0.0, 1.0, size=(3, n_assets))
        rets = factors @ loadings + rng.normal(0.0, 0.005, size=(n_days, n_assets))
        prices = pd.DataFrame(
            100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=assets
        )
        md = MarketData(prices=prices)
        cov = EmpiricalCovariance().estimate(md)

        # Default random_state=42, n_init=10 is reproducible across calls and instances
        nco_1 = NCOAllocator(tickers=assets, n_clusters=4)
        res_1a = nco_1.allocate(md, cov_matrix=cov)
        res_1b = nco_1.allocate(md, cov_matrix=cov)
        res_2 = NCOAllocator(tickers=assets, n_clusters=4).allocate(md, cov_matrix=cov)

        pd.testing.assert_series_equal(res_1a.weights, res_1b.weights)
        pd.testing.assert_series_equal(res_1a.weights, res_2.weights)
        assert res_1a.metadata["cluster_labels"] == res_1b.metadata["cluster_labels"]
        assert res_1a.metadata["cluster_labels"] == res_2.metadata["cluster_labels"]
        assert res_1a.metadata["random_state"] == 42
        assert res_1a.metadata["n_init"] == 10

        # Custom random_state is reproducible and forwarded through make_pipeline
        res_7a = NCOAllocator(tickers=assets, n_clusters=4, random_state=7).allocate(
            md, cov_matrix=cov
        )
        res_7b = NCOAllocator(tickers=assets, n_clusters=4, random_state=7).allocate(
            md, cov_matrix=cov
        )
        pd.testing.assert_series_equal(res_7a.weights, res_7b.weights)
        assert res_7a.metadata["random_state"] == 7

        pipe = make_pipeline("nco", n_clusters=4, random_state=7)
        assert isinstance(pipe.allocator, NCOAllocator)
        assert pipe.allocator.random_state == 7
        assert pipe.allocator.n_init == 10
