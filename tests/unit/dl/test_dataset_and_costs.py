import numpy as np
import pandas as pd
import pytest
import torch
from pyalloq_backtest.costs import FlatBpsCostModel
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

from pyalloq.dl.costs import TorchCostAdapter
from pyalloq.dl.dataset import MarketDataset


@pytest.mark.dl
class TestMarketDataset:
    def test_dataset_without_features(self, synthetic_market_data: MarketData) -> None:
        # Create MarketData without additional features
        clean_data = MarketData(
            prices=synthetic_market_data.prices,
            risk_free_rate=0.02,
        )
        lookback = 30
        horizon = 5
        dataset = MarketDataset(clean_data, lookback_window=lookback, horizon=horizon)

        n_returns = len(clean_data.prices) - 1
        expected_len = n_returns - lookback - horizon + 1
        assert len(dataset) == expected_len

        x, y = dataset[0]
        # X: (Lookback, N_assets, 1 feature)
        assert x.shape == (lookback, len(clean_data.assets), 1)
        # y: (Horizon, N_assets)
        assert y.shape == (horizon, len(clean_data.assets))
        assert isinstance(x, torch.Tensor)
        assert isinstance(y, torch.Tensor)

    def test_dataset_with_features(self, synthetic_market_data: MarketData) -> None:
        lookback = 40
        horizon = 1
        dataset = MarketDataset(
            synthetic_market_data, lookback_window=lookback, horizon=horizon
        )

        n_features = 1 + len(synthetic_market_data.features or {})
        x, y = dataset[0]
        assert x.shape == (lookback, len(synthetic_market_data.assets), n_features)
        # Horizon 1 is unsqueezed to (1, N_assets)
        assert y.shape == (1, len(synthetic_market_data.assets))

    def test_dataset_too_short_raises_value_error(self) -> None:
        dates = pd.date_range("2023-01-01", periods=10, freq="B")
        prices = pd.DataFrame({"A": np.linspace(10, 15, 10)}, index=dates)
        short_data = MarketData(prices=prices)

        with pytest.raises(ValueError, match="too short"):
            MarketDataset(short_data, lookback_window=20, horizon=1)

    @staticmethod
    def _build_leading_gap_data(later_value: float) -> MarketData:
        dates = pd.bdate_range("2024-01-02", periods=40)
        rng = np.random.default_rng(7)
        assets = ["A", "B", "C"]
        prices = pd.DataFrame(
            100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(40, 3)), axis=0)),
            index=dates,
            columns=assets,
        )
        sentiment = pd.DataFrame(np.nan, index=dates, columns=assets)
        sentiment.iloc[25:, :] = later_value
        sentiment.iloc[28:30, :] = np.nan  # interior gap after first observation

        macro_sent = pd.DataFrame(np.nan, index=dates, columns=["macro_sent"])
        macro_sent.iloc[25:, 0] = later_value
        macro_sent.iloc[28:30, 0] = np.nan  # interior gap after first observation

        return MarketData(
            prices=prices,
            features={"sentiment": sentiment, "macro_sent": macro_sent},
            feature_metadata={
                "sentiment": FeatureMeta(
                    name="sentiment",
                    scope=FeatureScope.ASSET,
                    role=FeatureRole.ALPHA,
                ),
                "macro_sent": FeatureMeta(
                    name="macro_sent",
                    scope=FeatureScope.MACRO,
                    role=FeatureRole.REGIME,
                ),
            },
        )

    def test_no_lookahead_leak_on_leading_feature_and_macro_gaps(self) -> None:
        md_a = self._build_leading_gap_data(5.0)
        md_b = self._build_leading_gap_data(-999.0)

        # Default allow_ragged=False, broadcast macro
        ds_a = MarketDataset(md_a, lookback_window=10, horizon=1)
        ds_b = MarketDataset(md_b, lookback_window=10, horizon=1)

        # Window strictly before day 25 (df_returns[13:23] -> dates[14:24])
        xa_early, _ = ds_a[13]
        xb_early, _ = ds_b[13]
        assert xa_early.shape == (10, 3, 3)
        assert torch.all(xa_early[:, :, 1:] == 0.0)
        assert torch.equal(xa_early, xb_early)

        # Window spanning day 25 and interior gap (df_returns[22:32] -> dates[23:33])
        xa_late, _ = ds_a[22]
        xb_late, _ = ds_b[22]
        assert torch.all(xa_late[:2, :, 1:] == 0.0)
        assert torch.all(xb_late[:2, :, 1:] == 0.0)
        assert torch.allclose(xa_late[2:, :, 1:], torch.full((8, 3, 2), 5.0))
        assert torch.allclose(xb_late[2:, :, 1:], torch.full((8, 3, 2), -999.0))

        # separate_macro=True mode
        ds_a_sep = MarketDataset(
            md_a, lookback_window=10, horizon=1, separate_macro=True
        )
        ds_b_sep = MarketDataset(
            md_b, lookback_window=10, horizon=1, separate_macro=True
        )
        ma_early = ds_a_sep.get_macro_window(13)
        mb_early = ds_b_sep.get_macro_window(13)
        assert ma_early is not None and mb_early is not None
        assert torch.all(ma_early == 0.0)
        assert torch.equal(ma_early, mb_early)

        ma_late = ds_a_sep.get_macro_window(22)
        mb_late = ds_b_sep.get_macro_window(22)
        assert ma_late is not None and mb_late is not None
        assert torch.all(ma_late[:2] == 0.0)
        assert torch.allclose(ma_late[2:], torch.full((8, 1), 5.0))
        assert torch.allclose(mb_late[2:], torch.full((8, 1), -999.0))

    def test_include_missing_indicators_marks_leading_gaps(self) -> None:
        md = self._build_leading_gap_data(5.0)

        # Default keeps original channel count
        ds_default = MarketDataset(md, lookback_window=10, horizon=1)
        x_default, _ = ds_default[22]
        assert x_default.shape == (10, 3, 3)

        # Broadcast mode with missingness indicators: ret, sent, sent_miss, macro, macro_miss
        ds_ind = MarketDataset(
            md, lookback_window=10, horizon=1, include_missing_indicators=True
        )
        x_ind, _ = ds_ind[22]
        assert x_ind.shape == (10, 3, 5)
        expected_miss = torch.cat(
            [torch.ones(2, 3), torch.zeros(8, 3)], dim=0
        )  # interior gap is ffilled -> 0.0
        assert torch.equal(x_ind[:, :, 2], expected_miss)
        assert torch.equal(x_ind[:, :, 4], expected_miss)
        assert torch.allclose(x_ind[2:, :, 1], torch.full((8, 3), 5.0))
        assert torch.allclose(x_ind[2:, :, 3], torch.full((8, 3), 5.0))

        # separate_macro=True with missingness indicators
        ds_sep_ind = MarketDataset(
            md,
            lookback_window=10,
            horizon=1,
            separate_macro=True,
            include_missing_indicators=True,
        )
        x_sep, _ = ds_sep_ind[22]
        macro_sep = ds_sep_ind.get_macro_window(22)
        assert x_sep.shape == (10, 3, 3)
        assert torch.equal(x_sep[:, :, 2], expected_miss)
        assert macro_sep is not None and macro_sep.shape == (10, 2)
        expected_macro_miss = torch.cat([torch.ones(2), torch.zeros(8)], dim=0)
        assert torch.equal(macro_sep[:, 1], expected_macro_miss)
        assert torch.allclose(macro_sep[2:, 0], torch.full((8,), 5.0))


@pytest.mark.dl
class TestTorchCostAdapter:
    def test_flat_cost_adapter(self) -> None:
        cost_model = FlatBpsCostModel(bps=10.0)
        adapter = TorchCostAdapter(cost_model=cost_model)

        weights_delta = torch.tensor([[0.1, -0.1], [0.2, -0.2]], dtype=torch.float32)
        costs = adapter(weights_delta)

        # Expected: abs(delta) * (10 / 10000)
        expected = torch.abs(weights_delta) * 0.001
        assert torch.allclose(costs, expected)

    def test_cost_adapter_with_volume(self) -> None:
        cost_model = FlatBpsCostModel(bps=5.0)
        adapter = TorchCostAdapter(cost_model=cost_model)

        weights_delta = torch.tensor([[0.1, -0.1]], dtype=torch.float32)
        volume = torch.tensor([[10000.0, 20000.0]], dtype=torch.float32)

        costs = adapter(weights_delta, volume=volume)
        assert costs.shape == weights_delta.shape
