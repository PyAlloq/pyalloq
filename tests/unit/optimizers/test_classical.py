import numpy as np
import pandas as pd
import pytest
from pyalloq_core.data import MarketData
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.results import OptimizationResult

from pyalloq.classical.estimators.covariance.empirical import EmpiricalCovariance
from pyalloq.classical.optimizers.cvar import CDaRAllocator, MeanCVaRAllocator
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator
from pyalloq.classical.optimizers.max_diversification import MaxDiversificationAllocator
from pyalloq.classical.optimizers.naive import (
    CustomWeightAllocator,
    EqualWeightAllocator,
    InverseVolatilityAllocator,
    MarketCapWeightAllocator,
    RandomAllocator,
)
from pyalloq.classical.optimizers.risk_budgeting import RiskBudgetingAllocator
from pyalloq.classical.optimizers.risk_parity import RiskParityAllocator


class TestClassicalOptimizers:
    def test_equal_weight_allocator(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        allocator = EqualWeightAllocator(tickers=sample_assets)
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        res = allocator.allocate(synthetic_market_data, cov_matrix=cov)

        assert np.isclose(res.weights.sum(), 1.0)
        for asset in sample_assets:
            assert np.isclose(res.weights[asset], 1.0 / len(sample_assets))

    def test_random_allocator(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        allocator = RandomAllocator(tickers=sample_assets, seed=42)
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        res = allocator.allocate(synthetic_market_data, cov_matrix=cov)

        assert np.isclose(res.weights.sum(), 1.0)
        assert np.all(res.weights.values >= 0.0)

    def test_markowitz_min_volatility_analytical_solution(self) -> None:
        # Two-asset analytical benchmark
        # Sigma = [[0.04, 0.0], [0.0, 0.09]]
        # Theoretical optimal weight w1 = sigma2^2 / (sigma1^2 + sigma2^2) = 0.09 / 0.13 = 9/13
        tickers = ["ASSET_1", "ASSET_2"]
        cov = pd.DataFrame(
            [[0.04, 0.0], [0.0, 0.09]],
            index=tickers,
            columns=tickers,
        )
        dates = pd.date_range("2023-01-01", periods=10, freq="B")
        data = MarketData(
            prices=pd.DataFrame(100.0, index=dates, columns=tickers), risk_free_rate=0.0
        )

        allocator = MarkowitzAllocator(
            tickers=tickers, objective=ObjectiveFunction.MIN_VOLATILITY
        )
        res = allocator.allocate(data=data, cov_matrix=cov)

        w = res.weights
        assert np.isclose(w.sum(), 1.0, atol=1e-5)
        np.testing.assert_allclose(w["ASSET_1"], 9.0 / 13.0, atol=1e-4)
        np.testing.assert_allclose(w["ASSET_2"], 4.0 / 13.0, atol=1e-4)

    def test_markowitz_min_volatility_variance_reduction(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        allocator = MarkowitzAllocator(
            tickers=sample_assets, objective=ObjectiveFunction.MIN_VOLATILITY
        )
        res = allocator.allocate(synthetic_market_data, cov_matrix=cov)

        w_opt = res.weights.values
        var_opt = float(w_opt.T @ cov.values @ w_opt)

        w_eq = np.ones(len(sample_assets)) / len(sample_assets)
        var_eq = float(w_eq.T @ cov.values @ w_eq)

        assert np.isclose(res.weights.sum(), 1.0, atol=1e-5)
        assert np.all(res.weights.values >= -1e-6)
        assert (
            var_opt <= var_eq + 1e-6
        ), "Min volatility portfolio must have variance <= equal weight portfolio"

    def test_markowitz_max_sharpe(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        mu = pd.Series([0.15, 0.12, 0.10, 0.08], index=sample_assets)
        allocator = MarkowitzAllocator(
            tickers=sample_assets, objective=ObjectiveFunction.MAX_SHARPE
        )
        res = allocator.allocate(
            synthetic_market_data, cov_matrix=cov, expected_returns=mu
        )

        assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
        assert np.all(res.weights.values >= -1e-6)

    def test_markowitz_max_sharpe_all_below_rf_holds_cash(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        from pyalloq_backtest import (
            FlatBpsCostModel,
            RollingWindowSplitter,
            WalkForwardEngine,
        )
        from pyalloq_core.interfaces import BaseReturnEstimator
        from pyalloq_core.pipeline import StrategyPipeline

        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        mu_low = pd.Series([0.01, 0.02, -0.01, 0.00], index=sample_assets)
        md_rf = MarketData(
            prices=synthetic_market_data.prices,
            risk_free_rate=0.05,
        )
        allocator = MarkowitzAllocator(
            tickers=sample_assets, objective=ObjectiveFunction.MAX_SHARPE
        )
        res = allocator.allocate(md_rf, cov_matrix=cov, expected_returns=mu_low)

        assert res.status == "ALL_CASH_FALLBACK"
        assert np.allclose(res.weights.to_numpy(), 0.0)
        assert res.expected_return == 0.05
        assert res.volatility == 0.0
        assert res.sharpe_ratio == 0.0

        # End-to-end WalkForwardEngine holds cash and earns risk-free rate
        class LowReturnEstimator(BaseReturnEstimator):
            def estimate(self, data: MarketData, **kwargs) -> pd.Series:
                return pd.Series(-0.02, index=data.prices.columns)

        dates = pd.date_range("2020-01-31", periods=36, freq="ME")
        prices = pd.DataFrame(
            {
                "A": 100.0 * (1.01 ** np.arange(len(dates))),
                "B": 100.0 * (1.02 ** np.arange(len(dates))),
            },
            index=dates,
        )
        md_m = MarketData(prices=prices, risk_free_rate=0.06)
        pipe = StrategyPipeline(
            allocator=MarkowitzAllocator(objective=ObjectiveFunction.MAX_SHARPE),
            returns_estimator=LowReturnEstimator(),
            cov_estimator=EmpiricalCovariance(),
        )
        engine = WalkForwardEngine(
            pipeline=pipe,
            splitter=RollingWindowSplitter(lookback_window=12),
            cost_model=FlatBpsCostModel(bps=0.0),
            rebalance_freq="ME",
            track_trial=False,
        )
        bt_res = engine.run(md_m)
        assert not bt_res.returns.empty
        assert np.allclose(bt_res.returns.to_numpy(), 0.06 / 12.0, atol=1e-12)

    def test_risk_parity_equal_risk_contributions(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        allocator = RiskParityAllocator(tickers=sample_assets)
        res = allocator.allocate(data=synthetic_market_data, cov_matrix=cov)

        w = res.weights.values
        assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
        assert np.all(w >= 0.0)

        # Mathematical Invariant: Total Risk Contribution TRC_i = w_i * (Sigma w)_i / sigma_p
        sigma_p = np.sqrt(w.T @ cov.values @ w)
        mrc = (cov.values @ w) / sigma_p
        trc = w * mrc

        # For equal risk parity, every asset's TRC must be equal: TRC_i = sigma_p / N
        expected_trc = sigma_p / len(sample_assets)
        np.testing.assert_allclose(
            trc, expected_trc, rtol=1e-2, err_msg="TRC must be equal across assets"
        )

    def test_max_diversification_ratio(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        allocator = MaxDiversificationAllocator(tickers=sample_assets)
        res = allocator.allocate(synthetic_market_data, cov_matrix=cov)

        w = res.weights.values
        assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
        assert np.all(w >= -1e-6)

        vols = np.sqrt(np.diag(cov.values))
        sigma_p = np.sqrt(w.T @ cov.values @ w)
        dr_opt = (w @ vols) / sigma_p

        w_eq = np.ones(len(sample_assets)) / len(sample_assets)
        sigma_p_eq = np.sqrt(w_eq.T @ cov.values @ w_eq)
        dr_eq = (w_eq @ vols) / sigma_p_eq

        assert (
            dr_opt >= dr_eq - 1e-4
        ), "Max diversification ratio must be >= equal weight diversification ratio"

    def test_risk_budgeting_allocator(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        budgets = pd.Series([0.4, 0.3, 0.2, 0.1], index=sample_assets)
        synthetic_market_data.features["risk_budgets"] = budgets

        allocator = RiskBudgetingAllocator(tickers=sample_assets)
        res = allocator.allocate(data=synthetic_market_data, cov_matrix=cov)

        assert np.isclose(res.weights.sum(), 1.0, atol=1e-4)
        assert np.all(res.weights.values >= 0.0)

    def test_inverse_volatility_and_market_cap_allocators(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        inv_vol = InverseVolatilityAllocator(tickers=sample_assets)
        res_iv = inv_vol.allocate(synthetic_market_data, cov_matrix=cov)
        assert np.isclose(res_iv.weights.sum(), 1.0)
        assert np.all(res_iv.weights.values > 0.0)

        mcaps = pd.DataFrame(
            {"market_cap": [400.0, 300.0, 200.0, 100.0]}, index=sample_assets
        )
        synthetic_market_data.cross_sectional = mcaps
        mcap_alloc = MarketCapWeightAllocator(tickers=sample_assets)
        res_mc = mcap_alloc.allocate(synthetic_market_data, cov_matrix=cov)
        np.testing.assert_allclose(
            res_mc.weights.values, np.array([0.4, 0.3, 0.2, 0.1]), atol=1e-6
        )

    def test_markowitz_constraints_and_efficient_frontier(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        mu = pd.Series([0.18, 0.14, 0.10, 0.06], index=sample_assets)

        # 1. Box bounds + Sector constraints + L2 regularization + Turnover constraint
        sector_map = {
            sample_assets[0]: "Tech",
            sample_assets[1]: "Tech",
            sample_assets[2]: "Finance",
            sample_assets[3]: "Finance",
        }
        w_prev = pd.Series(0.25, index=sample_assets)
        alloc_constrained = MarkowitzAllocator(
            tickers=sample_assets,
            objective=ObjectiveFunction.MAX_SHARPE,
            weight_bounds=(0.05, 0.50),
            l2_gamma=0.05,
            max_turnover=0.60,
            sector_mapper=sector_map,
            sector_upper={"Tech": 0.65},
            sector_lower={"Finance": 0.35},
        )
        res_c = alloc_constrained.allocate(
            synthetic_market_data,
            cov_matrix=cov,
            expected_returns=mu,
            current_weights=w_prev,
        )
        assert np.isclose(res_c.weights.sum(), 1.0, atol=1e-4)
        assert np.all(res_c.weights.values >= 0.05 - 1e-3)
        assert np.all(res_c.weights.values <= 0.50 + 1e-3)
        assert (
            res_c.weights[sample_assets[0]] + res_c.weights[sample_assets[1]]
            <= 0.65 + 1e-3
        )
        assert np.sum(np.abs(res_c.weights - w_prev)) <= 0.60 + 1e-3

        # 2. Dollar-neutral / Market-neutral portfolio
        alloc_mn = MarkowitzAllocator(
            tickers=sample_assets,
            objective=ObjectiveFunction.MAX_RETURN,
            weight_bounds=(-0.5, 0.5),
            market_neutral=True,
            max_leverage=1.0,
        )
        res_mn = alloc_mn.allocate(
            synthetic_market_data, cov_matrix=cov, expected_returns=mu
        )
        assert np.isclose(res_mn.weights.sum(), 0.0, atol=1e-4)
        assert np.sum(np.abs(res_mn.weights.values)) <= 1.0 + 1e-4

        # 3. Efficient Return & Efficient Risk & Frontier
        alloc_er = MarkowitzAllocator(
            tickers=sample_assets,
            objective=ObjectiveFunction.EFFICIENT_RETURN,
            target_return=0.12,
        )
        res_er = alloc_er.allocate(
            synthetic_market_data, cov_matrix=cov, expected_returns=mu
        )
        assert (
            res_er.expected_return is not None and res_er.expected_return >= 0.12 - 1e-3
        )

        alloc_risk = MarkowitzAllocator(
            tickers=sample_assets,
            objective=ObjectiveFunction.EFFICIENT_RISK,
            target_volatility=0.25,
        )
        res_risk = alloc_risk.allocate(
            synthetic_market_data, cov_matrix=cov, expected_returns=mu
        )
        assert res_risk.volatility is not None and res_risk.volatility <= 0.25 + 1e-3

        frontier = alloc_er.efficient_frontier(
            synthetic_market_data, cov_matrix=cov, expected_returns=mu, n_points=5
        )
        assert len(frontier) >= 3
        vols = [pt.volatility for pt in frontier if pt.volatility is not None]
        assert vols == sorted(vols, key=lambda v: round(v, 4))

    def test_mean_cvar_and_cdar_allocators(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        cov = EmpiricalCovariance().estimate(synthetic_market_data)
        mu = pd.Series([0.15, 0.12, 0.10, 0.08], index=sample_assets)

        cvar_alloc = MeanCVaRAllocator(
            tickers=sample_assets,
            beta=0.95,
            objective=ObjectiveFunction.MIN_CVAR,
            weight_bounds=(0.05, 0.60),
        )
        res_cvar = cvar_alloc.allocate(
            synthetic_market_data, cov_matrix=cov, expected_returns=mu
        )
        assert res_cvar.status == "OPTIMAL_CVAR"
        assert np.isclose(res_cvar.weights.sum(), 1.0, atol=1e-4)
        assert np.all(res_cvar.weights.values >= 0.05 - 1e-4)
        assert "daily_cvar" in res_cvar.metadata

        cdar_alloc = CDaRAllocator(
            tickers=sample_assets,
            beta=0.90,
            weight_bounds=(0.0, 0.70),
        )
        res_cdar = cdar_alloc.allocate(
            synthetic_market_data, cov_matrix=cov, expected_returns=mu
        )
        assert res_cdar.status == "OPTIMAL_CDAR"
        assert np.isclose(res_cdar.weights.sum(), 1.0, atol=1e-4)
        assert "cdar" in res_cdar.metadata

    def test_custom_weight_allocator_static_and_alignment(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        a0, a1 = sample_assets[0], sample_assets[1]
        alloc = CustomWeightAllocator({a0: 0.6, a1: 0.2}, name="MySubset")
        res = alloc.allocate(synthetic_market_data)
        assert res.status == "OPTIMAL_CUSTOM_WEIGHT"
        assert res.name == "MySubset"
        assert list(res.weights.index) == sample_assets
        assert np.isclose(res.weights[a0], 0.6)
        assert np.isclose(res.weights[a1], 0.2)
        assert np.allclose(res.weights.drop([a0, a1]).to_numpy(), 0.0)
        assert np.isclose(res.metadata["gross_exposure"], 0.8)
        assert np.isclose(res.metadata["net_exposure"], 0.8)

        # Unknown ticker ignored when strict=False, raises when strict=True
        alloc_unknown = CustomWeightAllocator({a0: 0.5, "MISSING_TKR": 0.5})
        res_unknown = alloc_unknown.allocate(synthetic_market_data)
        assert np.isclose(res_unknown.weights[a0], 0.5)
        assert np.isclose(res_unknown.weights.sum(), 0.5)

        alloc_strict = CustomWeightAllocator({a0: 0.5, "MISSING_TKR": 0.5}, strict=True)
        with pytest.raises(ValueError, match="Unknown ticker"):
            alloc_strict.allocate(synthetic_market_data)

        # Series and OptimizationResult inputs
        w_series = pd.Series({a0: 0.7, a1: 0.3})
        res_ser = CustomWeightAllocator(w_series).allocate(synthetic_market_data)
        assert np.isclose(res_ser.weights[a0], 0.7)
        assert np.isclose(res_ser.weights[a1], 0.3)

        opt_in = OptimizationResult(weights=w_series, status="OPTIMAL")
        res_opt = CustomWeightAllocator(opt_in).allocate(synthetic_market_data)
        pd.testing.assert_series_equal(res_opt.weights, res_ser.weights)

        # Positional list and ndarray with and without tickers
        pos_w = [0.4, 0.3, 0.2, 0.1]
        res_pos = CustomWeightAllocator(pos_w).allocate(synthetic_market_data)
        np.testing.assert_allclose(res_pos.weights.to_numpy(), pos_w)
        assert list(res_pos.weights.index) == sample_assets

        res_pos_tkr = CustomWeightAllocator(
            np.array([0.1, 0.2, 0.3, 0.4]), tickers=sample_assets
        ).allocate(synthetic_market_data)
        np.testing.assert_allclose(res_pos_tkr.weights.to_numpy(), [0.1, 0.2, 0.3, 0.4])

        with pytest.raises(ValueError, match="tickers length"):
            CustomWeightAllocator([0.5, 0.5], tickers=sample_assets)

        with pytest.raises(ValueError, match="does not match number of assets"):
            CustomWeightAllocator([0.5, 0.5]).allocate(synthetic_market_data)

    def test_custom_weight_allocator_exposure_and_normalization(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        a0, a1 = sample_assets[0], sample_assets[1]

        # Leverage and short weights preserved when normalize=False
        res_lev = CustomWeightAllocator({a0: 1.5, a1: -0.3}).allocate(
            synthetic_market_data
        )
        assert np.isclose(res_lev.weights[a0], 1.5)
        assert np.isclose(res_lev.weights[a1], -0.3)
        assert np.isclose(res_lev.metadata["gross_exposure"], 1.8)
        assert np.isclose(res_lev.metadata["net_exposure"], 1.2)

        # normalize=True rescales non-zero sum to 1.0
        res_norm = CustomWeightAllocator({a0: 3.0, a1: 2.0}, normalize=True).allocate(
            synthetic_market_data
        )
        assert np.isclose(res_norm.weights[a0], 0.6)
        assert np.isclose(res_norm.weights[a1], 0.4)
        assert np.isclose(res_norm.weights.sum(), 1.0)

        # All-zero stays all-cash even with normalize=True
        res_cash = CustomWeightAllocator({a0: 0.0, a1: 0.0}, normalize=True).allocate(
            synthetic_market_data
        )
        assert np.allclose(res_cash.weights.to_numpy(), 0.0)

        # Dollar-neutral zero-sum non-zero gross raises on normalize=True
        with pytest.raises(ValueError, match="net sum is zero"):
            CustomWeightAllocator({a0: 0.5, a1: -0.5}, normalize=True).allocate(
                synthetic_market_data
            )

        # Read-only property returns a copy for static weights
        alloc = CustomWeightAllocator({a0: 0.6, a1: 0.4})
        w_view = alloc.weights
        assert isinstance(w_view, pd.Series)
        w_view.loc[a0] = 0.0
        assert np.isclose(alloc.allocate(synthetic_market_data).weights[a0], 0.6)

    def test_custom_weight_allocator_schedule_and_validation(
        self, synthetic_market_data: MarketData, sample_assets: list[str]
    ) -> None:
        a0, a1 = sample_assets[0], sample_assets[1]
        dates = synthetic_market_data.prices.index
        t_first = dates[5]
        t_second = dates[20]
        t_future = dates[-1] + pd.Timedelta(days=30)

        # Unsorted string index converted and sorted ascending
        sched = pd.DataFrame(
            {
                a0: [0.9, 0.2, 0.8],
                a1: [0.1, 0.8, 0.2],
            },
            index=[
                t_future.strftime("%Y-%m-%d"),
                t_first.strftime("%Y-%m-%d"),
                t_second.strftime("%Y-%m-%d"),
            ],
        )
        alloc = CustomWeightAllocator(sched, name="Scheduled")
        assert isinstance(alloc.weights, pd.DataFrame)

        # Before first schedule date -> all-cash when strict=False, raises when strict=True
        md_early = synthetic_market_data.slice_time(dates[3])
        res_early = alloc.allocate(md_early)
        assert np.allclose(res_early.weights.to_numpy(), 0.0)
        assert res_early.metadata["cash_fallback"] is True

        with pytest.raises(ValueError, match="No custom weights defined"):
            CustomWeightAllocator(sched, strict=True).allocate(md_early)

        # Strictly point-in-time: between t_first and t_second uses t_first row
        md_mid = synthetic_market_data.slice_time(dates[12])
        res_mid = alloc.allocate(md_mid)
        assert np.isclose(res_mid.weights[a0], 0.2)
        assert np.isclose(res_mid.weights[a1], 0.8)
        assert res_mid.metadata["schedule_as_of"] == str(
            pd.Timestamp(t_first.strftime("%Y-%m-%d"))
        )

        # At t_end, must NOT peek at t_future (uses t_second row)
        res_end = alloc.allocate(synthetic_market_data)
        assert np.isclose(res_end.weights[a0], 0.8)
        assert np.isclose(res_end.weights[a1], 0.2)

        # Empty / non-finite / bad-type validation errors
        with pytest.raises(ValueError, match="non-empty"):
            CustomWeightAllocator({})
        with pytest.raises(ValueError, match="non-empty"):
            CustomWeightAllocator(pd.Series(dtype=float))
        with pytest.raises(ValueError, match="non-empty"):
            CustomWeightAllocator(pd.DataFrame())
        with pytest.raises(ValueError, match="non-empty 1D"):
            CustomWeightAllocator([])
        with pytest.raises(ValueError, match="non-empty 1D"):
            CustomWeightAllocator(np.array([[0.5, 0.5]]))
        with pytest.raises(ValueError, match="finite"):
            CustomWeightAllocator({a0: float("nan")})
        with pytest.raises(ValueError, match="finite"):
            CustomWeightAllocator({a0: float("inf")})
        with pytest.raises(ValueError, match="finite"):
            CustomWeightAllocator(pd.DataFrame({a0: [float("inf")]}, index=[dates[0]]))
        with pytest.raises(ValueError, match="finite"):
            CustomWeightAllocator([0.5, float("nan")])
        with pytest.raises(TypeError, match="str/bytes"):
            CustomWeightAllocator("SPY")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CustomWeightAllocator(123)  # type: ignore[arg-type]
