"""Executable regression tests for documentation examples, engine auditing, and full-catalog causality."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import RollingWindowSplitter
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.documents import DocumentCorpus, TextDocument
from pyalloq_core.features import (
    FeatureMeta,
    FeatureRole,
    FeatureScope,
    RelationalTensor,
)
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_features import (
    AttentionAndDisagreementTransformer,
    BaseFeatureTransformer,
    CausalityViolationError,
    CausalLeakageAuditor,
    COTPositioningTransformer,
    CreditAndCrossAssetTransformer,
    CrowdingAndFlowTransformer,
    DealerGEXAndOITransformer,
    EventDecayKernelTransformer,
    EventScheduleAligner,
    FeatureDiagnostics,
    FilingDriftTransformer,
    FractionalDiffTransformer,
    FundamentalQualityValueTransformer,
    IBSAndTSMOMTransformer,
    LiftedHestonRoughVolTransformer,
    LiquidityMicrostructureTransformer,
    LogSignatureTransformer,
    MacroSurpriseTransformer,
    MultiFrequencyFeatureMerger,
    PointInTimeAligner,
    RollingZScoreScaler,
    TemporalFeaturePipeline,
    YieldCurveNelsonSiegelTransformer,
)

from pyalloq.classical.estimators.returns.classical.ewma import EWMAReturnEstimator
from pyalloq.classical.optimizers.naive import EqualWeightAllocator
from pyalloq.dl.dataset import MarketDataset


def _make_ohlcv_market_data(n_days: int = 160, seed: int = 101) -> MarketData:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-05-01", periods=n_days, freq="B")
    assets = ["AAPL", "MSFT", "NVDA"]
    rets = rng.normal(0.0004, 0.014, size=(n_days, len(assets)))
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    open_p = close * np.exp(rng.normal(0.0, 0.002, size=(n_days, len(assets))))
    high_p = np.maximum(close, open_p) * (
        1.0 + np.abs(rng.normal(0.003, 0.002, size=(n_days, len(assets))))
    )
    low_p = np.minimum(close, open_p) * (
        1.0 - np.abs(rng.normal(0.003, 0.002, size=(n_days, len(assets))))
    )
    vol = rng.uniform(5e5, 3e6, size=(n_days, len(assets)))
    iv = np.full((n_days, len(assets)), 0.25) + rng.normal(
        0.0, 0.01, size=(n_days, len(assets))
    )
    return MarketData(
        prices=pd.DataFrame(close, index=idx, columns=assets),
        features={
            "open": pd.DataFrame(open_p, index=idx, columns=assets),
            "high": pd.DataFrame(high_p, index=idx, columns=assets),
            "low": pd.DataFrame(low_p, index=idx, columns=assets),
            "volume": pd.DataFrame(vol, index=idx, columns=assets),
            "implied_vol": pd.DataFrame(
                np.clip(iv, 0.08, 0.90), index=idx, columns=assets
            ),
        },
    )


def test_doc_temporal_pipeline_split_phases_and_views() -> None:
    md = _make_ohlcv_market_data(160)
    split_idx = 110
    train_data = md.slice_time(md.prices.index[split_idx - 1])
    test_data = MarketData(
        prices=md.prices.iloc[split_idx:],
        features={k: v.iloc[split_idx:] for k, v in md.features.items()},
    )

    pipe = TemporalFeaturePipeline(
        [
            FractionalDiffTransformer(d=0.4, auto_calibrate=True),
            LiquidityMicrostructureTransformer(window=20),
            IBSAndTSMOMTransformer(horizons=(21, 63, 126)),
            RollingZScoreScaler("tsmom_21d", window=63),
        ]
    )

    online_pipe, stateful_pipe = pipe.split_phases()
    assert (
        len(online_pipe.steps) == 3
    )  # Liquidity, IBS/TSMOM, and RollingZScoreScaler are independent of fracdiff
    assert len(stateful_pipe.steps) == 1  # Auto-calibrated FractionalDiffTransformer

    pipe.fit(train_data)
    test_features = pipe.transform(test_data)

    rl_view = pipe.view_for(test_features, target="rl")
    dl_view = pipe.view_for(test_features, target="dl")
    assert "tsmom_21d_zscore_63" in rl_view.features
    assert "tsmom_21d_zscore_63" in dl_view.features

    # Online-only pipeline split_phases + auditor + diagnostics snippet
    online_only = TemporalFeaturePipeline(
        [
            FractionalDiffTransformer(d=0.4, auto_calibrate=False),
            LiquidityMicrostructureTransformer(window=20),
            IBSAndTSMOMTransformer(horizons=(21, 63, 126)),
            RollingZScoreScaler("tsmom_21d", window=63),
        ]
    )
    online_prefix, stateful_suffix = online_only.split_phases()
    assert len(online_prefix.steps) == 4
    assert len(stateful_suffix.steps) == 0

    audit = CausalLeakageAuditor().audit(online_prefix, md, atol=1e-6)
    assert audit.passed, audit.summary()

    evaluated = online_prefix.run(md)
    report = FeatureDiagnostics().evaluate(evaluated, horizon=5)
    df_quality = report.to_dataframe()
    flagged = report.flagged_features(max_vif=10.0)
    assert not df_quality.empty
    assert isinstance(flagged, list)


def test_doc_pit_aligner_and_multi_frequency_merger() -> None:
    md = _make_ohlcv_market_data(60)
    idx = md.prices.index
    cpi_releases_df = pd.DataFrame(
        {
            "observation_date": ["2024-04-30", "2024-05-31", "2024-06-30"],
            "release_timestamp": [
                f"{idx[2].date()}T12:30:00Z",
                f"{idx[22].date()}T12:30:00Z",
                f"{idx[44].date()}T12:30:00Z",
            ],
            "cpi_yoy": [3.4, 3.3, 3.0],
        }
    )

    clock = DecisionClock(market_close="16:00", tz="America/New_York")
    cpi_aligner = PointInTimeAligner(
        raw_df=cpi_releases_df,
        value_cols="cpi_yoy",
        release_col="release_timestamp",
        clock=clock,
        emit_age=True,
        max_staleness_days=90.0,
    )
    merger = MultiFrequencyFeatureMerger([cpi_aligner])
    out = merger.transform(md)
    assert "cpi_yoy" in out.features
    assert "cpi_yoy_age_days" in out.features
    assert out.feature_metadata["cpi_yoy_age_days"].role == FeatureRole.STALENESS


def test_doc_custom_overnight_gap_transformer() -> None:
    class OvernightGapTransformer(BaseFeatureTransformer):
        requires = ("open",)
        produces = ("overnight_gap",)
        scope = FeatureScope.ASSET
        role = FeatureRole.ALPHA
        requires_fit = False
        source = "custom_ohlcv"

        def __init__(self, out_key: str = "overnight_gap") -> None:
            self.out_key = out_key
            self.produces = (out_key,)

        def transform(self, data: MarketData) -> MarketData:
            if "open" not in data.features:
                raise KeyError(
                    "OvernightGapTransformer requires 'open' in data.features"
                )
            gap = (data.features["open"] / data.prices.shift(1) - 1.0).fillna(0.0)
            return self._attach(
                data,
                features={self.out_key: gap.reindex(data.prices.index)},
            )

    sample_data = _make_ohlcv_market_data(60)
    report = CausalLeakageAuditor().audit(OvernightGapTransformer(), sample_data)
    assert report.passed, report.summary()


def test_walk_forward_engine_audit_features_flag() -> None:
    md = _make_ohlcv_market_data(90)
    strat = StrategyPipeline(
        allocator=EqualWeightAllocator(),
        returns_estimator=EWMAReturnEstimator(),
    )

    causal_pipe = TemporalFeaturePipeline(
        [IBSAndTSMOMTransformer(horizons=(10,), vol_window=10)]
    )
    engine_ok = WalkForwardEngine(
        pipeline=strat,
        splitter=RollingWindowSplitter(lookback_window=25),
        rebalance_freq="ME",
        feature_pipeline=causal_pipe,
        track_trial=False,
        audit_features=True,
    )
    res = engine_ok.run(md)
    assert len(res.returns) > 0

    class _LeakyTransformer(BaseFeatureTransformer):
        scope = FeatureScope.ASSET
        role = FeatureRole.ALPHA
        produces = ("future_ret",)

        def transform(self, data: MarketData) -> MarketData:
            return self._attach(
                data,
                features={"future_ret": data.prices.pct_change().shift(-1).fillna(0.0)},
            )

    leaky_pipe = TemporalFeaturePipeline([_LeakyTransformer()])
    engine_bad = WalkForwardEngine(
        pipeline=strat,
        splitter=RollingWindowSplitter(lookback_window=25),
        rebalance_freq="ME",
        feature_pipeline=leaky_pipe,
        track_trial=False,
        audit_features=True,
    )
    with pytest.raises(CausalityViolationError):
        engine_bad.run(md)


def test_doc_market_dataset_macro_and_relational() -> None:
    md = _make_ohlcv_market_data(50)
    idx = md.prices.index
    n_days = len(idx)
    macro_df = pd.DataFrame(
        {"vix": np.linspace(15.0, 22.0, n_days), "oas": np.linspace(3.0, 4.0, n_days)},
        index=idx,
    )
    rel = RelationalTensor(
        {
            idx[0]: np.eye(3),
            idx[25]: np.full((3, 3), 0.25) + 0.75 * np.eye(3),
        },
        assets=md.assets,
        name="spillover_matrix",
    )
    md_rich = MarketData(
        prices=md.prices,
        features={**md.features, "macro_panel": macro_df},
        feature_metadata={
            "macro_panel": FeatureMeta(
                name="macro_panel", scope=FeatureScope.MACRO, role=FeatureRole.REGIME
            ),
            "spillover_matrix": FeatureMeta(
                name="spillover_matrix",
                scope=FeatureScope.RELATIONAL,
                role=FeatureRole.RELATIONAL,
            ),
        },
        relational_features={"spillover_matrix": rel},
    )
    ds = MarketDataset(
        md_rich,
        lookback_window=10,
        horizon=1,
        separate_macro=True,
        return_relational="spillover_matrix",
    )
    macro_win = ds.get_macro_window(0)
    rel_mat = ds.get_relational_matrix(0)
    assert macro_win is not None and macro_win.shape == (10, 2)
    assert rel_mat is not None and rel_mat.shape == (3, 3)


def test_full_online_catalog_passes_causal_leakage_auditor() -> None:
    md = _make_ohlcv_market_data(80, seed=77)
    idx = md.prices.index
    clock = DecisionClock(market_close="16:00", tz="America/New_York")

    pit_df = pd.DataFrame(
        {
            "observation_date": [idx[2].date(), idx[30].date(), idx[60].date()],
            "release_timestamp": [
                f"{idx[3].date()}T12:00:00Z",
                f"{idx[32].date()}T12:00:00Z",
                f"{idx[62].date()}T12:00:00Z",
            ],
            "signal": [1.0, 1.5, 0.8],
        }
    )
    pit_aligner = PointInTimeAligner(pit_df, "signal", clock=clock)

    events_df = pd.DataFrame(
        {
            "event_timestamp": [
                f"{idx[15].date()}T19:00:00Z",
                f"{idx[55].date()}T19:00:00Z",
            ]
        }
    )
    event_aligner = EventScheduleAligner(events_df, clock=clock, emit_future=False)

    exp_date = idx[20] + pd.Timedelta(days=30)
    chains = pd.DataFrame(
        {
            "date": [idx[10], idx[10], idx[50], idx[50]],
            "ticker": ["AAPL", "AAPL", "MSFT", "MSFT"],
            "strike": [100.0, 100.0, 100.0, 100.0],
            "expiration": [
                exp_date,
                exp_date,
                exp_date + pd.Timedelta(days=30),
                exp_date + pd.Timedelta(days=30),
            ],
            "option_type": ["call", "put", "call", "put"],
            "open_interest": [1000.0, 400.0, 900.0, 500.0],
            "volume": [200.0, 100.0, 150.0, 100.0],
            "iv": [0.25, 0.25, 0.24, 0.24],
            "quote_timestamp": [
                f"{idx[10].date()}T18:00:00Z",
                f"{idx[10].date()}T18:00:00Z",
                f"{idx[50].date()}T18:00:00Z",
                f"{idx[50].date()}T18:00:00Z",
            ],
        }
    )

    maturities = {"y3m": 0.25, "y2y": 2.0, "y10y": 10.0}
    yields_df = pd.DataFrame(
        {
            "y3m": np.linspace(4.0, 3.8, len(idx)),
            "y2y": np.linspace(4.1, 4.0, len(idx)),
            "y10y": np.linspace(4.3, 4.4, len(idx)),
        },
        index=idx,
    )
    macro_df = pd.DataFrame(
        {
            "hy_oas": np.linspace(3.5, 4.5, len(idx)),
            "ig_oas": np.linspace(1.0, 1.3, len(idx)),
            "copper": np.linspace(4.0, 4.4, len(idx)),
            "gold": np.full(len(idx), 2000.0),
            "dxy": np.linspace(102.0, 105.0, len(idx)),
            "front_future": np.full(len(idx), 72.0),
            "second_future": np.full(len(idx), 70.0),
        },
        index=idx,
    )
    surp_df = pd.DataFrame(
        {
            "observation_date": [idx[2].date(), idx[32].date(), idx[62].date()],
            "release_timestamp": [
                f"{idx[4].date()}T13:30:00Z",
                f"{idx[34].date()}T13:30:00Z",
                f"{idx[64].date()}T13:30:00Z",
            ],
            "actual": [3.2, 3.5, 2.9],
            "consensus": [3.0, 3.3, 3.1],
        }
    )
    cot_df = pd.DataFrame(
        {
            "observation_date": [idx[5].date(), idx[35].date(), idx[65].date()],
            "noncomm_long": [200.0, 240.0, 180.0],
            "noncomm_short": [100.0, 90.0, 130.0],
            "comm_long": [150.0, 130.0, 170.0],
            "comm_short": [220.0, 250.0, 200.0],
            "open_interest": [1000.0, 1000.0, 1000.0],
        }
    )
    flow_df = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "MSFT"],
            "observation_date": [idx[3].date(), idx[33].date(), idx[63].date()],
            "release_timestamp": [
                f"{idx[4].date()}T12:00:00Z",
                f"{idx[34].date()}T12:00:00Z",
                f"{idx[64].date()}T12:00:00Z",
            ],
            "short_interest_pct": [0.02, 0.05, 0.03],
            "days_to_cover": [1.5, 3.8, 2.1],
        }
    )
    filings_df = pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT", "AAPL"],
            "fiscal_period_end": [idx[0].date(), idx[0].date(), idx[45].date()],
            "acceptance_datetime": [
                f"{idx[5].date()}T15:00:00Z",
                f"{idx[8].date()}T15:00:00Z",
                f"{idx[52].date()}T15:00:00Z",
            ],
            "fcf": [25.0, 20.0, 28.0],
            "market_cap": [500.0, 400.0, 520.0],
            "net_income": [30.0, 22.0, 32.0],
            "operating_cf": [35.0, 25.0, 37.0],
            "total_assets": [350.0, 300.0, 360.0],
            "revenue": [120.0, 90.0, 130.0],
            "cogs": [65.0, 30.0, 68.0],
            "eps_actual": [2.4, 3.1, 2.6],
            "eps_consensus": [2.25, 3.0, 2.5],
            "eps_std": [0.05, 0.05, 0.05],
        }
    )
    corpus = DocumentCorpus(
        [
            TextDocument(
                doc_id="f1",
                published_at=pd.Timestamp(f"{idx[4].date()}T15:00:00Z"),
                source="sec_edgar",
                title="Q1",
                body="Item 1A. Risk Factors. Normal supply chain and margin risk. Item 2.",
                tickers=("AAPL",),
                metadata={"sentiment": 0.2},
            ),
            TextDocument(
                doc_id="f2",
                published_at=pd.Timestamp(f"{idx[24].date()}T15:00:00Z"),
                source="reuters",
                title="Q2",
                body="Item 1A. Risk Factors. Elevated litigation risk and tariff pressure. Item 2.",
                tickers=("AAPL",),
                metadata={"sentiment": -0.5},
            ),
            TextDocument(
                doc_id="f3",
                published_at=pd.Timestamp(f"{idx[58].date()}T15:00:00Z"),
                source="reddit",
                title="Q3",
                body="Strong demand rebound and lower default exposure.",
                tickers=("AAPL",),
                metadata={"sentiment": 0.6},
            ),
        ]
    )

    remaining_online: list[BaseFeatureTransformer] = [
        LogSignatureTransformer(window=10, vol_feature="implied_vol", depth=2),
        LiftedHestonRoughVolTransformer(n_factors=4, estimation_window=20),
        pit_aligner,
        event_aligner,
        MultiFrequencyFeatureMerger(
            [PointInTimeAligner(pit_df, "signal", clock=clock, prefix="m_")]
        ),
        DealerGEXAndOITransformer(chains, clock=clock),
        YieldCurveNelsonSiegelTransformer(yields_df, maturities),
        CreditAndCrossAssetTransformer(macro_df, zscore_window=15),
        MacroSurpriseTransformer(surp_df, clock=clock, norm_window=10),
        COTPositioningTransformer(cot_df, cot_index_window=15),
        CrowdingAndFlowTransformer(flow_df, clock=clock, zscore_window=10),
        FundamentalQualityValueTransformer(filings_df, clock=clock),
        EventDecayKernelTransformer(
            {"fomc": events_df}, clock=clock, emit_future=False
        ),
        FilingDriftTransformer(corpus=corpus, clock=clock),
        AttentionAndDisagreementTransformer(
            corpus=corpus, clock=clock, window_days=5, baseline_days=20
        ),
    ]

    auditor = CausalLeakageAuditor()
    for tf in remaining_online:
        rep = auditor.assert_causal(tf, md, cutoffs=(0.5, 0.75))
        assert rep.passed, f"{tf.__class__.__name__} failed causality: {rep.summary()}"
