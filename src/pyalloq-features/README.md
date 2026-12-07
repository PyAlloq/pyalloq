# `pyalloq-features`

Strictly **Point-in-Time (PiT)**, dependency-resolved feature engineering for `pyalloq`.

## Key Capabilities

- **DAG Pipeline & Anti-Leakage Core**: `TemporalFeaturePipeline` (aliased as `FeaturePipeline`), `BaseFeatureTransformer`, `ComputeContext` shared caching, online/stateful phase splitting (`split_phases()`), and `view_for("classical" | "dl" | "rl" | "agents")`.
- **Multi-Frequency PiT Alignment**: `PointInTimeAligner`, `EventScheduleAligner`, and `MultiFrequencyFeatureMerger` anchored to `DecisionClock` with automatic `*_age_days` staleness channels.
- **OHLCV-Native Mathematics**:
  - Stationarity with memory: `FractionalDiffTransformer` (FFD + rolling/auto ADF calibration).
  - Microstructure & liquidity: `LiquidityMicrostructureTransformer` (Amihud, Roll, Corwin-Schultz, VPIN) & `RealizedVolatilityAndSemivarianceTransformer` (upside/downside semivariance, Parkinson, Garman-Klass).
  - Signal processing: `CausalMiniRocketTransformer`, `EntropyTransformer`, `CausalDenoisingTransformer` (MODWT + causal HP), `IBSAndTSMOMTransformer`.
  - Spectral, network, cointegration & interactions: `AbsorptionRatioTransformer`, `MarchenkoPasturExcessTransformer`, `GraphCentralitySpilloverTransformer` (`RelationalTensor`), `CointegrationOUTransformer`, `InteractionTransformer`.
  - Rough path signatures & jump regimes: `LogSignatureTransformer`, `LiftedHestonRoughVolTransformer`, `SparseJumpModelDetector`, `ContinuousJumpModelDetector`.
- **Modality Adapters**: Derivatives (`PITOptionsMFIVTransformer`, `VarianceRiskPremiumTransformer`, `DealerGEXAndOITransformer`), Macro (`YieldCurveNelsonSiegelTransformer`, `CreditAndCrossAssetTransformer`, `MacroSurpriseTransformer`), Positioning (`COTPositioningTransformer`, `CrowdingAndFlowTransformer`), Fundamentals & Events (`FundamentalQualityValueTransformer`, `EventDecayKernelTransformer`), Text (`FilingDriftTransformer`, `AttentionAndDisagreementTransformer`, `CompressedEmbeddingTransformer`).
- **Governance & Leakage Audits**: `RollingRankICSelector`, `ClusteredMDASelector`, `CausalOrthogonalizer`, `RedundancyPruner`, `CausalLeakageAuditor`, `FeatureDiagnostics`, plus presets (`make_classical_feature_pipeline`, `make_dl_feature_pipeline`, `make_rl_feature_pipeline`).

## Installation

```bash
pip install pyalloq-features
```

Optional extras for specialized modalities:

- `pip install "pyalloq-features[talib]"` — enables `TechnicalIndicator` (TA-Lib wrappers)
- `pip install "pyalloq-features[wavelets]"` — optional PyWavelets backend extensions
- `pip install "pyalloq-features[nlp]"` — enables transformer-based embeddings in `TextEmbedder` / `CompressedEmbeddingTransformer`

## Quickstart

```python
from pyalloq_features import (
    CausalLeakageAuditor,
    make_classical_feature_pipeline,
)

pipe = make_classical_feature_pipeline()
pipe.fit(train_data)
test_features = pipe.transform(test_data)

# Verify prefix-truncation causality on online prefix
online_pipe, _ = pipe.split_phases()
report = CausalLeakageAuditor().audit(online_pipe, train_data)
assert report.passed
```
