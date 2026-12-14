# Features API (`pyalloq-features`)

`pyalloq-features` organizes strictly Point-in-Time (PiT), DAG-resolved feature pipelines across price/microstructure, spectral/network, derivatives, macro, positioning, fundamentals, and unstructured text modalities.

---

## Core Pipeline, Context & Exceptions

::: pyalloq_features.core.BaseFeatureTransformer

::: pyalloq_features.core.ComputeContext

::: pyalloq_features.core.TemporalFeaturePipeline

::: pyalloq_features.core.FeaturePipeline

::: pyalloq_features.core.FeaturePipelineError

::: pyalloq_features.core.MissingDependencyError

::: pyalloq_features.core.CyclicDependencyError

::: pyalloq_features.core.CausalityViolationError

::: pyalloq_features.core.InSampleFitError

::: pyalloq_features.core.UnfittedTransformerError

---

## Point-in-Time Aligners & Multi-Frequency Merger

::: pyalloq_features.aligners.pit.PointInTimeAligner

::: pyalloq_features.aligners.pit.ExogenousFeatureBridge

::: pyalloq_features.aligners.pit.EventScheduleAligner

::: pyalloq_features.transformers.mergers.MultiFrequencyFeatureMerger

---

## Stationarity, Microstructure & Signal Processing

::: pyalloq_features.transformers.stationarity.adf_test_stat

::: pyalloq_features.transformers.stationarity.ffd_weights

::: pyalloq_features.transformers.stationarity.FractionalDiffTransformer

::: pyalloq_features.transformers.microstructure.LiquidityMicrostructureTransformer

::: pyalloq_features.transformers.microstructure.RealizedVolatilityAndSemivarianceTransformer

::: pyalloq_features.transformers.signal_processing.CausalMiniRocketTransformer

::: pyalloq_features.transformers.signal_processing.EntropyTransformer

::: pyalloq_features.transformers.signal_processing.CausalDenoisingTransformer

::: pyalloq_features.transformers.signal_processing.IBSAndTSMOMTransformer

::: pyalloq_features.transformers.technical.TechnicalIndicator

---

## Rough Path Signatures & Regime Jump Models

::: pyalloq_features.transformers.rough_signatures.LogSignatureTransformer

::: pyalloq_features.transformers.rough_signatures.LiftedHestonRoughVolTransformer

::: pyalloq_features.regimes.jump_models.SparseJumpModelDetector

::: pyalloq_features.regimes.jump_models.ContinuousJumpModelDetector

::: pyalloq_features.regimes.jump_models.extract_jump_regime_features

---

## Spectral, Network, Cointegration & Interactions

::: pyalloq_features.transformers.spectral.AbsorptionRatioTransformer

::: pyalloq_features.transformers.spectral.MarchenkoPasturExcessTransformer

::: pyalloq_features.transformers.network.GraphCentralitySpilloverTransformer

::: pyalloq_features.transformers.cointegration.CointegrationOUTransformer

::: pyalloq_features.transformers.interactions.InteractionSpec

::: pyalloq_features.transformers.interactions.InteractionTransformer

---

## Modality Transformers (Derivatives, Macro, Positioning, Fundamentals, Text)

::: pyalloq_features.transformers.alternative.PITOptionsMFIVTransformer

::: pyalloq_features.transformers.derivatives.VarianceRiskPremiumTransformer

::: pyalloq_features.transformers.derivatives.DealerGEXAndOITransformer

::: pyalloq_features.transformers.macro.YieldCurveNelsonSiegelTransformer

::: pyalloq_features.transformers.macro.CreditAndCrossAssetTransformer

::: pyalloq_features.transformers.macro.MacroSurpriseTransformer

::: pyalloq_features.transformers.positioning.COTPositioningTransformer

::: pyalloq_features.transformers.positioning.CrowdingAndFlowTransformer

::: pyalloq_features.transformers.fundamentals.FundamentalQualityValueTransformer

::: pyalloq_features.transformers.fundamentals.EventDecayKernelTransformer

::: pyalloq_features.transformers.text.TextEmbedder

::: pyalloq_features.transformers.text.FilingDriftTransformer

::: pyalloq_features.transformers.text.AttentionAndDisagreementTransformer

::: pyalloq_features.transformers.text.CompressedEmbeddingTransformer

---

## Cross-Sectional Normalizers & Causal Scalers

::: pyalloq_features.transformers.cross_sectional.CrossSectionalRank

::: pyalloq_features.transformers.cross_sectional.RankGaussTransformer

::: pyalloq_features.transformers.cross_sectional.SectorNeutralizer

::: pyalloq_features.scalers.rolling.RollingZScoreScaler

::: pyalloq_features.scalers.rolling.RollingRobustScaler

::: pyalloq_features.scalers.stationary.ExpandingZScoreScaler

::: pyalloq_features.scalers.stationary.CausalWinsorizer

---

## Feature Governance & Pruning

::: pyalloq_features.governance.selectors.RollingRankICSelector

::: pyalloq_features.governance.causal.RegimeInvariantFeatureSelector

::: pyalloq_features.governance.selectors.ClusteredMDASelector

::: pyalloq_features.governance.orthogonalize.CausalOrthogonalizer

::: pyalloq_features.governance.pruning.RedundancyPruner

---

## Leakage Audits & Diagnostics

::: pyalloq_features.diagnostics.leakage.CausalLeakageAuditor

::: pyalloq_features.diagnostics.leakage.LeakageAuditReport

::: pyalloq_features.diagnostics.leakage.LeakageViolation

::: pyalloq_features.diagnostics.quality.FeatureDiagnostics

::: pyalloq_features.diagnostics.quality.FeatureDiagnosticsReport

::: pyalloq_features.diagnostics.quality.FeatureQualityRecord

---

## Consumer Presets

::: pyalloq_features.presets.make_classical_feature_pipeline

::: pyalloq_features.presets.make_dl_feature_pipeline

::: pyalloq_features.presets.make_rl_feature_pipeline
