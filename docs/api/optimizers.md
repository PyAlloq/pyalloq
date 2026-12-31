# Optimizers API Reference

---

## Classical Allocators

### EqualWeightAllocator

::: pyalloq.classical.optimizers.naive.EqualWeightAllocator

---

### InverseVolatilityAllocator

::: pyalloq.classical.optimizers.naive.InverseVolatilityAllocator

---

### MarketCapWeightAllocator

::: pyalloq.classical.optimizers.naive.MarketCapWeightAllocator

---

### RandomAllocator

::: pyalloq.classical.optimizers.naive.RandomAllocator

---

### CustomWeightAllocator

::: pyalloq.classical.optimizers.naive.CustomWeightAllocator

---

### MarkowitzAllocator

::: pyalloq.classical.optimizers.markowitz.MarkowitzAllocator

---

### MeanCVaRAllocator

::: pyalloq.classical.optimizers.cvar.MeanCVaRAllocator

---

### CDaRAllocator

::: pyalloq.classical.optimizers.cvar.CDaRAllocator

---

### WassersteinDROAllocator

::: pyalloq.classical.optimizers.wasserstein_dro.WassersteinDROAllocator

---

### RiskParityAllocator

::: pyalloq.classical.optimizers.risk_parity.RiskParityAllocator

---

### RiskBudgetingAllocator

::: pyalloq.classical.optimizers.risk_budgeting.RiskBudgetingAllocator

---

### MaxDiversificationAllocator

::: pyalloq.classical.optimizers.max_diversification.MaxDiversificationAllocator

---

## Multi-Period & Scenario Allocators

### MultiPeriodMPCAllocator

::: pyalloq.classical.optimizers.multi_period.MultiPeriodMPCAllocator

---

### StochasticScenarioMPCAllocator

::: pyalloq.classical.optimizers.stochastic_mpc.StochasticScenarioMPCAllocator

---

## Machine Learning Allocators

### HRPAllocator

::: pyalloq.ml.optimizers.hrp.HRPAllocator

---

### HERCAllocator

::: pyalloq.ml.optimizers.herc.HERCAllocator

---

### NCOAllocator

::: pyalloq.ml.optimizers.nco.NCOAllocator

---

### BayesianHRPAllocator

::: pyalloq.ml.optimizers.bhrp.BayesianHRPAllocator

---

### SpectralLaplacianHRPAllocator

::: pyalloq.ml.optimizers.hrp.SpectralLaplacianHRPAllocator

---

## Differentiable Deep Learning KKT Layers

### DifferentiableRiskParityLayer

::: pyalloq.dl.layers.fragility_kkt.DifferentiableRiskParityLayer

---

### DifferentiableCVaRLayer

::: pyalloq.dl.layers.fragility_kkt.DifferentiableCVaRLayer

---

### MDFPOptimizationLayer

::: pyalloq.dl.layers.mdfp.MDFPOptimizationLayer

---

### DifferentiableKKTAllocatorModule

::: pyalloq.dl.layers.fragility_kkt.DifferentiableKKTAllocatorModule

---

### BasePolicyNetwork

::: pyalloq.dl.layers.fragility_kkt.BasePolicyNetwork

---

### UnifiedE2EPolicyNetwork

::: pyalloq.dl.policy.UnifiedE2EPolicyNetwork

---

### SetTransformerPolicyNet

Documented in [Deep Learning API Reference](dl.md#pyalloq.dl.estimators.e2e.models.set_policy.SetTransformerPolicyNet).

---

### CappedSimplexProjection

::: pyalloq.dl.estimators.e2e.models.set_policy.CappedSimplexProjection

---

### MaskedDirichletCashHead

::: pyalloq.dl.estimators.e2e.models.set_policy.MaskedDirichletCashHead

---

### DollarNeutralStatArbHead

::: pyalloq.dl.estimators.e2e.models.set_policy.DollarNeutralStatArbHead

---

### VolTargetedContinuousRiskHead

::: pyalloq.dl.estimators.e2e.models.set_policy.VolTargetedContinuousRiskHead

---

### ConvTransformerAllocator

::: pyalloq.dl.estimators.e2e.models.c_stan.ConvTransformerAllocator

---

### SignatureMMDRegimeGate

::: pyalloq.rl.thermodynamics.SignatureMMDRegimeGate

---

### ExploratoryRegimeMVAllocator

::: pyalloq.rl.exploratory_mv.ExploratoryRegimeMVAllocator

---

### WonhamRegimeFilter

::: pyalloq.rl.exploratory_mv.WonhamRegimeFilter

---

## Conformal, Meta-Ensemble & Regime-Switching Allocators

::: pyalloq.classical.optimizers.conformal.RiskCertificate

::: pyalloq.classical.optimizers.conformal.CPPSAllocator

::: pyalloq.classical.optimizers.conformal.ConformalKellyOverlay

::: pyalloq.classical.optimizers.conformal.ConformalSafetyGateAllocator

::: pyalloq.classical.optimizers.ensemble.EnsembleAllocator

::: pyalloq.classical.optimizers.regime_switching.RollingGaussianHMMDetector

::: pyalloq.classical.optimizers.regime_switching.RegimeSwitchingAllocator

---

## High-Dimensional Feature & Geometric Allocators

### ParametricPolicyAllocator

::: pyalloq.classical.optimizers.parametric_policy.ParametricPolicyAllocator

---

### EntropyPoolingAllocator

::: pyalloq.classical.optimizers.entropy_pooling.EntropyPoolingAllocator

---

### FactorEntropyPoolingAllocator

::: pyalloq.classical.optimizers.factor_entropy.FactorEntropyPoolingAllocator

---

### MinTorsionENBAllocator & compute_minimum_torsion

::: pyalloq.classical.optimizers.min_torsion.compute_minimum_torsion

::: pyalloq.classical.optimizers.min_torsion.MinTorsionENBAllocator

---

### EllipsoidalRobustAllocator

::: pyalloq.classical.optimizers.ellipsoidal_robust.EllipsoidalRobustAllocator

---

### MAXSERAllocator

::: pyalloq.classical.optimizers.maxser.MAXSERAllocator

---

### FeatureProjectionAllocator

::: pyalloq.classical.optimizers.feature_projection.FeatureProjectionAllocator

---

### PolytopeCenterAllocator

::: pyalloq.classical.optimizers.polytope_center.PolytopeCenterAllocator

---

## Orthogonal Model-Free & Log-Growth Allocators

### DiversityWeightedAllocator (SPT)

::: pyalloq.classical.optimizers.spt.DiversityWeightedAllocator

### EntropyWeightedAllocator (SPT)

::: pyalloq.classical.optimizers.spt.EntropyWeightedAllocator

### RankBasedFGPAllocator (SPT)

::: pyalloq.classical.optimizers.spt.RankBasedFGPAllocator

### MarketDiversityDiagnostic

::: pyalloq.classical.optimizers.spt.MarketDiversityDiagnostic

### OLPSAllocator

::: pyalloq.classical.optimizers.olps.OLPSAllocator

### FractionalKellyAllocator

::: pyalloq.classical.optimizers.kelly.FractionalKellyAllocator

---

## Path, Multi-Speed & Invariant Allocators

### SignaturePortfolioAllocator

::: pyalloq.classical.optimizers.signature_trading.SignaturePortfolioAllocator

### GarleanuPedersenAllocator

::: pyalloq.classical.optimizers.aim_portfolio.GarleanuPedersenAllocator

### IRMRegularizedAllocator

::: pyalloq.classical.optimizers.irm.IRMRegularizedAllocator

---

## Institutional Constraints

### CombinatorialConstraintSpec

::: pyalloq_core.constraints.CombinatorialConstraintSpec

### CentralBookOptimizer

::: pyalloq.classical.optimizers.central_book.CentralBookOptimizer

---

## Tax-Aware Direct Indexing & Asset Location

### TaxAwareDirectIndexingAllocator

::: pyalloq.classical.optimizers.tax_aware.TaxAwareDirectIndexingAllocator

### AccountSpec

::: pyalloq.classical.optimizers.asset_location.AccountSpec

### MultiAccountAllocationResult

::: pyalloq.classical.optimizers.asset_location.MultiAccountAllocationResult

### MultiAccountAssetLocationAllocator

::: pyalloq.classical.optimizers.asset_location.MultiAccountAssetLocationAllocator

---

## Multi-Currency FX Hedging

### CurrencyHedgedAllocator

::: pyalloq.classical.optimizers.currency_hedged.CurrencyHedgedAllocator
