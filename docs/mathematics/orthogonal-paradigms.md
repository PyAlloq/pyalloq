# Orthogonal Portfolio Optimization Paradigms

PyAlloq complements classical plug-in mean-variance, risk parity, and distributionally robust optimization with six orthogonal mathematical paradigms that sidestep return/covariance estimation, exploit path geometry, model heterogeneous signal decay, or enforce cross-regime invariance.

---

## 1. Stochastic Portfolio Theory (SPT) & Functionally Generated Portfolios

Introduced by Robert Fernholz (2002), **Stochastic Portfolio Theory** requires **zero \(\mu\) or \(\Sigma\) estimation**. Portfolios are smooth functions of point-in-time market capitalization weights \(\mu_i(t) = C_i(t) / \sum_j C_j(t)\):

- **Diversity-Weighted Portfolio (`DiversityWeightedAllocator`)**:
  \[
  w_i(t) = \frac{\mu_i(t)^p}{\sum_{j=1}^N \mu_j(t)^p}, \qquad p \in (0, 1)
  \]
- **Entropy-Weighted Portfolio (`EntropyWeightedAllocator`)**:
  \[
  S(\mu_t) = -\sum_{i=1}^N \mu_i(t)\log \mu_i(t), \qquad
  w_i(t) = \mu_i(t)\frac{c - \log \mu_i(t)}{S(\mu_t) + c}, \quad c \ge 0
  \]
- **Excess Growth Rate (`MarketDiversityDiagnostic`)**:
  \[
  \gamma^*_w(t) = \frac{1}{2}\left(\sum_{i=1}^N w_i(t)\sigma_i^2(t) - w_t^\top \Sigma_t w_t\right) \ge 0
  \]
  quantifies the rebalancing ("volatility pumping") premium harvested whenever market diversity does not collapse.

---

## 2. Stateless Online Portfolio Selection (`OLPSAllocator`)

Distribution-free Online Convex Optimization algorithms operate directly on price relatives \(x_t = P_t / P_{t-1} \in \mathbb{R}_+^N\) with worst-case regret bounds against the Best Constant Rebalanced Portfolio in hindsight:

- **Cover's Universal Portfolio (`"universal"`)**: wealth-weighted Dirichlet simplex average.
- **Exponentiated Gradient (`"eg"`)**: multiplicative weights update \(b_{t+1,i} \propto b_{t,i} \exp(\eta x_{t,i} / (b_t^\top x_t))\).
- **Online Newton Step (`"ons"`)**: second-order log-barrier update with generalized Mahalanobis simplex projection \(\Pi_{\Delta^N}^{A_t}(q_t)\).
- **OLMAR / PAMR (`"olmar"`, `"pamr"`)**: passive-aggressive and moving-average mean-reversion updates.

In PyAlloq, `OLPSAllocator` replays causally from \(b_0 = \frac{1}{N}\mathbf{1}\) strictly inside each sliced window so `CPCVSplitter` fold order independence is never violated.

---

## 3. Exact Empirical & Drawdown-Constrained Kelly (`FractionalKellyAllocator`)

Maximizes exact concave empirical log-growth via exponential-cone programming:

\[
\max_{w \in \mathcal{C}} \; \frac{1}{T}\sum_{t=1}^T \log\big(1 + r_t^\top w + (1 - \mathbf{1}^\top w) r_{f,t}\big) - \lambda_{\ell_2} \|w\|_2^2
\]

with optional Chekhlov–Uryasev path drawdown (\(D_t \le D_{\max}\)) and Conditional Drawdown-at-Risk (\(\text{CDaR}_\alpha \le \bar{D}\)) constraints, scaled by `kelly_fraction`.

---

## 4. Convex Signature Trading (`SignaturePortfolioAllocator`)

Following Futter, Horvath & Wiese (2023), non-linear path-dependent trading rules are represented as linear functionals of truncated iterated integrals (Path Signatures) \(S^{\le M}(\hat{X})_{t-W,t}\):

\[
w_{i,t} = \langle \ell_i, \, S^{\le M}(\hat{X})_{t-W,t} \rangle
\]

Because next-period strategy PnL is linear in \(\ell\), maximizing expected signature PnL minus \(\frac{\gamma}{2}\text{Var}(\text{PnL})\) reduces to a closed-form ridge-regularized QP:

\[
\ell^* = \frac{1}{\gamma}\left(\Sigma_{\text{sig}} + \lambda_{\text{ridge}} I\right)^{-1} \mu_{\text{sig}}
\]

Per-asset (`mode="per_asset"`) and PCA-factor (`mode="factor"`) trajectories keep signature dimensionality tractable for large universes, guarded by `max_signature_dim`.

---

## 5. Multi-Speed Aim Portfolio (`GarleanuPedersenAllocator`)

Under quadratic risk \(\gamma \Sigma_{\Delta t}\) and quadratic market impact \(\Lambda\), trading toward heterogeneous alpha signals \(f_{k,t}\) with per-step persistence \(\phi_k = (\phi_k^{\text{daily}})^{\Delta t}\) solves the discrete Algebraic Riccati Equation (Gârleanu & Pedersen, *JF* 2013):

\[
\tilde{P} = \text{DARE}(\sqrt{\rho} I, \, I, \, \gamma \Sigma_{\Delta t}, \, \Lambda), \qquad M = (\tilde{P} + \Lambda)^{-1} \tilde{P}
\]

yielding the closed-form dynamic trading rule:

\[
w_t = (I - M) w_{t-1} + M \, \text{aim}_t, \qquad \text{aim}_t = \tilde{P}^{-1}\sum_k \big(\alpha_{k,t} + \rho \phi_k A_{x,k}\big)
\]

where \(A_{x,k} = (I - \rho\phi_k(I - M)^\top)^{-1}(I - M)^\top \alpha_{k,t}\).

---

## 6. Regime-Invariant Feature Governance & Optimization (`RegimeInvariantFeatureSelector` & `IRMRegularizedAllocator`)

To avoid overfitting to single-regime correlations:

- **`RegimeInvariantFeatureSelector`** partitions training data into macro/regime environments \(e \in \{1,\dots,E\}\), optionally OLS-residualizes features against confounders, and ranks features by \(|\mathbb{E}_e[\text{IC}_{j,e}]| - \lambda_{\text{inv}}\text{Std}_e(\text{IC}_{j,e})\).
- **`IRMRegularizedAllocator`** solves either:
  - **Group-DRO (`penalty="group_dro"`)**: \(\min_{w \in \mathcal{C}} \max_e \mathcal{L}_e(w)\) (exact DCP-convex in CVXPY for mean-variance, CVaR, and linear losses), or
  - **V-REx (`penalty="vrex"`)**: \(\min_{w \in \mathcal{C}} \frac{1}{E}\sum_e \mathcal{L}_e(w) + \lambda_{\text{inv}} \text{Var}_e(\mathcal{L}_e(w))\).
