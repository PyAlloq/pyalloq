# High-Dimensional, Geometric & Feature-to-Weights Optimization

Classical quantitative finance provides a rich suite of **non-Markowitz, convex optimization methods** designed to map an \(N \times K\) characteristic/factor matrix \(X_t\) directly into stable portfolio weights \(w_t \in \mathbb{R}^N\) without ever inverting a noisy \(N \times N\) sample covariance matrix.

To make every matrix shape, geometric space, and numerical pitfall concrete, each method below is anchored to a representative universe of **\(N = 23\) stocks** and **\(K = 10\) features**, with \(T\) historical trading days and (where applicable) \(M = 1{,}000\) forward return scenarios.

---

## Side-by-Side Selection Matrix (\(N = 23, K = 10\))

| Method & Allocator | Where the Geometry Lives | Feature Input Shape | Return History Needed | Needs Known Feature Signs? |
|---|---|---|---|---|
| **1a. Scenario Entropy Pooling** (`EntropyPoolingAllocator`) | Half-spaces in scenario probability simplex \(\Delta^M\) | 2D \((23, 10)\) or 3D | \((T, 23) \to (M, 23)\) | Yes (`feature_directions`, `feature_hurdles`) |
| **1b. Factor Entropy Pooling** (`FactorEntropyPoolingAllocator`) | Analytical KL projection in low-rank factor space \(\mathcal{N}(\mu_0, B\Sigma_F B^\top + D)\) | 2D \((23, 10)\) or 3D | \((T, 23)\) (optional if `cov_matrix` given) | Yes (`feature_directions`, ranking / hurdles) |
| **2. Minimum Torsion ENB** (`MinTorsionENBAllocator`) | Closest orthogonal rotation in \(10\)-dim factor space (+ residual bet) | 2D \((23, 10)\), 3D \((T, 23, 10)\), or \((T, 10)\) | \((T, 23)\) | No (pure risk & geometry diversification) |
| **3. Ellipsoidal Robust** (`EllipsoidalRobustAllocator`) | Confidence ellipsoid around \(\hat{\mu} \in \mathbb{R}^{23}\) (SOCP) | Optional 2D \((23, 10)\) or 3D \((T, 23, 10)\) | \((T, 23)\) | Yes if building \(\hat{\mu}\) from scores |
| **4. Polytope Center** (`PolytopeCenterAllocator`) | Hyperplanes directly in weight space \(\mathbb{R}^{23}\) (LP / Log-Barrier) | 2D \((23, 10)\) | **None** | Yes (`feature_bounds` / directions) |
| **5. Parametric Portfolio Policy** (`ParametricPolicyAllocator`) | Direct policy optimization over \(\theta \in \mathbb{R}^{10}\) | 3D \((T, 23, 10)\) | \((T, 23)\) | No (learns signs & weights via Elastic-Net) |
| **6. Characteristic Projections & IPCA** (`FeatureProjectionAllocator`) | Projection onto \(10\)-dim (or \(M=3\) latent) subspace | 3D \((T, 23, 10)\) | \((T, 23)\) | No |
| **7. MAXSER & MAXSER-PR** (`MAXSERAllocator`) | \(\ell_1\)-penalized regression in return space | None (MAXSER) or 3D \((T, 23, 10)\) (PR) | \((T, 23)\) | No |

---

## Causal Feature Contracts: 2D Snapshot vs. 3D Panel

PyAlloq separates **2D cross-sectional snapshots** (`extract_cross_sectional_snapshot`) from **3D historical feature panels** (`extract_feature_panel`):

1. **2D Snapshot Mode** (`features=X_2d` of shape \((N, K)\), or numeric columns of `data.cross_sectional`):
   - Standardized cross-sectionally across the \(N\) active assets (`"zscore"`, `"rank"`, or `"none"`) and optionally oriented by `feature_directions` (\(\pm 1\)).
   - Requires **zero historical features** (and for `PolytopeCenterAllocator`, zero historical returns).
2. **3D Panel Mode** (`data.features` dictionary of \(T \times N\) DataFrames):
   - **Strict Causal Lagging**: Historical training row \(t\) uses features observed at \(t - 1\) aligned to realized return \(r_t\) (`z_df.shift(1)`).
   - **Unlagged Decision Cross-Section**: Portfolio allocation at decision timestamp \(T\) uses the latest observed cross-section \(X_T\) (`z_df.iloc[-1]`), preventing both look-ahead bias and 1-day staleness.
   - **Macro Interactions**: `include_macro_interactions=True` expands causal `FeatureScope.MACRO` series \(z_{m, t}\) into cross-sectional interaction columns \(z_{m, t} \cdot \tilde{x}_{i, t, k}\).

---

## 1. Meucci's Entropy Pooling & Factor Entropy Pooling

### 1a. Scenario-Based Entropy Pooling (`EntropyPoolingAllocator`)

*Reference: Meucci (2008, Risk).*

Rather than forcing noisy point return estimates into Markowitz, start with a realistic prior scenario distribution over \(M\) simulated horizon return vectors \(R \in \mathbb{R}^{M \times 23}\) (`PCAFactorGenerator`, `FHSGenerator`, or bootstrap) with uniform prior probabilities \(p_m = 1/M\), and gently bend the probabilities \(q \in \Delta^M\) until feature-aligned views hold:

1. **Feature-Portfolio Scenarios**: Standardize today's snapshot \(\tilde{X}_t \in \mathbb{R}^{23 \times 10}\) cross-sectionally (zero mean per column, flipped by `feature_directions` so positive means bullish) and form the zero-cost long-short feature-portfolio return matrix:
   \[
   F = \frac{1}{N} R \tilde{X}_t \in \mathbb{R}^{M \times 10}
   \]
2. **Linear Half-Spaces on \(\Delta^M\)**: Require each feature portfolio's posterior expectation to clear hurdle \(\tau_k\):
   \[
   \mathbb{E}_q[f_k] = \sum_{m=1}^M q_m F_{m, k} \ge \tau_k \quad \Longleftrightarrow \quad -F^\top q \le -\tau
   \]
3. **KL / Bregman Projection**: `EntropyPooler` solves the low-dimensional \(K\)-variable Lagrange dual via L-BFGS-B for \(q^* = \arg\min_{q \in \Delta^M} \sum_{m=1}^M q_m \ln(q_m / p_m)\) subject to all view inequalities and equalities, blended with prior by confidence \(c \in [0, 1]\): \(q_c = (1 - c)p + c q^*\).
4. **Scenario Allocation**: Solve for weights \(w \in \mathbb{R}^{23}\) on \((R, q_c)\) via posterior-weighted Rockafellar–Uryasev CVaR (`solver="weighted_cvar"`):
   \[
   \max_{w, \alpha, u \ge 0} \; \mu_q^\top w - \gamma\left(\alpha + \frac{q_c^\top u}{1 - \beta}\right) - \lambda_2 \|w\|_2^2 \quad \text{s.t.} \quad u \ge -R w - \alpha, \; w \in \mathcal{W}
   \]
   or posterior-weighted Mean-Variance (`solver="weighted_mv"`). Effective scenario count is tracked via \(\text{ESS}(q_c) = \exp(-\sum_{m=1}^M q_{c,m}\ln q_{c,m})\).

---

### 1b. Factor Entropy Pooling (`FactorEntropyPooler` & `FactorEntropyPoolingAllocator`)

*Reference: Meucci, Ardia & Colasante (2014).*

Monte Carlo scenario weights degrade when \(N\) scales into the hundreds because discrete scenarios become sparse. FEP replaces discrete scenarios with a continuous low-rank Gaussian factor prior \(\mathcal{N}(\mu_0, \Sigma_0)\), \(\Sigma_0 = B \Sigma_F B^\top + D\), and projects onto feature-induced half-spaces analytically.

- **Sharpe-Ranking Hyperplanes (`FeatureRankingViewBuilder`)**: Sorts assets by cross-sectional feature score and enforces adjacent or quantile-bucket monotonicity:
  \[
  \frac{\mu_{\pi(1)}}{\sigma_{\pi(1)}} \le \frac{\mu_{\pi(2)}}{\sigma_{\pi(2)}} \le \dots \le \frac{\mu_{\pi(N)}}{\sigma_{\pi(N)}}, \qquad \text{or} \qquad \frac{1}{|B_q|}\sum_{i \in B_q}\frac{\mu_i}{\sigma_i} - \frac{1}{|B_{q+1}|}\sum_{j \in B_{q+1}}\frac{\mu_j}{\sigma_j} \le -\delta_{\text{Sharpe}}
  \]
- **Analytical Lagrange Dual**: Minimizing \(D_{\text{KL}}(\mathcal{N}(\mu, \Sigma_0) \,\|\, \mathcal{N}(\mu_0, \Sigma_0)) = \frac{1}{2}(\mu - \mu_0)^\top \Sigma_0^{-1}(\mu - \mu_0)\) subject to \(G \mu \le h\) yields the strictly convex \(V\)-dimensional dual QP:
  \[
  \min_{\lambda,\; \nu \ge 0} \; \frac{1}{2}\gamma^\top (G \Sigma_0 G^\top)\gamma + \gamma^\top(h - G\mu_0)
  \]
  evaluated via low-rank matvecs \(\Sigma_0 G^\top = B \Sigma_F (B^\top G^\top) + D G^\top\) without ever inverting \(\Sigma_0\), recovering \(\mu_{\text{post}} = \mu_0 - \Sigma_0 G^\top \gamma^*\). When `update_covariance=True`, posterior dispersion is tightened along the active view subspace \(G_{\text{act}}\) while guaranteeing strict positive-definiteness.

---

## 2. Minimum Torsion Bets & Effective Number of Bets (ENB)

*References: Meucci (2009); Meucci, Santangelo & Deguest (2015).*

Correlated features (e.g., Value and Dividend Yield) or correlated stocks create an illusion of diversification. **Why not PCA?** PCA axes are arbitrary eigenvectors that lose economic identity and flip signs unpredictably across rebalances.

Given factor covariance \(\Sigma_F \in \mathbb{R}^{10 \times 10}\) (estimated from `(T, 10)` `factor_returns`, causal time-varying cross-sectional factor regressions on 3D `X_hist`, or 2D loadings), `compute_minimum_torsion` solves for the unique \(10 \times 10\) transformation \(t_{\text{MT}}\) minimizing tracking error to the original factors subject to exact uncorrelatedness:

\[
t_{\text{MT}} = \arg\min_{t} \; \text{TrackingError}(t F, F) \quad \text{s.t.} \quad \text{Cov}(t F) = t \Sigma_F t^\top = \Lambda \text{ (diagonal)}
\]

via iterative polar decomposition (`t_MT = D_sigma diag(d) pi C^{-1/2} D_sigma^{-1}`).

### Accounting for Idiosyncratic Residual Risk when \(K < N\)

With \(K = 10\) factors across \(N = 23\) stocks, an optimizer maximizing factor-only entropy could dump portfolio risk into idiosyncratic stock noise orthogonal to all 10 factors. When `include_residual_bet=True`, `MinTorsionENBAllocator` decomposes total portfolio variance into the \(K\) uncorrelated torsion bets **plus** the residual variance \(v_{\text{resid}}(w) = w^\top \Sigma_e w\):

\[
d_k(w) = \frac{b_k(w)^2 \Lambda_{kk}}{V_{\text{total}}(w)} \quad (k=1,\dots,10), \qquad d_{\text{resid}}(w) = \frac{w^\top \Sigma_e w}{V_{\text{total}}(w)}, \qquad \sum_{j=1}^{K+1} d_j(w) = 1
\]

and maximizes the **Effective Number of Bets** \(\mathcal{N}_{\text{Ent}}(w) = \exp(-\sum_{j} d_j(w) \ln d_j(w))\) via multi-start analytical-gradient `SLSQP`.

---

## 3. Ellipsoidal / Geometric Robust Allocation

*Reference: Meucci (2005, Risk and Asset Allocation).*

Surrounding \(\hat{\mu} \in \mathbb{R}^{23}\) with a confidence ellipsoid \(\mathcal{E} = \{\mu : (\mu - \hat{\mu})^\top S_\mu^{-1}(\mu - \hat{\mu}) \le \kappa_\mu^2\}\) and inflating covariance by \((1 + \kappa_\Sigma)\hat{\Sigma}\), worst-case mean-variance optimization collapses by Cauchy–Schwarz to an exact **Second-Order Cone Program (SOCP)**:

\[
\max_{w \in \mathcal{W}} \; \hat{\mu}^\top w - \kappa_\mu \|S_\mu^{1/2} w\|_2 - \frac{\gamma}{2}(1 + \kappa_\Sigma)\, w^\top \hat{\Sigma} w
\]

`EllipsoidalRobustAllocator` supports five uncertainty geometries for \(S_\mu\):

- `"sample"` (\(\hat{\Sigma} / T\)), `"diagonal"` (\(\text{diag}(\hat{\Sigma}) / T\)), and `"identity"` (\(\bar{\sigma}^2 / T \cdot I\)).
- `"feature_residual"` (3D panel): fits cross-sectional Ridge regression and scales \(S_{\mu, ii}\) by each stock's residual prediction variance and leverage \(1 + h_i\).
- `"feature_disagreement"` (2D or 3D): scales \(S_{\mu, ii} \propto (1 + \text{std}_k(\tilde{x}_{i, k})^2)\) so stocks with conflicting signals automatically receive wider ellipsoids and smaller weights.

---

## 4. Polytope Center Optimization (Chebyshev & Analytic Center)

*Reference: Boyd & Vandenberghe (2004, Convex Optimization).*

`PolytopeCenterAllocator` requires **no historical returns at all**—only today's 2D feature snapshot \(X_t \in \mathbb{R}^{23 \times 10}\) and linear feature bounds \(l_k \le x_{:, k}^\top w \le u_k\). Stacking all feature bounds, neutrality bands \(|x_{:, k}^\top w| \le \epsilon\), box limits, and sector caps yields a convex polytope \(\mathcal{P} = \{w : a_j^\top w \le b_j,\; C w = d\}\):

- **Chebyshev Center (LP/SOCP):** Maximizes the inscribed Euclidean ball radius \(r\):
  \[
  \max_{w, r \ge 0} \; r \quad \text{s.t.} \quad a_j^\top w + r \|a_j\|_2 \le b_j \;\; \forall j, \quad C w = d
  \]
- **Analytic Center (Convex Log-Barrier):** Minimizes \(-\sum_j \ln(b_j - a_j^\top w)\), repelling weights smoothly away from every boundary and extreme corner \(w_i = 0\) or \(w_i = w_{\max}\).

If user-supplied feature half-spaces are mutually infeasible, `allow_slack_relaxation=True` solves a Phase-1 minimum-\(\ell_1\) slack LP to minimally widen soft feature boundaries before centering.

---

## 5. Regularized Parametric Portfolio Policies (PPP)

*References: Brandt, Santa-Clara & Valkanov (2009, RFS); DeMiguel, Martín-Utrera, Nogales & Uppal (2020, RFS).*

`ParametricPolicyAllocator` reduces dimension from \(N = 23\) (or \(500\)) assets to \(K = 10\) feature tilt parameters \(\theta \in \mathbb{R}^{10}\):

\[
w_{i, t}(\theta) = \bar{w}_{i, t} + \frac{1}{N_t}\sum_{k=1}^{K}\theta_k \tilde{x}_{i, t, k}, \qquad r_{p, t+1}(\theta) = r_{\text{bench}, t+1} + \theta^\top f_{t+1}, \qquad f_{t+1, k} = \frac{1}{N_t}\sum_{i=1}^{N_t}\tilde{x}_{i, t, k} r_{i, t+1}
\]

!!! warning "Common Pitfall: Daily vs. Annualized Regularization Scale"
    On daily returns, \(\bar{r} \approx 3\times 10^{-4}\) and \(\sigma^2 \approx 10^{-4}\). Applying \(\lambda_1 = 10^{-3}\) directly to an unscaled daily objective is larger than the entire daily expected return and zeroes out \(\theta\). `ParametricPolicyAllocator(annualize_objective=True)` scales mean and variance by the annualization factor (e.g., \(252\)) so default Elastic-Net penalties remain well-calibrated across daily, weekly, and monthly data, and supports `auto_tune_reg=True` for out-of-sample CV selection.

When `turnover_cost_bps > 0`, turnover is computed against drifted pre-rebalance weights \(w_{i, t^-} \approx w_{i, t-1}\frac{1 + r_{i, t}}{1 + r_{\text{bench}, t}}\), preserving exact DCP convexity across `"mean_variance"`, `"crra"`, and `"cvar"` utilities.

---

## 6. Characteristic-Managed Projections & Instrumented PCA (IPCA)

*References: Fama & MacBeth (1973); Kelly, Pruitt & Su (2019, JFE).*

Using standardized characteristics \(X_t \in \mathbb{R}^{23 \times 10}\), `FeatureProjectionAllocator` builds pure unit-exposure characteristic portfolios:

\[
P_t^{\text{OLS}} = X_t (X_t^\top X_t + \delta I)^{-1}, \qquad P_t^{\text{GLS}} = \hat{\Sigma}^{-1} X_t (X_t^\top \hat{\Sigma}^{-1} X_t + \delta I)^{-1}
\]

satisfying \(X_t^\top P_t \approx I_{10}\). When features are collinear (e.g., 20d, 60d, and 120d momentum), `"ipca"` mode compresses \(K = 10\) features into \(M \ll K\) dynamic latent factors via Alternating Least Squares:

\[
r_{i, t+1} = x_{i, t}^\top \Gamma_\alpha + x_{i, t}^\top \Gamma_\beta f_{t+1} + \epsilon_{i, t+1}
\]

with optional pricing-error intercept \(\Gamma_\alpha\) (`include_alpha=True`), `total_r2` and `predictive_r2` diagnostics, pluggable `meta_allocator`, and optional `benchmark` overlay \(w_t = \bar{w}_t + s \cdot P_t \alpha_t\).

---

## 7. MAXSER & MAXSER-PR

*References: Ao, Li & Zheng (2019, RFS); Huang, Li & Zheng (2025).*

MAXSER converts risk-constrained maximum Sharpe optimization at volatility target \(\sigma^*\) into an \(\ell_1\)-penalized regression onto the bias-corrected scalar target \(\hat{r}_c = \sigma \frac{1 + \hat{\theta}_a}{\sqrt{\hat{\theta}_a}}\):

\[
\hat{w}^* = \arg\min_{w \in \mathbb{R}^{23}} \; \frac{1}{T}\sum_{t=1}^T \left(\hat{r}_c - w^\top r_t\right)^2 + \lambda \|w\|_1
\]

using the Kan–Zhou finite-sample bias-corrected \(\hat{\theta}_a\) (and Ledoit–Wolf shrinkage when \(N \ge T - 2\)).

!!! warning "Common Pitfall: Long-Only Simplex \(\ell_1\) Collapse"
    When `long_only=True` and `fully_invested=True`, \(\|w\|_1 = \sum_{i=1}^N w_i \equiv 1\) is constant over the feasible set, so an unshifted \(\lambda \|w\|_1\) penalty provides **zero regularization**. `MAXSERAllocator` automatically switches to **active-deviation Elastic-Net** \(\lambda(\|w - \bar{w}\|_1 + \rho \|w - \bar{w}\|_2^2)\) around \(\bar{w} = \mathbf{1}/N\) tuned via constrained K-fold cross-validation.

In **MAXSER-PR** (`use_features=True`), `MAXSERAllocator` estimates a scale-invariant cross-sectional Ridge slope \(\hat{\gamma}\) on lagged features \(X_{t-1} \to r_t\), reports out-of-sample `pr_r2`, and integrates feature predictions via either `"conditional_mean"` or `"factor_augmented"` mode while maintaining target volatility \(\sigma^*\).
