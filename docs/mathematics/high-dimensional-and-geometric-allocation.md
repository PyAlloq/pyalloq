# High-Dimensional, Geometric & Feature-to-Weights Optimization

Classical quantitative finance provides a rich set of convex, non-Markowitz optimization methods that map an \(N \times K\) characteristic/factor matrix \(X_t\) directly into stable portfolio weights \(w_t \in \mathbb{R}^N\) without inverting a noisy \(N \times N\) sample covariance matrix.

---

## 1. Meucci's Geometric & Hyperplane Methods

### Factor Entropy Pooling (FEP) with Feature-Ranking Hyperplanes

*Reference: Meucci, Ardia & Colasante (2014).*

Rather than operating on Monte Carlo scenario weights (which suffers in high dimensions), FEP parameterizes the prior joint return distribution in a low-rank factor space \(\mathcal{N}(\mu_0, \Sigma_0)\) with \(\Sigma_0 = B \Sigma_F B^\top + D\).

Cross-sectional features \(x_k\) are converted into linear inequality half-spaces on Sharpe ratios (`FeatureRankingViewBuilder`):

\[
\frac{\mu_{\pi(1)}}{\sigma_{\pi(1)}} \le \frac{\mu_{\pi(2)}}{\sigma_{\pi(2)}} \le \dots \le \frac{\mu_{\pi(N)}}{\sigma_{\pi(N)}}
\]

or across \(Q\) quantile buckets. Stacking equality views \(C_{\text{eq}}\mu = d_{\text{eq}}\) and inequality views \(A_{\text{ineq}}\mu \le b_{\text{ineq}}\) into \(G\mu \le h\), the KL (Bregman) projection onto the convex view polytope minimizes:

\[
D_{\text{KL}}\!\left(\mathcal{N}(\mu, \Sigma_0) \,\|\, \mathcal{N}(\mu_0, \Sigma_0)\right) = \frac{1}{2}(\mu - \mu_0)^\top \Sigma_0^{-1}(\mu - \mu_0)
\]

whose strictly convex Lagrange dual in \(V = k_{\text{eq}} + k_{\text{ineq}}\) variables \(\gamma = [\lambda; \nu]\), \(\nu \ge 0\):

\[
\min_{\lambda,\; \nu \ge 0} \;\frac{1}{2}\gamma^\top (G \Sigma_0 G^\top)\gamma + \gamma^\top(h - G\mu_0)
\]

never inverts \(\Sigma_0\) and recovers the posterior mean \(\mu_{\text{post}} = \mu_0 - \Sigma_0 G^\top \gamma^*\), blended with confidence \(c \in [0, 1]\) as \(\mu_c = (1 - c)\mu_0 + c\mu_{\text{post}}\).

---

### Minimum Torsion Bets & Effective Number of Bets (ENB)

*References: Meucci (2009); Meucci, Santangelo & Deguest (2015).*

Given correlated factors/assets with covariance \(\Sigma\), the Minimum Torsion matrix \(t_{\text{MT}}\) is the linear transformation closest to the identity such that \(\text{Cov}(t_{\text{MT}} F) = t_{\text{MT}}\Sigma t_{\text{MT}}^\top = \Lambda\) is diagonal, computed via iterative polar decomposition.

For portfolio weights \(w\) with torsion bet exposures \(b(w) = t_{\text{MT}}^{-\top} B^\top w\) and variance contributions \(d_k(w) = b_k(w)^2 \Lambda_{kk} / (b(w)^\top \Lambda b(w))\), `MinTorsionENBAllocator` maximizes the **Effective Number of Bets**:

\[
\mathcal{N}_{\text{Ent}}(w) = \exp\!\left(-\sum_{k=1}^K d_k(w)\ln d_k(w)\right)
\]

---

### Ellipsoidal / Geometric Robust Allocation

*Reference: Meucci (2005, Risk and Asset Allocation).*

Estimation risk around \((\hat{\mu}, \hat{\Sigma})\) is modeled via a location-dispersion uncertainty ellipsoid \(\{\mu : (\mu - \hat{\mu})^\top S_\mu^{-1}(\mu - \hat{\mu}) \le \kappa_\mu^2\}\) and covariance inflation \((1 + \kappa_\Sigma)\hat{\Sigma}\). Maximizing worst-case utility reduces to an exact Second-Order Cone Program (SOCP):

\[
\max_{w \in \mathcal{W}} \; \hat{\mu}^\top w - \kappa_\mu \|S_\mu^{1/2} w\|_2 - \frac{\gamma}{2}(1 + \kappa_\Sigma)\, w^\top \hat{\Sigma} w
\]

---

## 2. Direct Feature-to-Weights Classical Optimizers

### Regularized Parametric Portfolio Policies (PPP)

*References: Brandt, Santa-Clara & Valkanov (2009, RFS); DeMiguel, Martín-Utrera, Nogales & Uppal (2020, RFS).*

`ParametricPolicyAllocator` collapses the \(N\)-asset optimization into \(K\) feature coefficients \(\theta \in \mathbb{R}^K\):

\[
w_{i,t}(\theta) = \bar{w}_{i,t} + \frac{1}{N_t}\theta^\top \tilde{x}_{i,t}
\]

Because each column of \(\tilde{x}_{i,t}\) is cross-sectionally demeaned (\(\sum_i \tilde{x}_{i,t,k} = 0\)), active tilts sum to zero by construction. Maximizing Mean-Variance, CRRA, or CVaR utility net of Elastic-Net regularization and optional L1 turnover costs:

\[
\max_{\theta \in \mathbb{R}^K} \; \frac{1}{T}\sum_{t=1}^T U\!\left(w_t(\theta)^\top r_{t+1} - c\|w_t(\theta) - w_{t-1}(\theta)\|_1\right) - \lambda_1 \|\theta\|_1 - \lambda_2 \|\theta\|_2^2
\]

scales independently of universe size \(N\).

---

### MAXSER & MAXSER-PR

*References: Ao, Li & Zheng (2019, RFS); Huang, Li & Zheng (2025).*

MAXSER converts risk-constrained maximum Sharpe optimization into an \(\ell_1\)-penalized regression onto an analytically bias-corrected scalar response \(\hat{r}_c = \frac{1 + \hat{\theta}_a}{\sqrt{\hat{\theta}_a}} \sigma^*\):

\[
\hat{w}^* = \arg\min_{w \in \mathbb{R}^N} \; \frac{1}{T}\sum_{t=1}^T \left(\hat{r}_c - w^\top r_t\right)^2 + \lambda \|w\|_1
\]

where \(\hat{\theta}_a\) is the Kan-Zhou finite-sample bias-corrected squared maximum Sharpe ratio (with Ledoit-Wolf shrinkage when \(N \ge T - 2\)). MAXSER-PR integrates cross-sectional feature return predictions directly into the regression response while preserving volatility control.

---

### Characteristic-Managed Projections & Instrumented PCA (IPCA)

*References: Fama & MacBeth (1973); Kelly, Pruitt & Su (2019, JFE).*

Given \(X_t \in \mathbb{R}^{N \times K}\), `FeatureProjectionAllocator` projects asset space onto the characteristic subspace:

\[
P_t^{\text{OLS}} = X_t (X_t^\top X_t + \delta I)^{-1}, \qquad P_t^{\text{GLS}} = \hat{\Sigma}^{-1} X_t (X_t^\top \hat{\Sigma}^{-1} X_t + \delta I)^{-1}
\]

In `"ipca"` mode, Alternating Least Squares estimates dynamic latent loadings \(\beta_{i,t} = \Gamma^\top x_{i,t}\) compressing \(K\) collinear features into \(M \ll K\) factors. A pluggable `meta_allocator` solves the small \(K \times K\) (or \(M \times M\)) allocation \(\alpha_t\), mapping back via \(w_t = P_t \alpha_t\).

---

### Polytope Center Optimization (Chebyshev & Analytic Center)

*Reference: Boyd & Vandenberghe (2004, Convex Optimization).*

`PolytopeCenterAllocator` replaces return estimation entirely with a convex polytope \(\mathcal{P} = \{w : a_j^\top w \le b_j,\; Cw = d\}\) encoding feature tilts, factor neutrality, box caps, and sector limits:

- **Chebyshev Center (LP/SOCP):** \(\max_{w, r \ge 0} r\) s.t. \(a_j^\top w + r \|a_j\|_2 \le b_j\).
- **Analytic Center (Log-Barrier):** \(\min_w -\sum_j \ln(b_j - a_j^\top w)\), yielding a strictly interior, naturally diversified portfolio.
