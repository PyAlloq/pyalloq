# Orthogonal Portfolio Optimization Paradigms

Classical plug-in allocators rely on estimating expected returns \(\hat{\mu} \in \mathbb{R}^N\) and covariance \(\hat{\Sigma} \in \mathbb{S}_{++}^{N \times N}\) on an assumed stationary distribution. In noisy, non-Markovian, and regime-shifting financial markets, small estimation errors in \(\hat{\mu}\) or instability in \(\hat{\Sigma}^{-1}\) frequently erase theoretical efficiency.

PyAlloq complements mean-variance, hierarchical, and DRO allocators with **six orthogonal mathematical paradigms** that operate on completely different foundations: capitalization geometry (SPT), adversarial online convex optimization (OLPS), ergodic log-growth under path drawdowns (Kelly), rough-path iterated integrals (Signature Trading), multi-speed Riccati stochastic control (Gârleanu–Pedersen), and cross-regime invariance (IRM / Group DRO / V-REx).

---

## Cross-Paradigm Selection Matrix

| Paradigm & Class | Core Object / Geometry | Return & Cov Required? | Convexity & Solver | Primary Edge | Principal Failure Mode |
|---|---|---|---|---|---|
| **1. Stochastic Portfolio Theory**<br>`DiversityWeightedAllocator`, `EntropyWeightedAllocator`, `RankBasedFGPAllocator` | Market-cap weights \(\mu_t \in \Delta^N\) & generating function \(G(\mu_t)\) | Neither (`MarketCap` only) | Closed-form algebraic | Zero estimation error; harvests rebalancing premium \(\gamma^*_w\) | Extreme market concentration collapse (\(D_p(\mu_t) \to 1\)) |
| **2. Online Portfolio Selection**<br>`OLPSAllocator` (`universal`, `eg`, `ons`, `olmar`, `pamr`) | Sequential price relatives \(x_t \in \mathbb{R}_{++}^N\) on \(\Delta^N\) | Neither (prices only) | Closed-form / FISTA simplex projection | Distribution-free worst-case regret bounds vs. BCRP | `olmar`/`pamr` high turnover under heavy transaction costs |
| **3. Drawdown-Constrained Kelly**<br>`FractionalKellyAllocator` | Empirical log-wealth \(g(w)\) & HWM drawdown \(d_t\) | Returns history only | Exponential cone + LP (`CLARABEL`/`SCS`) | Maximizes ergodic geometric compounding while capping ruin/CDaR | Full Kelly over-bets under skewed/fat-tailed return estimates |
| **4. Convex Signature Trading**<br>`SignaturePortfolioAllocator` | Truncated Chen signature \(S^{\le M}(\hat{X})_{t-W,t} \in \mathbb{R}^{d_{\text{sig}}}\) | Prices (+ optional factor paths) | Exact Ridge QP (closed-form linear solve) | Captures non-linear, non-Markovian lead-lag paths without DL instability | Curse of dimensionality in joint mode if \(D\) is large |
| **5. Multi-Speed Aim Portfolio**<br>`GarleanuPedersenAllocator` | Heterogeneous signal persistences \(\phi_k = (\phi_k^{\text{daily}})^{\Delta t}\) & quadratic impact \(\Lambda\) | \(\Sigma\) + multi-speed signals | Exact Discrete Algebraic Riccati Equation (`solve_discrete_are`) | Trades fast on slow alpha, attenuates transient noise automatically | Assumes unconstrained linear-quadratic dynamics prior to projection |
| **6. Regime-Invariant Allocation**<br>`RegimeInvariantFeatureSelector`, `IRMRegularizedAllocator` | Macro/regime environments \(e \in \{1,\dots,E\}\) | Returns per env (+ features for selector) | Convex epigraph (`group_dro`) / QP or SLSQP (`vrex`) | Suppresses spurious single-regime correlations & tail-regime collapse | Over-conservatism if environments reflect noise rather than structure |

---

## 1. Stochastic Portfolio Theory (SPT) & Functionally Generated Portfolios

*Reference: [Fernholz (2002); Fernholz, Karatzas & Kardaras (2005)](../references/papers.md#fernholz-spt-2002).*

Stochastic Portfolio Theory rejects the assumption that asset prices possess estimable drift parameters \(\mu\). Instead, let equity market capitalizations \(X_1(t), \dots, X_N(t) > 0\) follow strictly positive continuous semimartingales:

\[
d\log X_i(t) = \gamma_i(t)\,dt + \sum_{\nu=1}^D \xi_{i\nu}(t)\,dW_\nu(t), \qquad i = 1, \dots, N
\]

with total market capitalization \(X_M(t) = \sum_{j=1}^N X_j(t)\) and **market-portfolio capitalization weights**:

\[
\mu_i(t) = \frac{X_i(t)}{X_M(t)} \in \Delta^N
\]

Let \(\Sigma(t) = \xi(t)\xi(t)^\top \in \mathbb{S}_{++}^{N \times N}\) denote the instantaneous asset covariance matrix, \(\sigma_M^2(t) = \mu(t)^\top \Sigma(t) \mu(t)\) the market variance, and \(\tau_{ij}(t)\) the **relative covariance** of asset log-weights against the market portfolio:

\[
\tau_{ij}(t) = \big(\Sigma(t) - \Sigma(t)\mu(t)\mathbf{1}^\top - \mathbf{1}\mu(t)^\top \Sigma(t) + \sigma_M^2(t)\mathbf{1}\mathbf{1}^\top\big)_{ij} = \big(e_i - \mu(t)\big)^\top \Sigma(t) \big(e_j - \mu(t)\big)
\]

### Fernholz's Master Formula (Derivation Sketch)

For any portfolio \(w(t) \in \Delta^N\) with wealth process \(Z_w(t)\), Itô's rule applied to the relative log-wealth \(\log(Z_w(t)/Z_\mu(t))\) gives:

\[
d\log\frac{Z_w(t)}{Z_\mu(t)} = \sum_{i=1}^N w_i(t)\,d\log \mu_i(t) + \gamma^*_w(t)\,dt
\]

where the **excess growth rate** \(\gamma^*_w(t)\) arises directly from the Itô quadratic-variation correction converting arithmetic portfolio returns into logarithmic growth:

\[
\gamma^*_w(t) = \frac{1}{2}\left(\sum_{i=1}^N w_i(t)\,\Sigma_{ii}(t) - w(t)^\top \Sigma(t) w(t)\right) = \frac{1}{2}\sum_{i=1}^N w_i(t)\,\tau_{ii}^w(t) \ge 0
\]

Non-negativity \(\gamma^*_w(t) \ge 0\) follows immediately from Jensen's inequality on the probability measure \(w \in \Delta^N\): writing \(w^\top \Sigma w = \|\xi^\top w\|_2^2 = \|\sum_i w_i \xi_i\|_2^2\), convexity of \(\|\cdot\|_2^2\) yields \(\sum_i w_i \|\xi_i\|_2^2 \ge \|\sum_i w_i \xi_i\|_2^2 = w^\top \Sigma w\).

Now suppose \(G : U \to (0, \infty)\) is a \(C^2\) strictly positive, concave generating function defined on an open neighborhood \(U \supset \Delta^N\), and define portfolio weights by the **Fernholz gradient transform**:

\[
w_i(t) = \mu_i(t)\left(\frac{\partial \log G(\mu(t))}{\partial \mu_i} + 1 - \sum_{j=1}^N \mu_j(t)\frac{\partial \log G(\mu(t))}{\partial \mu_j}\right), \qquad \sum_{i=1}^N w_i(t) = 1
\]

Applying Itô's lemma to \(\log G(\mu(t))\) and matching the local martingale term \(\sum_i \frac{\partial \log G}{\partial \mu_i}\,d\mu_i = \sum_i w_i\,d\log\mu_i\) cancels all stochastic integrals \(d\mu_i(t)\), yielding **Fernholz's Master Formula**:

\[
\log\frac{Z_w(T)}{Z_\mu(T)} = \log\frac{G(\mu(T))}{G(\mu(0))} + \Theta(T)
\]

with finite-variation **drift process**:

\[
d\Theta(t) = -\frac{1}{2\,G(\mu(t))}\sum_{i,j=1}^N \frac{\partial^2 G(\mu(t))}{\partial \mu_i \partial \mu_j}\,\mu_i(t)\mu_j(t)\,\tau_{ij}(t)\,dt
\]

Because \(G\) is concave (\(\nabla^2 G \preceq 0\)) and \(\tau\) is positive semidefinite, **\(d\Theta(t) \ge 0\) almost surely** without estimating \(\mu\) or \(\Sigma\)! So long as market diversity \(\log G(\mu(T))\) does not collapse to \(-\infty\), the cumulative rebalancing premium \(\Theta(T)\) beats the cap-weighted index over sufficient horizons.

### Implemented Generating Functions in PyAlloq

1. **Diversity-Weighted Portfolio (`DiversityWeightedAllocator`)**:
   Set \(G_p(\mu) = D_p(\mu) = \left(\sum_{i=1}^N \mu_i^p\right)^{1/p}\) for \(p \in (0, 1)\). Since \(\frac{\partial \log D_p}{\partial \mu_i} = \frac{\mu_i^{p-1}}{\sum_j \mu_j^p}\), Euler's homogeneity identity \(\sum_j \mu_j \frac{\partial \log D_p}{\partial \mu_j} = 1\) simplifies the Fernholz formula to:
   \[
   w_i^{\text{DW}}(t) = \frac{\mu_i(t)^p}{\sum_{j=1}^N \mu_j(t)^p}, \qquad d\Theta_t = (1 - p)\,\gamma^*_{w^{\text{DW}}}(t)\,dt \ge 0
   \]
   - \(p = 1\) recovers capitalization weighting; \(p \to 0^+\) approaches \(1/N\); typical institutional choices \(p \in [0.5, 0.75]\) preserve megacap capacity while harvesting dispersion.
2. **Entropy-Weighted Portfolio (`EntropyWeightedAllocator`)**:
   Set \(G(\mu) = S(\mu) + c = c - \sum_{i=1}^N \mu_i \log \mu_i\) with damping constant \(c \ge 0\). Differentiating gives \(\frac{\partial S}{\partial \mu_i} = -(1 + \log \mu_i)\), so:
   \[
   w_i^{\text{EW}}(t) = \mu_i(t)\,\frac{c - \log \mu_i(t)}{S(\mu(t)) + c}, \qquad d\Theta_t = \frac{\gamma^*_\mu(t)}{S(\mu(t)) + c}\,dt \ge 0
   \]
3. **Rank-Based FGP (`RankBasedFGPAllocator`)**:
   Orders capitalization shares \(\mu_{(1)}(t) \ge \mu_{(2)}(t) \ge \dots \ge \mu_{(N)}(t)\), selects the top \(K = \text{top\_k}\) names, and assigns \(w_{(k)} \propto \mu_{(k)}^{\text{exponent}}\). In continuous time, rank switching introduces an extra negative local-time boundary leakage term \(-\frac{1}{2}\sum_{k} \Lambda_{k,k+1}\) when names cross the rank-\(K\) cutoff.

### Worked 3-Asset Numerical Example (`MarketDiversityDiagnostic`)

Consider \(N = 3\) stocks with point-in-time market caps \((600, 300, 100)\) (\(\mu = (0.60, 0.30, 0.10)\)) and annualized covariance:

\[
\Sigma = \begin{bmatrix} 0.040 & 0.015 & 0.010 \\ 0.015 & 0.0625 & 0.012 \\ 0.010 & 0.012 & 0.090 \end{bmatrix}, \qquad \operatorname{diag}(\Sigma) = (0.040,\, 0.0625,\, 0.090)
\]

- **Diversity (\(p=0.5\)) & Shannon Entropy**:
  \(D_{0.5}(\mu) = (\sqrt{0.6} + \sqrt{0.3} + \sqrt{0.1})^2 = (0.7746 + 0.5477 + 0.3162)^2 = 2.6848\).
  \(S(\mu) = -(0.6\ln 0.6 + 0.3\ln 0.3 + 0.1\ln 0.1) = 0.8979\).
- **Diversity-Weighted (\(p=0.5\))**:
  \(w^{\text{DW}} = (0.7746, 0.5477, 0.3162) / 1.6385 = (0.4727, 0.3343, 0.1930)\).
  Notice small-cap allocation rises from \(10\% \to 19.3\%\) and megacap shrinks from \(60\% \to 47.3\%\).
- **Excess Growth Rate \(\gamma^*_{w^{\text{DW}}}\)**:
  \(\sum_i w_i^{\text{DW}}\Sigma_{ii} = 0.05717\), while \((w^{\text{DW}})^\top \Sigma w^{\text{DW}} = 0.02821\). Thus:
  \[
  \gamma^*_{w^{\text{DW}}} = \frac{1}{2}(0.05717 - 0.02821) = 1.448\%/\text{year}, \qquad \text{drift rate} = (1 - 0.5)\gamma^* = 0.724\%/\text{year}
  \]

!!! note "Point-in-Time Capitalization Required"
    Never synthesize market caps from unadjusted prices alone unless share counts are constant. Pair `EDGARSharesOutstandingClient` with `ExogenousFeatureBridge(compute_market_cap=True)` (see [Exogenous & Microstructure Mathematics](exogenous-and-microstructure.md#3-credit-plumbing-macro-funding-cross-market-signals)) so `DiversityWeightedAllocator` consumes true causal \(C_i^{\text{PiT}}(t) = S_i^{\text{PiT}}(t) P_i(t)\).

---

## 2. Stateless Online Portfolio Selection (`OLPSAllocator`)

*Reference: [Cover (1991); Helmbold et al. (1998); Agarwal et al. (2006); Li & Hoi (2012)](../references/papers.md#olps-cover-ons).*

Online Portfolio Selection casts investing as a **distribution-free sequential game** against an arbitrary price-relative sequence \(x_t = P_t \oslash P_{t-1} \in \mathbb{R}_{++}^N\) for \(t = 1, \dots, T\). At round \(t\), the learner picks \(b_t \in \Delta^N\) before seeing \(x_t\), earning log-wealth \(\log(b_t^\top x_t)\). Performance is measured via **worst-case regret** against the Best Constant Rebalanced Portfolio (BCRP) in hindsight, \(b^* \in \arg\max_{b \in \Delta^N} \sum_{t=1}^T \log(b^\top x_t)\):

\[
R_T = \sum_{t=1}^T \log\big((b^*)^\top x_t\big) - \sum_{t=1}^T \log\big(b_t^\top x_t\big)
\]

Sublinear regret (\(R_T / T \to 0\)) guarantees that the online algorithm matches the hindsight BCRP asymptotic growth rate on **every** bounded market sequence without probabilistic assumptions.

### Five Implemented OLPS Algorithms

1. **Cover's Universal Portfolio (`strategy="universal"`)**:
   Allocates according to the historical wealth-weighted average over a uniform \(\text{Dir}(\mathbf{1})\) prior on \(\Delta^N\):
   \[
   b_{t+1} = \frac{\int_{\Delta^N} b\, W_t(b)\, d\nu(b)}{\int_{\Delta^N} W_t(b)\, d\nu(b)}, \qquad W_t(b) = \prod_{s=1}^t (b^\top x_s)
   \]
   Achieves universal \(O(N \log T)\) regret. PyAlloq evaluates the integral via deterministic-seed Monte Carlo Dirichlet sampling (`universal_n_samples`) in log-space with max-shift stabilization.

2. **Exponentiated Gradient (`strategy="eg"`)**:
   Maximizes the first-order linearized log-return regularized by KL divergence \(D_{\text{KL}}(b \,\|\, b_t) = \sum_i b_i \log(b_i / b_{t,i})\):
   \[
   b_{t+1} = \arg\max_{b \in \Delta^N} \; \eta\,\frac{b^\top x_t}{b_t^\top x_t} - D_{\text{KL}}(b \,\|\, b_t) \implies b_{t+1,i} = \frac{b_{t,i} \exp\big(\eta\, x_{t,i} / (b_t^\top x_t)\big)}{\sum_{j=1}^N b_{t,j} \exp\big(\eta\, x_{t,j} / (b_t^\top x_t)\big)}
   \]
   Notice this matches **multiplicative mirror descent** on the simplex with \(O(\sqrt{T \log N})\) regret.

3. **Online Newton Step (`strategy="ons"`)**:
   Exploits the fact that \(f_t(b) = -\log(b^\top x_t)\) is \(\alpha\)-**exp-concave** (strongly curved along the gradient direction \(r_t = x_t / (b_t^\top x_t)\)), achieving **\(O(N \log T)\) regret** rather than \(O(\sqrt{T})\). Accumulating the rank-1 outer-product Hessian proxy and cumulative gradient:
   \[
   A_t = \delta I + \sum_{s=1}^t r_s r_s^\top \in \mathbb{S}_{++}^{N \times N}, \qquad g_t = \sum_{s=1}^t r_s, \qquad q_t = \frac{1}{\beta} A_t^{-1} g_t
   \]
   `OLPSAllocator` projects \(q_t\) back onto \(\Delta^N\) under the generalized Mahalanobis norm induced by \(A_t\):
   \[
   \tilde{b}_{t+1} = \Pi_{\Delta^N}^{A_t}(q_t) = \arg\min_{b \in \Delta^N} \frac{1}{2}(b - q_t)^\top A_t (b - q_t), \qquad b_{t+1} = (1 - \eta)\,\tilde{b}_{t+1} + \eta\,\frac{\mathbf{1}}{N}
   \]
   where `_project_simplex_mahalanobis` solves the quadratic simplex projection via Nesterov-accelerated FISTA (`step = 1 / \lambda_{\max}(A_t)`).

4. **On-Line Moving Average Reversion (`strategy="olmar"`)**:
   Predicts mean reversion back to the \(W\)-day arithmetic moving average \(\hat{x}_{t+1} = \text{SMA}_W(P)_t \oslash P_t \in \mathbb{R}_{++}^N\). Solving the minimum-KL-deviation passive-aggressive projection onto the threshold half-space \(\{b : b^\top \hat{x}_{t+1} \ge \epsilon\}\) yields the closed-form KKT multiplier:
   \[
   v = \hat{x}_{t+1} - \bar{x}_{t+1}\mathbf{1}, \qquad \lambda_t = \max\!\left(0,\, \frac{\epsilon - b_t^\top \hat{x}_{t+1}}{\|v\|_2^2}\right), \qquad b_{t+1} = \Pi_{\Delta^N}\!\big(b_t + \lambda_t v\big)
   \]

5. **Passive-Aggressive Mean Reversion (`strategy="pamr"`)**:
   Penalizes one-step excess portfolio relative \(\ell_\epsilon(b_t; x_t) = \max(0,\, b_t^\top x_t - \epsilon)\) using \(\ell_2\) passive-aggressive slack `C = pamr_c`:
   \[
   v = x_t - \bar{x}_t \mathbf{1}, \qquad \tau_t = \frac{\max(0,\, b_t^\top x_t - \epsilon)}{\|v\|_2^2 + \frac{1}{2C}}, \qquad b_{t+1} = \Pi_{\Delta^N}\!\big(b_t - \tau_t v\big)
   \]

!!! warning "Stateless Replay & Transaction-Cost Caveat"
    To preserve strict fold order-independence inside `CPCVSplitter` and `WalkForwardEngine`, `OLPSAllocator` is **stateless across `allocate()` calls**: each call replays causally from \(b_0 = \frac{1}{N}\mathbf{1}\) strictly over `prices[-lookback:]`. Also note that mean-reverting OLPS strategies (`"olmar"`, `"pamr"`) generate extreme turnover in zero-friction formulas; set `max_turnover` (which projects via Euclidean QP onto constrained simplex) when testing under `FlatBpsCostModel` or `AlmgrenChrissCostModel`.

---

## 3. Exact Empirical & Drawdown-Constrained Kelly (`FractionalKellyAllocator`)

*Reference: [Kelly (1956); MacLean, Thorp & Ziemba (2011); Chekhlov, Uryasev & Zabarankin (2005)](../references/papers.md#kelly-cdar).*

Whereas Markowitz optimizes single-period arithmetic return-variance utility, **ergodic compounding** is governed by expected logarithmic wealth growth over realized sample returns \(R \in \mathbb{R}^{T \times N}\) and daily risk-free rate \(r_{f,t}\):

\[
g(w) = \frac{1}{T}\sum_{t=1}^T \log\Big(1 + R_t^\top w + (1 - \mathbf{1}^\top w) r_{f,t}\Big) - \lambda_{\ell_2}\|w\|_2^2
\]

To see the link with Markowitz, expand \(\log(1 + R_p) \approx R_p - \frac{1}{2}R_p^2\): quadratic growth penalizes variance with exact effective risk aversion \(\gamma_{\text{Kelly}} = 1\) (while exact `log` also penalizes negative skewness and extreme left tail losses infinitely as \(1 + R_p \to 0^+\)).

### Exact Exponential-Cone Formulation & Solvency Guard

Because \(x \mapsto \log x\) is concave, `FractionalKellyAllocator` solves the **exact non-approximated convex problem** using exponential cones \(\mathcal{K}_{\exp} = \{(x_1, x_2, x_3) : x_2 > 0,\, x_2 \exp(x_1/x_2) \le x_3\}\) (via `CLARABEL` / `SCS`) subject to the explicit solvency floor \(s_{\min} = \text{solvency\_floor} > 0\):

\[
\begin{aligned}
\max_{w \in \mathcal{C}} \quad & \frac{1}{T}\sum_{t=1}^T \log\big(1 + R_t^\top w + (1 - \mathbf{1}^\top w) r_{f,t}\big) - \lambda_{\ell_2}\|w\|_2^2 \\
\text{s.t.} \quad & 1 + R_t^\top w + (1 - \mathbf{1}^\top w) r_{f,t} \ge s_{\min} \quad \forall t = 1, \dots, T
\end{aligned}
\]

### Chekhlov–Uryasev Path Drawdown & CDaR Linearization

Pure Kelly growth permits terrifying multi-decade drawdowns (30–60% peak-to-trough swings even under optimal bets). Introducing cumulative uncompounded portfolio return \(y_t = \sum_{s=1}^t R_{p,s}\) and running high-water-mark auxiliaries \(u_1, \dots, u_T \in \mathbb{R}\), every linear constraint holds simultaneously:

\[
u_1 \ge y_1, \quad u_1 \ge 0, \qquad u_t \ge u_{t-1}, \quad u_t \ge y_t \quad (t = 2, \dots, T), \qquad d_t = u_t - y_t
\]

Minimizing \(u_t\) (or capping \(d_t = u_t - y_t\)) turns non-convex pathwise drawdown into exact linear inequalities:

- **Hard Max Drawdown (`max_drawdown`)**: \(u_t - y_t \le D_{\max}\) for all \(t = 1, \dots, T\).
- **Conditional Drawdown-at-Risk (`max_cdar`, `cdar_alpha` \(\alpha \in (0, 1)\))**: following Chekhlov, Uryasev & Zabarankin (2005), introduce threshold \(\zeta \in \mathbb{R}\) and tail excesses \(z_t \ge 0\):
  \[
  \zeta + \frac{1}{(1 - \alpha)T}\sum_{t=1}^T z_t \le \bar{D}, \qquad z_t \ge d_t - \zeta, \quad z_t \ge 0 \quad \forall t
  \]

### Fractional Kelly Scaling & Numerical Illustration

Full Kelly (\(f_K = 1\)) sits on the razor's edge: any upward estimation error in \(\hat{\mu}\) pushes the portfolio past the zero-growth point \(w > 2 w_{\text{Kelly}}\). Under Gaussian excess return \(\mu\) and variance \(\sigma^2\), scaling full Kelly weights by **fractional Kelly** \(w_{\text{out}} = f_K w^*\) (`kelly_fraction = 0.5`, investing \(1 - \mathbf{1}^\top w_{\text{out}}\) in cash/risk-free or blending toward \(1/N\) when `fully_invested=True`) scales mean, variance, and quadratic log-growth as:

\[
g(f_K w^*) \approx f_K g_{\max} \cdot (2 - f_K) \quad \text{with variance } f_K^2 \sigma_*^2
\]

Thus **Half-Kelly (\(f_K = 0.5\))** captures **\(75\%\) of the maximum possible compound growth rate** (\(0.5 \times 1.5 = 0.75\)) while cutting portfolio **variance by \(75\%\)** (volatility halved) and sharply suppressing drawdown duration!

---

## 4. Convex Signature Trading (`SignaturePortfolioAllocator`)

*Reference: [Lyons (1998); Hoff (2014); Futter, Horvath & Wiese (2023)](../references/papers.md#signature-trading-2023).*

Deep sequence models attempt to map rolling price paths \(X_{t-W:t}\) into weights through non-convex neural weights that require heavy training and suffer optimization instability across folds. **Signature Trading** replaces neural feature extractors with the canonical mathematical basis of continuous paths—**iterated path integrals**—which turns general non-linear, path-dependent trading strategies into an **exact closed-form Ridge Quadratic Program**.

### Truncated Path Signatures & Exact Piecewise-Linear Chen Update

Given a piecewise-linear path \(X : [0, W] \to \mathbb{R}^D\) formed from relative increments \(\Delta X_s = X_{s+1} - X_s \in \mathbb{R}^D\) (shifted to start at \(X_0 = 0\)), its **truncated signature up to depth \(M\)** collects all iterated Stieltjes integrals:

\[
S^k(X)^{i_1 \dots i_k} = \int_{0 < u_1 < \dots < u_k < W} dX_{u_1}^{i_1} \cdots dX_{u_k}^{i_k}, \qquad S^{\le M}(X) = \Big(1,\; S^1(X),\; S^2(X),\; \dots,\; S^M(X)\Big) \in \mathbb{R}^{d_{\text{sig}}}
\]

with total dimension `signature_dimension(D, depth)`:

\[
d_{\text{sig}}(D, M) = \sum_{k=0}^M D^k = 1 + D + D^2 \quad (M=2), \qquad + D^3 \quad (M=3)
\]

On each linear segment \([s, s+1]\) with midpoint \(X_{\text{mid}, s} = \frac{1}{2}(X_s + X_{s+1})\), **Chen's multiplicative identity** gives exact closed-form summation implemented in `compute_truncated_signature`:

\[
S^1(X) = X_W - X_0, \qquad S^2(X) = \sum_{s=0}^{W-2} X_{\text{mid}, s}\, \Delta X_s^\top \in \mathbb{R}^{D \times D}
\]

and for \(M = 3\), incrementing running level-2 matrix \(S^2_s\) by exact segment simplex integrals:

\[
S^3_{s+1} = S^3_s + S^2_s \otimes \Delta X_s + \frac{1}{2}\, X_s \otimes \Delta X_s^{\otimes 2} + \frac{1}{6}\, \Delta X_s^{\otimes 3} \in \mathbb{R}^{D \times D \times D}
\]

### Why Hoff Lead-Lag Augmentation Matters (`augment_lead_lag`)

The antisymmetric part of level-2 signatures (Lévy area) measures signed area between two coordinates:

\[
A^{ij} = \frac{1}{2}\big(S^{2,ij} - S^{2,ji}\big)
\]

On a 1D price path alone, \(S^2 = \frac{1}{2}(S^1)^2\) collapses strictly to the endpoint return, erasing realized volatility! Passing `(W, C)` through Hoff's **lead-lag transform** (`augment_lead_lag`) maps \((W, C) \mapsto (2W - 1, 2C)\) by staggering the lead coordinate \(X^{\text{lead}}\) one half-step ahead of the lag coordinate \(X^{\text{lag}}\):

\[
(X^{\text{lead}}_{2k}, X^{\text{lag}}_{2k}) = (X_k, X_k), \qquad (X^{\text{lead}}_{2k+1}, X^{\text{lag}}_{2k+1}) = (X_{k+1}, X_k)
\]

Then the Lévy area between \(X^{\text{lead}, i}\) and \(X^{\text{lag}, j}\) recovers **exact realized quadratic variation / cross-covariance** directly inside \(S^2(\hat{X})\):

\[
S^{2}(\hat{X})^{\text{lead } i, \text{lag } j} - S^{2}(\hat{X})^{\text{lag } j, \text{lead } i} = \sum_{s=0}^{W-2} \Delta X_s^i \Delta X_s^j
\]

Thus linear functionals of \(S^{\le 2}(\hat{X})\) naturally encode momentum (\(S^1\)), realized variance & cross-asset covariance (\(S^2\) lead-lag), and regime-dependent convexity/skewness (\(S^3\)).

### Linearization of Non-Linear Policies into a Closed-Form Ridge QP

Let \(\Phi_{i, t} = S^{\le M}(\hat{X}^{(i)})_{t-W, t} \in \mathbb{R}^d\) denote asset \(i\)'s normalized path signature feature vector entering decision bar \(t\), and parameterize a **non-linear path-dependent allocation rule** linearly in signature space:

\[
w_{i, t}(\ell) = \langle \ell_i,\, \Phi_{i, t} \rangle
\]

Even though \(w_{i, t}\) is a highly non-linear function of the underlying price path, the one-step realized portfolio return is **exact bilinear / linear in \(\ell\)**:

\[
\text{PnL}_{t+1}(\ell) = \sum_{i=1}^N w_{i, t}(\ell)\, r_{i, t+1} = \sum_{i=1}^N \big\langle \ell_i,\, r_{i, t+1} \Phi_{i, t} \big\rangle = \ell^\top \psi_{t+1}
\]

where \(\psi_{t+1} = \operatorname{vec}\big(r_{i, t+1}\Phi_{i, t}\big)_{i=1}^N \in \mathbb{R}^{P}\) is the realized **signature-PnL vector** (`joint` mode fits shared \(\psi_{t+1}\), while `per_asset` fits asset-specific or pooled \(\ell\)). Maximizing mean-variance utility in signature-PnL space over sample \(\{\psi_{t+1}\}_{t=1}^T\) reduces to a single ridge-regularized linear system:

\[
\max_{\ell} \; \mu_{\text{sig}}^\top \ell - \frac{\gamma}{2}\,\ell^\top \Sigma_{\text{sig}} \ell - \frac{\gamma \lambda_{\text{ridge}}}{2}\|\ell\|_2^2 \quad \Longrightarrow \quad \ell^* = \frac{1}{\gamma}\left(\Sigma_{\text{sig}} + \lambda_{\text{ridge}} I\right)^{-1} \mu_{\text{sig}}
\]

### Scaling Modes & Dimensionality (`SignatureMode`)

| Mode | Base Channels \(C\) | With Lead-Lag (\(2C\)) | Depth-2 Dim \(d_{\text{sig}}\) | Depth-3 Dim \(d_{\text{sig}}\) | Scaling in \(N\) |
|---|---|---|---|---|---|
| `"per_asset"` (default) | 3 `(time, log_px, mkt_idx)` | \(D = 6\) | \(1 + 6 + 36 = 43\) | \(43 + 216 = 259\) | \(O(N)\) |
| `"factor"` | \(K = \text{n\_factors}\) PCA factors (+time) | \(D = 2(K+1)\) | \(1 + D + D^2\) (e.g., \(73\) for \(K=3\)) | Guarded by `max_signature_dim` | Independent of \(N\) |
| `"joint"` | \(N\) assets (+time) | \(D = 2(N+1)\) | \(1 + D + D^2\) (e.g., \(553\) for \(N=10\)) | Enforced \(\le\) `max_signature_dim` | \(O(N^4)\) at \(M=2\) |

---

## 5. Multi-Speed Dynamic Aim Portfolio (`GarleanuPedersenAllocator`)

*Reference: [Gârleanu & Pedersen (2013)](../references/papers.md#garleanu-pedersen-2013).*

Most allocators treat every rebalance independently, causing two costly pathologies when mixing signals of varying decay speeds (e.g., 5-day microstructure OFI, 21-day earnings drift, 63-day value momentum): they **over-trade** fast signals whose alpha disappears while market impact is still amortized, and **under-weight** slow persistent signals whose multi-month cumulative alpha far exceeds one-day impact.

### Multi-Speed Linear-Quadratic Control Problem

Let \(\Delta t = \text{rebalance\_dt\_days}\). PyAlloq models \(K\) signals \(f_{k,t} \in \mathbb{R}^N\) with daily AR(1) persistence \(\phi_k^{\text{daily}} = \exp(-\ln 2 / h_k)\) (either from `half_lives_days` or causal in-window pooled AR(1) estimation), yielding step persistence \(\phi_k = (\phi_k^{\text{daily}})^{\Delta t} \in (0, 1)\) and purged ridge return contributions \(\alpha_{k,t} = B_k f_{k,t} \in \mathbb{R}^N\):

\[
\alpha_{k, t+1} = \phi_k \alpha_{k, t} + \varepsilon_{k, t+1}, \qquad \mathbb{E}_t[\alpha_{k, t+s}] = \phi_k^s \alpha_{k, t}
\]

Under step covariance \(\Sigma_{\Delta t} = \frac{\Delta t}{252}\Sigma_{\text{ann}}\), risk matrix \(Q = \gamma \Sigma_{\Delta t} \in \mathbb{S}_{++}^{N \times N}\), and diagonal quadratic market impact \(\Lambda = \operatorname{diag}(\lambda_{\text{imp}} \cdot \operatorname{diag}(\Sigma_{\Delta t}) \cdot m^{\text{Amihud}}) \in \mathbb{S}_{++}^{N \times N}\), the infinite-horizon discounted dynamic trading problem is:

\[
V(w_{t-1}, \alpha_t) = \max_{\{w_s\}_{s \ge t}} \; \mathbb{E}_t \sum_{s=t}^\infty \rho^{s-t}\left[ w_s^\top \sum_{k=1}^K \alpha_{k, s} - \frac{1}{2} w_s^\top Q w_s - \frac{1}{2}(w_s - w_{s-1})^\top \Lambda (w_s - w_{s-1}) \right]
\]

### Step-by-Step Bellman-to-DARE Derivation

Conjecture a quadratic value function \(V(w_{t-1}, \alpha_t) = -\frac{1}{2} w_{t-1}^\top A_{xx} w_{t-1} + w_{t-1}^\top \sum_k A_{x,k}\alpha_{k,t} + \dots\) (ignoring terms independent of \(w_t\)). Substituting the Bellman equation:

\[
\max_{w_t} \; \left\{ w_t^\top \sum_k \alpha_{k,t} - \frac{1}{2} w_t^\top Q w_t - \frac{1}{2}(w_t - w_{t-1})^\top \Lambda (w_t - w_{t-1}) + \rho\left( -\frac{1}{2} w_t^\top A_{xx} w_t + w_t^\top \sum_k \phi_k A_{x,k}\alpha_{k,t} \right) \right\}
\]

1. **First-Order Optimality Condition in \(w_t\)**:
   Setting \(\nabla_{w_t} \{\cdots\} = 0\) and letting \(\tilde{P} \triangleq \Lambda - A_{xx} = Q + \rho A_{xx}\) (the steady-state Riccati curvature):
   \[
   \big(Q + \rho A_{xx} + \Lambda\big) w_t = \Lambda w_{t-1} + \sum_{k=1}^K \big(\alpha_{k,t} + \rho\phi_k A_{x,k}\alpha_{k,t}\big)
   \]
2. **Envelope Theorem Matching for \(A_{xx}\) (Discrete Algebraic Riccati Equation)**:
   By the envelope theorem, differentiating \(V\) at the optimum gives \(\nabla_{w_{t-1}} V = \Lambda (w_t - w_{t-1})\). Substituting \(w_t = (\tilde{P} + \Lambda)^{-1}\Lambda w_{t-1} + \dots\) and identifying quadratic curvature in \(w_{t-1}\):
   \[
   A_{xx} = \Lambda - \Lambda (\tilde{P} + \Lambda)^{-1} \Lambda = \tilde{P}(\tilde{P} + \Lambda)^{-1}\Lambda
   \]
   Since \(\tilde{P} = Q + \rho A_{xx}\), this is **precisely the standard Discrete Algebraic Riccati Equation** (`scipy.linalg.solve_discrete_are`) with \(A = \sqrt{\rho} I\), \(B = I\), \(Q_{\text{DARE}} = Q\), \(R_{\text{DARE}} = \Lambda\):
   \[
   \tilde{P} = \rho \tilde{P} - \rho \tilde{P}(\tilde{P} + \Lambda)^{-1}\tilde{P} + Q = \operatorname{DARE}\big(\sqrt{\rho}\, I,\; I,\; \gamma \Sigma_{\Delta t},\; \Lambda\big)
   \]
3. **Closed-Form Trading Rate \(M\) & Multi-Speed Aim Portfolio**:
   Define the **trading speed matrix** \(M = (\tilde{P} + \Lambda)^{-1} \tilde{P} = I - (\tilde{P} + \Lambda)^{-1}\Lambda\). Matching linear terms in \(\alpha_{k,t}\) gives the fixed-point equation \(A_{x,k} = \rho \phi_k (I - M)^\top A_{x,k} + (I - M)^\top\), solved explicitly for each signal speed \(k\) (written directly in vector form \(\tilde{a}_{x,k} = A_{x,k}\alpha_{k,t}\)):
   \[
   \tilde{a}_{x,k} = \Big(I - \rho\phi_k (I - M)^\top\Big)^{-1}(I - M)^\top \alpha_{k,t}
   \]
   Combining terms yields **Gârleanu & Pedersen's Theorem 1**:
   \[
   w_t = (I - M)\, w_{t-1} + M\, \text{aim}_t, \qquad \text{aim}_t = \tilde{P}^{-1} \sum_{k=1}^K \big(\alpha_{k,t} + \rho\phi_k \tilde{a}_{x,k}\big)
   \]

### Worked Scalar Illustration: Fast vs. Slow Alpha Attenuation

Consider a single asset (\(N=1\)) rebalanced daily (\(\Delta t = 1\)) with \(\sigma_{\Delta t}^2 = 0.04/252 = 1.587\times 10^{-4}\), \(\gamma = 2.0\) (\(Q = 3.175\times 10^{-4}\)), impact \(\lambda_{\text{imp}} = 20\) (\(\Lambda = 3.175\times 10^{-3}\)), and \(\rho = 0.99\):

- Solving the scalar Riccati equation \(\tilde{P} = 0.99\tilde{P} - 0.99\frac{\tilde{P}^2}{\tilde{P}+\Lambda} + Q\) gives \(\tilde{P} = 1.179\times 10^{-3}\) and daily trading speed \(M = \frac{\tilde{P}}{\tilde{P}+\Lambda} = 0.2708\) (trade **\(27.1\%\)** of the gap toward \(\text{aim}_t\) each day, so \(1-M = 0.7292\)).
- Compare two signals emitting the **same** 1-day expected alpha \(\alpha_k = 0.0004\) (\(\approx 10\%\) annualized):
  - **Fast 5-day signal** (\(\phi_{\text{fast}} = 2^{-1/5} = 0.8706\)):
    \(\text{aim}_{\text{fast}} = \frac{\alpha}{Q} \cdot \text{weight} \implies \frac{1}{\tilde{P}}\left(1 + \frac{0.99 \times 0.8706 \times 0.7292}{1 - 0.99 \times 0.8706 \times 0.7292}\right)\alpha = 2{,}282 \cdot \alpha = 0.913\), whereas the **frictionless Markowitz target** is \(\alpha / Q = 1.260\) (attenuated by **\(27.5\%\)** because the alpha decays too quickly!).
  - **Slow 63-day signal** (\(\phi_{\text{slow}} = 2^{-1/63} = 0.9891\)):
    \(\text{aim}_{\text{slow}} = \frac{1}{\tilde{P}}\left(1 + \frac{0.99 \times 0.9891 \times 0.7292}{1 - 0.99 \times 0.9891 \times 0.7292}\right)\alpha = 2{,}965 \cdot \alpha = 1.186\) (captures **\(94.1\%\)** of the frictionless Markowitz weight).

---

## 6. Regime-Invariant Feature Governance & Optimization (`IRMRegularizedAllocator`)

*Reference: [Arjovsky et al. (2019); Sagawa et al. (2020); Krueger et al. (2021)](../references/papers.md#irm-groupdro).*

Standard pooled optimization weights every historical day equally, rewarding assets or features that happened to perform brilliantly during a dominant multi-year bull market while failing catastrophically in stagflationary or crisis regimes. PyAlloq enforces **cross-environment invariance** at both the feature stage and the portfolio optimization stage by partitioning training data into distinct environments \(e \in \{1, \dots, E\}\) (via discrete states or quantiles of `regime_feature_key`, or chronological regimes).

### 6a. Invariant Feature Governance (`RegimeInvariantFeatureSelector`)

Inside each training fold (strictly respecting `purge_gap`):
1. Optional **Confounder Residualization**: For each cross-sectional date \(t\), residualize candidate feature \(X_{t, :, j}\) against nuisance confounders \(Z_t\) (e.g., market beta or realized vol) via cross-sectional OLS:
   \[
   X_{t, :, j}^{\perp} = \big(I - \tilde{Z}_t (\tilde{Z}_t^\top \tilde{Z}_t)^{-1}\tilde{Z}_t^\top\big) X_{t, :, j}
   \]
2. **Environment-Wise Rank-IC Stability**: Compute Spearman Rank-IC \(\text{IC}_{j, e}\) against purged \(H\)-day forward returns inside each environment \(e = 1, \dots, E\), and select top features maximizing:
   \[
   \text{Score}_j = \big|\mathbb{E}_e[\text{IC}_{j,e}]\big| - \lambda_{\text{inv}}\,\operatorname{Std}_e\big(\text{IC}_{j,e}\big)
   \]
   (with optional `require_consistent_sign=True` discarding features whose mean IC flips sign across environments).

### 6b. Environment-Invariant Optimization (`IRMRegularizedAllocator`)

Given environment return matrices \(R^{(e)} \in \mathbb{R}^{T_e \times N}\) and per-environment loss \(\mathcal{L}_e(w)\) chosen from `loss_type in {"mean_variance", "cvar", "linear"}`:

- `"linear"`: \(\mathcal{L}_e(w) = -252\,\bar{R}^{(e)\top} w\)
- `"mean_variance"`: \(\mathcal{L}_e(w) = \frac{\gamma}{2}(252\, w^\top \hat{\Sigma}_e w) - 252\,\bar{R}^{(e)\top} w\)
- `"cvar"`: \(\mathcal{L}_e(w) = \text{CVaR}_\beta\big(-252\, R^{(e)} w\big)\)

PyAlloq solves one of two environment-invariant objectives:

1. **Group Distributionally Robust Optimization (`penalty="group_dro"`)**:
   \[
   \min_{w \in \mathcal{C},\; t \in \mathbb{R}} \; t + \lambda_{\ell_2}\|w\|_2^2 \qquad \text{s.t.} \qquad \mathcal{L}_e(w) \le t \quad \forall e \in \{1, \dots, E\}
   \]
   **Exact Convexity & Dual Interpretation**: Because the pointwise maximum of convex functions is convex and every \(\mathcal{L}_e(w)\) (`linear`, `mean_variance`, Rockafellar–Uryasev `cvar`) is DCP-convex, Group DRO solves globally to machine precision via CVXPY (`CLARABEL`/`SCS`). By minimax duality, \(\min_w \max_{q \in \Delta^E} \sum_e q_e \mathcal{L}_e(w)\) optimizes against the adversarial mixture over market regimes.

2. **Risk Extrapolation (`penalty="vrex"`, Krueger et al. 2021)**:
   \[
   \min_{w \in \mathcal{C}} \; \frac{1}{E}\sum_{e=1}^E \mathcal{L}_e(w) + \frac{\lambda_{\text{inv}}}{E}\sum_{e=1}^E \big(\mathcal{L}_e(w) - \bar{\mathcal{L}}(w)\big)^2 + \lambda_{\ell_2}\|w\|_2^2
   \]
   Equalizes risk across environments rather than focusing solely on the single worst environment.

!!! warning "Convexity Regimes in V-REx"
    When `loss_type="linear"`, \(\mathcal{L}_e(w)\) is affine in \(w\), so \(\operatorname{Var}_e(\mathcal{L}_e(w)) = \frac{1}{E}\sum_e (\bar{R}^{(e)} - \bar{R})^\top w \cdot (\dots)\) is an **exact convex Quadratic Program** solved globally in CVXPY. When `loss_type in ("mean_variance", "cvar")`, \(\operatorname{Var}_e(\mathcal{L}_e(w))\) is quartic / piecewise-quadratic and non-convex; PyAlloq solves it smoothly via bounded `SLSQP` + feasible constraint projection. Use `penalty="group_dro"` whenever strict global convex optimality is required under `"mean_variance"` or `"cvar"`.

---

## Further Reading

- **[Institutional & Orthogonal Paradigms Guide](../user-guide/institutional-and-orthogonal.md)** — runnable recipes for every allocator above.
- **[Optimizers API Reference](../api/optimizers.md)** & **[Features API Reference](../api/features.md)** — full parameter tables and docstrings.
- **[Academic Papers & References](../references/papers.md#fernholz-spt-2002)** — original proofs and empirical benchmarks.
