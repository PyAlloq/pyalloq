# Notation & Symbol Glossary

This glossary standardizes mathematical notation across all PyAlloq documentation pages so that every symbol has a consistent meaning and dimension.

---

## Dimensions & Indices

| Symbol | Meaning |
|--------|---------|
| \(N\) | Number of assets in the investment universe (or \(N_{\text{active}}\) for active tradable assets in ragged universes) |
| \(T\) | Number of historical time periods (or simulation horizon steps) |
| \(M\) | Number of Monte Carlo scenario paths in `ScenarioMarketData` |
| \(H\) | Multi-period planning or forecast horizon (steps) |
| \(L\) | Lookback window length for rolling estimators, datasets, and neural sequence encoders |
| \(F\) | Number of input feature channels per asset in `MarketDataset` (`X` has shape \((L, N, F)\)) |
| \(K\) | Number of clusters, regimes, views, factors, or child strategies in an ensemble |
| \(m\) | Number of inducing points in `ISAB` (`SetTransformerBackbone`) or scenario index \(m \in \{1, \dots, M\}\) |
| \(A\) | Annualization factor (`DataFrequency`: \(252\) daily, \(52\) weekly, \(12\) monthly, \(365\) crypto) |

---

## Returns, Prices & Risk Parameters

| Symbol | Dimension | Meaning |
|--------|-----------|---------|
| \(P_t\) | \(\mathbb{R}_{++}^N\) | Asset price vector at time \(t\) |
| \(r_t\) | \(\mathbb{R}^N\) | Simple asset return vector over \((t-1, t]\) |
| \(\mu, \, \hat{\mu}\) | \(\mathbb{R}^N\) | True / estimated annualized expected return vector |
| \(\Sigma, \, \hat{\Sigma}\) | \(\mathbb{S}_{++}^{N \times N}\) | True / estimated annualized positive-definite covariance matrix |
| \(C, \, \Gamma\) | \([-1, 1]^{N \times N}\) | Correlation matrix (\(C_{ij} = \Sigma_{ij} / (\sigma_i \sigma_j)\)) |
| \(\sigma_i\) | \(\mathbb{R}_+\) | Individual asset volatility (\(\sqrt{\Sigma_{ii}}\)) |
| \(\sigma_p\) | \(\mathbb{R}_+\) | Portfolio volatility (\(\sqrt{w^\top \Sigma w}\)) |
| \(r_f\) | \(\mathbb{R}\) | Risk-free rate |
| \(\gamma, \, \lambda\) | \(\mathbb{R}_+\) | Risk-aversion parameter (context-specific; \(\lambda\) also denotes eigenvalues, jump penalties, or Lagrange multipliers) |

---

## Portfolio Weights & Execution

| Symbol | Dimension | Meaning |
|--------|-----------|---------|
| \(\Delta^N\) | \(\subset \mathbb{R}^N\) | Standard probability simplex \(\{w \in \mathbb{R}^N : w \ge 0, \, \mathbf{1}^\top w = 1\}\) |
| \(w_t\) | \(\mathbb{R}^N\) | Post-trade target portfolio weight vector at time \(t\) |
| \(w_{t^-}\) | \(\mathbb{R}^N\) | Pre-trade drifted portfolio weight vector entering rebalance date \(t\) |
| \(z_t = \Delta w_t\) | \(\mathbb{R}^N\) | Trade vector \(w_t - w_{t^-}\) |
| \(\phi_{\text{trade}}(z_t)\) | \(\mathbb{R}_+\) | Realized transaction cost / market impact drag |
| \(r_{p,t}^{\text{net}}\) | \(\mathbb{R}\) | Net portfolio return after transaction costs: \((1 - \phi_{\text{trade}}(z_t))(1 + w_t^\top r_t) - 1\) |
| \(\alpha_t\) | \(\Delta^K\) | Meta-portfolio weights over \(K\) child allocators in `EnsembleAllocator` / `MetaPortfolioEnv` |

---

## Graph, Spectral & Regime Symbols

| Symbol | Meaning |
|--------|---------|
| \(W\) | Non-negative symmetric graph adjacency matrix |
| \(D\) | Diagonal degree matrix \(D_{ii} = \sum_j W_{ij}\) (or diagonal volatility matrix \(D_\sigma = \operatorname{diag}(\sigma)\)) |
| \(\mathcal{L}\) | Normalized Graph Laplacian \(\mathcal{L} = I - D^{-1/2} W D^{-1/2}\) |
| \(\lambda_2, \, v_2\) | Fiedler algebraic connectivity (second smallest eigenvalue of \(\mathcal{L}\)) and Fiedler eigenvector |
| \(G, \, \rho(G)\) | Hawkes excitation branching matrix and its spectral radius \(\max_i |\lambda_i(G)|\) |
| \(p_t\) | Regime belief / probability vector \(p_t \in \Delta^K\) |
| \(W_2\) | Bures-Wasserstein 2-distance between fast and slow Gaussian market baths |
| \(\mathcal{S}_{\text{vN}}(\Sigma)\) | Normalized Von Neumann covariance entropy \(-\frac{1}{\ln N} \sum_i p_i \ln p_i\) |

---

## Bitemporal Exogenous & Microstructure Symbols

| Symbol | Domain / Shape | Meaning |
|--------|----------------|---------|
| \(t_{\text{obs}}, \, t_{\text{rel}}\) | Timestamp | Observation period end date and public availability / release timestamp |
| \(\Delta_{\text{lag}}, \, t_{\text{dec}}\) | Duration, Timestamp | Statutory availability lag (`availability_lag_minutes`) and causal decision cutoff |
| \(\text{age}_t, \, \Delta v_{\text{rev}}\) | \(\mathbb{R}_+, \, \mathbb{R}\) | Feature staleness \((t_{\text{dec}} - t_{\text{rel}}) / 1\,\text{day}\) and vintage revision delta |
| \(\text{OFI}_t, \, \text{BI}_t\) | \([-1, 1]^N\) | Daily normalized Cont–Kukanov–Stoikov Order Flow Imbalance and top-of-book imbalance |
| \(\text{VPIN}_t, \, V_b\) | \([0, 1]^N, \, \mathbb{R}_{++}\) | Volume-Synchronized Probability of Informed Trading and volume-clock bucket size |
| \(\text{SV}_t, \, \text{ATS}_t\) | \([0, 1]^N\) | Off-exchange FINRA Reg SHO short-volume ratio and ATS dark-pool share |

---

## Orthogonal Paradigm Symbols

| Symbol | Dimension / Domain | Meaning |
|--------|--------------------|---------|
| \(\mu_i(t)\) | \(\Delta^N\) | Point-in-time market capitalization weight \(C_i(t) / \sum_j C_j(t)\) in SPT |
| \(G(\mu), \, D_p(\mu), \, S(\mu)\) | \(\mathbb{R}_{++}, \, \mathbb{R}_+\) | Generating function, diversity function \((\sum \mu_i^p)^{1/p}\), and Shannon entropy \(-\sum \mu_i \ln \mu_i\) |
| \(\gamma^*_w(t), \, \Theta_t\) | \(\mathbb{R}_+, \, \mathbb{R}\) | Portfolio excess growth rate \(\frac{1}{2}(\sum_i w_i \sigma_i^2 - w^\top \Sigma w)\) and cumulative drift process |
| \(x_t\) | \(\mathbb{R}_{++}^N\) | Vector of gross price relatives \(P_t \oslash P_{t-1}\) in OLPS |
| \(\Pi_{\Delta^N}^{A_t}(q)\) | \(\Delta^N\) | Generalized Mahalanobis projection onto \(\Delta^N\) in Online Newton Step |
| \(f_K, \, D_t, \, \text{CDaR}_\alpha\) | \((0, 2], \, [0, 1]\) | Kelly scaling fraction, path drawdown, and \(\alpha\)-Conditional Drawdown-at-Risk |
| \(\hat{X}, \, S^{\le M}(\hat{X})_{t-W,t}\) | \(\mathbb{R}^{(2W-1)\times 2C}, \, \mathbb{R}^{d_{\text{sig}}}\) | Hoff lead-lag augmented trajectory and truncated Chen path signature up to depth \(M\) |
| \(\ell_i, \, \Sigma_{\text{sig}}, \, \mu_{\text{sig}}\) | \(\mathbb{R}^{d_{\text{sig}}}\) | Linear signature trading functional and signature-PnL covariance / mean |
| \(\rho, \, \phi_k^{\text{daily}}, \, \phi_k\) | \((0, 1)\) | Infinite-horizon discount factor, daily AR(1) factor persistence, and step persistence \((\phi_k^{\text{daily}})^{\Delta t}\) |
| \(\Lambda, \, \tilde{P}, \, M, \, \text{aim}_t\) | \(\mathbb{S}_{++}^{N\times N}, \, \mathbb{R}^N\) | Quadratic impact matrix, DARE Riccati solution, trading-speed matrix, and Gârleanu–Pedersen aim portfolio |
| \(e \in \{1,\dots,E\}, \, \mathcal{L}_e(w), \, \lambda_{\text{inv}}\) | Discrete, \(\mathbb{R}, \, \mathbb{R}_+\) | Macro environment index, per-environment loss, and IRM / V-REx variance penalty |

---

## Institutional Mandate Symbols (MIQP, Financing, Tax & FX)

| Symbol | Dimension / Domain | Meaning |
|--------|--------------------|---------|
| \(z_i, z_i^+, z_i^- \in \{0,1\}\) | \(\{0, 1\}^N\) | Binary active-holding indicators (general / split long–short) |
| \(t_i^+, t_i^- \in \{0, 1\}\) | \(\{0, 1\}^N\) | Binary buy/sell trade indicators for deadband (`min_trade`) and `max_trades` |
| \(w_{\min}, \, \delta, \, K_{\min}, K_{\max}, T_{\max}\) | \(\mathbb{R}_+, \, \mathbb{N}\) | Buy-in threshold, minimum trade deadband, cardinality bounds, and trade-count cap |
| \(\eta, \, \theta^{(t)}\) | \(\mathbb{R}\) | Outer-Approximation epigraph variable and Dinkelbach fractional Sharpe iterate |
| \(b_i, \, h_{\text{rebate}}, \, \phi_{\text{rebate}}, \, s_{\text{margin}}\) | \(\mathbb{R}_+^N, \, \mathbb{R}_+\) | Annualized asset short-borrow rates, rebate haircut, proceeds fraction, and margin spread |
| \(L_t, \, L_{\max}, \, L_{\text{target}}\) | \(\mathbb{R}_+\) | Realized gross leverage \(\|w\|_1\), maintenance cap, and forced deleveraging target |
| \(W, \, c_k, \, m_k, \, E_H, \, h_H\) | \(\mathbb{R}^{K \times N}, \, \mathbb{R}^{|H|}\) | Pod allocation matrix, cosine crowding score, throttle, ETF hedge map, and hedge trades |
| \(\ell \in \mathcal{L}_i, \, B_{i,\ell}, \, g_{i,\ell}, \, \tau_{i,\ell}, \, G_{\max}\) | Lot-indexed | Open tax lot, cost basis, embedded gain fraction \((P_i - B_{i,\ell})/P_i\), unit tax cost, and gain budget |
| \(c_a, \, X_{a,i}, \, M^{\text{AT}}_{a,i}\) | \(\Delta^A, \, \mathbb{R}^{A \times N}\) | Account wealth share, household allocation matrix, and after-tax return matrix |
| \(C, \, h, \, e, \, \text{carry}, \, \Sigma_{\text{joint}}\) | \(\{0,1\}^{M\times N}, \, \mathbb{R}^M\) | Currency membership matrix, FX forward hedges, net exposure \(Cw-h\), CIP carry, and joint \((N+M)\) covariance |

---

## Operators & Conventions

- \(\mathbf{1}\): all-ones column vector of conformal dimension.
- \(\circ\) or \(\odot\): elementwise (Hadamard) product; \(\oslash\): elementwise division.
- \([x]_+ = \max(x, 0)\): positive part.
- \(\|x\|_1, \|x\|_2, \|x\|_\infty, \|A\|_F\): \(\ell_1\), Euclidean \(\ell_2\), infinity, and Frobenius norms.
- \(\operatorname{Tr}(\cdot)\), \(\operatorname{diag}(\cdot)\): matrix trace and diagonal operator.
- \(\Pi_{\mathcal{C}}(\cdot)\): Euclidean projection onto convex set \(\mathcal{C}\).
