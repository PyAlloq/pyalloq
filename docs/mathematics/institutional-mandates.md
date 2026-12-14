# Institutional Mandates: Combinatorial MIQP, Financing, Tax & Multi-Currency FX

Real-world institutional and wealth-management mandates violate four core simplifications of textbook Markowitz optimization: (1) portfolios must satisfy discrete cardinality, buy-in thresholds, and trade deadbands rather than holding dusty tiny positions; (2) short positions and leverage incur asset-specific borrow schedules, broker haircuts, and margin-call deleveraging; (3) multi-manager books cross offsetting trades internally before hedging common factors via liquid ETFs; and (4) taxable accounts harvest lot-level losses subject to IRS wash-sale rules, multi-account asset location, and multi-currency FX forward hedging.

This chapter formalizes the exact mathematical formulations implemented across PyAlloq's Phase 3 institutional suite.

---

## 1. Combinatorial MIQP / MILP, Outer Approximation & Dinkelbach Optimization

*Reference: [Duran & Grossmann (1986); Dinkelbach (1967); Bienstock (1996)](../references/papers.md#combinatorial-oa-dinkelbach).*

Post-hoc heuristic rounding of continuous weights breaks risk budgets, violates sector neutrality, and misses turnover limits. Given `CombinatorialConstraintSpec` over an \(N\)-asset universe with bounds \([\ell_i, u_i]\) (tightened first via `max_position` when provided), PyAlloq solves the discrete–continuous coupling **jointly** inside `MarkowitzAllocator`, `MeanCVaRAllocator`, `CDaRAllocator`, and `TaxAwareDirectIndexingAllocator`.

### Semi-Continuous Active Positions & Cardinality Encoding

1. **Long-Only Portfolios** (\(\ell_i \ge 0\)):
   With minimum active holding threshold \(w_{\min} \ge 0\) (`min_position`) and binary indicators \(z \in \{0, 1\}^N\), impose:
   \[
   \max(\ell_i, w_{\min})\, z_i \le w_i \le u_i\, z_i, \qquad K_{\min} \le \sum_{i=1}^N z_i \le K_{\max}
   \]
   Impossible activations (where \(u_i \le 0\) or \(\max(\ell_i, w_{\min}) > u_i\)) fix \(z_i = 0\) upfront to prune the branch-and-bound tree.

2. **Long–Short Portfolios**:
   Decompose \(w_i = w_i^+ - w_i^-\) with \(w_i^+, w_i^- \ge 0\) and disjoint direction binaries \(z_i^+, z_i^- \in \{0, 1\}\):
   \[
   z_i^+ + z_i^- \le 1, \qquad l_i^+ z_i^+ \le w_i^+ \le u_i^+ z_i^+, \qquad l_i^- z_i^- \le w_i^- \le u_i^- z_i^-
   \]
   where \(u_i^+ = \max(u_i, 0)\), \(l_i^+ = \max(\ell_i, 0, w_{\min})\), \(u_i^- = \max(-\ell_i, 0)\), and \(l_i^- = \max(-u_i, 0, w_{\min})\). Gross exposure and cardinality obey \(\sum_i (w_i^+ + w_i^-) \le L_{\max}\) and \(K_{\min} \le \sum_i (z_i^+ + z_i^-) \le K_{\max}\).

### Trade Deadbands & Tight Big-\(M\) Bounds (`min_trade`, `max_trades`)

Given previous weights \(w^{\text{prev}} \in \mathbb{R}^N\), decompose trades into non-negative buys and sells \(w_i - w_i^{\text{prev}} = d_i^+ - d_i^-\) controlled by trade binaries \(t_i^+, t_i^- \in \{0, 1\}\) and deadband \(\delta = \text{min\_trade} \ge 0\):

\[
t_i^+ + t_i^- \le 1, \qquad \delta\, t_i^+ \le d_i^+ \le M_i^+\, t_i^+, \qquad \delta\, t_i^- \le d_i^- \le M_i^-\, t_i^-, \qquad \sum_{i=1}^N (t_i^+ + t_i^-) \le T_{\max}
\]

Rather than choosing a loose textbook constant \(M = 100\) (which weakens LP relaxations), `_miqp_solver.py` derives **tight asset-specific big-\(M\) bounds** directly from effective position bounds \([\tilde{\ell}_i, \tilde{u}_i]\):

\[
M_i^+ = \max\big(\tilde{u}_i - w_i^{\text{prev}},\, 0\big), \qquad M_i^- = \max\big(w_i^{\text{prev}} - \tilde{\ell}_i,\, 0\big)
\]

Any asset whose maximum feasible move violates the deadband (\(M_i^\pm < \delta\)) immediately fixes \(t_i^\pm = 0\), locking \(w_i = w_i^{\text{prev}}\) with zero branching overhead.

### Duran–Grossmann Outer Approximation (`HIGHS` + `CLARABEL`)

LP-based CVaR / CDaR mandates (`MeanCVaRAllocator`, `CDaRAllocator`) are pure MILPs solved directly by `HIGHS`. For quadratic or second-order cone mandates (`MarkowitzAllocator`, `TaxAwareDirectIndexingAllocator`), if a native MIQP solver (`SCIP` via `pyalloq[mip]`, `GUROBI`, `MOSEK`) is available, PyAlloq passes the problem directly. When no native MIQP solver is installed, `_solve_outer_approximation` implements **Duran–Grossmann Outer Approximation (OA)** using only open-source `HIGHS` (Master MILP) and `CLARABEL` (Continuous NLP subproblem):

1. **Master MILP Epigraph**: Introduce continuous epigraph variables \(\eta_{\text{quad}}, \eta_{\text{soc}} \ge 0\) replacing \(\frac{1}{2}w^\top Q w\) and \(\sigma_{\text{wt}}\|L^\top w\|_2\) (with Cholesky/eigendecomposition \(L^\top L = \Sigma\)):
   \[
   \min_{w, z, t, \eta \ge 0} \; c^\top w + \eta_{\text{quad}} + \sigma_{\text{wt}}\, \eta_{\text{soc}}
   \]
2. **First-Order Supporting Hyperplane Cuts**: At every candidate point \(\bar{w}\) (initialized from the continuous relaxation at iteration \(0\), then updated from fixed-binary continuous subproblem solutions \(w^{(k)}\)), append valid global underestimators by convexity:
   \[
   \begin{aligned}
   \eta_{\text{quad}} &\ge \big(Q \bar{w}\big)^\top w - \frac{1}{2}\,\bar{w}^\top Q \bar{w} \qquad && \big(\nabla f(\bar{w}) = Q\bar{w}\big) \\
   \eta_{\text{soc}} &\ge \frac{(L L^\top \bar{w})^\top w}{\|L^\top \bar{w}\|_2} \qquad && \big(\text{subgradient when } \|L^\top \bar{w}\|_2 > 10^{-12}\big) \\
   \big(2 G \bar{w}\big)^\top w - \bar{w}^\top G \bar{w} &\le \sigma_{\max}^2 \qquad && \big(\text{for } \text{EFFICIENT\_RISK} \; w^\top G w \le \sigma_{\max}^2\big)
   \end{aligned}
   \]
3. **Integer No-Good Cut (Preventing Binary Cycling)**: Fixing binaries \(\hat{b}^{(k)} \in \{0,1\}^B\) produces an exact convex QP/SOCP subproblem yielding a global upper bound \(UB_k = \min(UB_{k-1}, J(w^{(k)}))\). To forbid the Master MILP from revisiting \(\hat{b}^{(k)}\) (especially if infeasible under nonlinear variance caps), append:
   \[
   \sum_{j : \hat{b}_j^{(k)} = 1} \big(1 - b_j\big) + \sum_{j : \hat{b}_j^{(k)} = 0} b_j \ge 1
   \]
4. **Finite Convergence**: Because the binary feasible set is finite and Master objective \(LB_k\) monotonically increases while \(UB_k\) monotonically decreases, OA terminates in finitely many iterations once \(\frac{UB_k - LB_k}{\max(1, |UB_k|)} \le \varepsilon_{\text{OA}}\).

### Dinkelbach Fractional Programming for Combinatorial `MAX_SHARPE`

Standard Cornuéjols–Tütüncü / Charnes–Cooper homogenization fails under binary cardinality and deadband constraints because scaling \(y = \kappa w\) turns fixed constants \(w_{\min}\) and \(\delta\) into bilinear terms \(w_{\min} z_i \kappa\). Instead, `_miqp_solver.py` solves combinatorial `MAX_SHARPE` via **Dinkelbach's parametric iteration** on:

\[
\max_{w \in \mathcal{C}_{\text{MI}}} \; \frac{\mathcal{N}(w)}{\mathcal{D}(w)} \triangleq \frac{(\mu - r_f)^\top w - b^\top \max(0, -w)}{\|L^\top w\|_2}
\]

At iteration \(t\), evaluate the convex parametric MI-SOCP subproblem for fixed scalar \(\theta^{(t)} \ge 0\):

\[
F\big(\theta^{(t)}\big) = \min_{w \in \mathcal{C}_{\text{MI}}} \; \theta^{(t)} \|L^\top w\|_2 - \Big((\mu - r_f)^\top w - b^\top \max(0, -w)\Big)
\]

and update \(\theta^{(t+1)} = \mathcal{N}(w^{(t)}) / \mathcal{D}(w^{(t)})\). Because \(F(\theta)\) is strictly increasing, concave, and satisfies \(F(\theta^*) = 0\) if and only if \(\theta^*\) is the global maximum Sharpe ratio over \(\mathcal{C}_{\text{MI}}\), Dinkelbach achieves **superlinear convergence** (typically 3–6 iterations).

```mermaid
flowchart TB
    INIT["Continuous Relaxation w_relax -> Initial Linear Cuts"] --> DINK["Dinkelbach Loop (if MAX_SHARPE):\nFix theta^(t), build MISOCP core"]
    DINK --> MASTER["Master MILP (HIGHS)\nMinimize epigraph + linear cuts -> LB_k, b_hat"]
    MASTER --> SUB["Fixed-Binary NLP Subproblem (CLARABEL)\nFix b = b_hat, solve exact QP/SOCP -> w^(k), UB_k"]
    SUB --> CUT["Append OA Hyperplane Cuts at w^(k)\n+ Integer No-Good Cut for b_hat"]
    CUT --> CHECK{"Gap <= oa_tol?"}
    CHECK -- No --> MASTER
    CHECK -- Yes --> UPD{"Dinkelbach |F(theta)| <= tol?"}
    UPD -- No --> DINK
    UPD -- Yes --> DONE["Return Exact Cleaned Weights"]
```

### Worked 4-Asset Cardinality Mini-Example

Suppose \(N = 4\) assets have \(\mu = (0.14, 0.12, 0.11, 0.06)\), diagonal \(\Sigma = \operatorname{diag}(0.04, 0.04, 0.04, 0.01)\), \(r_f = 0\), and mandate \(K_{\max} = 2\), buy-in \(w_{\min} = 0.20\), max weight \(u_i = 0.65\).

- **Continuous Max-Sharpe** invests across all 4 names: \(w^{\text{cont}} \approx (0.28, 0.24, 0.22, 0.26)\) (Sharpe \(= 1.13\)). Naive top-2 rounding drops assets 3 and 4 and renormalizes \((0.28, 0.24) \to (0.538, 0.462)\) (violating exact risk–return balance; realized Sharpe \(= 0.922\)).
- **Joint Combinatorial Dinkelbach MIQP** jointly selects the optimal 2-asset subset \(\{1, 4\}\) (balancing return of Asset 1 with low variance of Asset 4!) at \(w^* \approx (0.54, 0.00, 0.00, 0.46)\), achieving Sharpe \(= 1.074\) while strictly honoring \(K \le 2\) and \(w_i \ge 0.20\).

---

## 2. Prime-Broker Financing, Margin Overlays & Multi-Manager Central Book

*Reference: [Pedersen (2015); Grinold & Kahn (2000)](../references/papers.md#financing-central-book).*

### Prime-Brokerage Daily Carry Accounting (`ScheduleFinancingModel`)

For daily portfolio weights \(w \in \mathbb{R}^N\) with \(w_i^+ = \max(0, w_i)\), \(w_i^- = \max(0, -w_i)\), annualized risk-free / SOFR rate \(r_f\), asset-level short borrow rates \(b \in \mathbb{R}_+^N\) (`borrow_rates`, optionally overridden causally via `borrow_rate_feature_key`), and annualization \(D = 252\), `ScheduleFinancingModel` computes three non-negative daily cost/credit components:

1. **Short Borrow Fee**:
   \[
   \text{borrow\_cost}_t = \frac{1}{D}\sum_{i=1}^N w_i^-\, b_i
   \]
2. **Short-Sale Proceeds Rebate** (broker rebate fraction \(\phi_{\text{rebate}}\), rate \(r_{\text{rebate}} = \max(0, r_f - h_{\text{rebate}})\)):
   \[
   \text{short\_rebate}_t = \frac{\phi_{\text{rebate}}\, r_{\text{rebate}}}{D}\sum_{i=1}^N w_i^-
   \]
3. **Margin Debit Interest** (across three prime-brokerage accounting conventions):
   \[
   \text{debit}(w) =
   \begin{cases}
   \max\!\left(0,\, \sum_{i=1}^N w_i^+ - 1\right), & \text{margin\_mode} = \texttt{"gross\_long"} \text{ (segregated short proceeds)} \\
   \max\!\left(0,\, \sum_{i=1}^N w_i - 1\right), & \text{margin\_mode} = \texttt{"net\_debit"} \text{ (net-equity offset)} \\
   \max\!\left(0,\, \|w\|_1 - 1\right), & \text{margin\_mode} = \texttt{"excess\_gross"}
   \end{cases}
   \]
   \[
   \text{margin\_interest}_t = \frac{\text{debit}(w)\,\max(0, r_f + s_{\text{margin}})}{D}
   \]

Daily realized net drag subtracted inside `WalkForwardEngine` is:

\[
\text{net\_drag}_t = \text{borrow\_cost}_t + \text{margin\_interest}_t - \text{short\_rebate}_t
\]

Additionally, `MarkowitzAllocator(borrow_rates=...)` embeds \(-b^\top w^-\) (`w_neg >= -w, w_neg >= 0`) directly into ex-ante optimization so hard-to-borrow names are penalized before trades are generated.

### Dynamic Leverage Drift & Margin-Call Deleveraging (`MarginDeleveragingHook`)

When a leveraged book suffers an adverse single-period asset return vector \(r_t \in \mathbb{R}^N\) with portfolio return \(r_{p,t} = w_{t-1}^\top r_t < 0\), equity shrinks faster than gross exposure, driving realized gross leverage sharply upward:

\[
L_{t^-} = \frac{\sum_{i=1}^N \big|w_{t-1, i}(1 + r_{t, i})\big|}{1 + r_{p, t}}
\]

Whenever \(L_{t^-} > L_{\max} = 1 / m_{\text{maint}}\) (`maintenance_margin`) or NAV drawdown exceeds `max_drawdown_trigger`, `MarginDeleveragingHook` triggers proportional forced scaling \(w^{\text{adj}} = \frac{L_{\text{target}}}{L_{t^-}} w_{t^-}\), feeding realistic forced-liquidation turnover (amplified by optional `liquidation_cost_multiplier`) back into `WalkForwardEngine` without contaminating `BaseFinancingModel`.

### Multi-Manager Pod-Shop Central Book (`CentralBookOptimizer`)

Consider \(K\) independent sub-strategy ("pod") allocators producing normalized pod sleeve weights \(W \in \mathbb{R}^{K \times N}\) (rows \(w^{(k)} \in \mathbb{R}^N\)) and base capital weights \(\alpha \in \Delta^K\) (static or updated online via any `BaseMetaWeightingStrategy`).

1. **Pairwise Cosine Crowding Throttle**:
   Define pairwise position cosine similarity and each pod's non-negative mean overlap score:
   \[
   \rho_{kj} = \frac{\langle w^{(k)}, w^{(j)} \rangle}{\|w^{(k)}\|_2 \|w^{(j)}\|_2}, \qquad c_k = \frac{1}{K - 1}\sum_{j \neq k} \max(0, \rho_{kj})
   \]
   Overcrowded pods above `overlap_threshold` \(\tau\) are throttled exponentially by \(m_k = \exp\big(-\eta \max(0, c_k - \tau)\big)\), yielding effective capital shares \(\tilde{\alpha}_k = \alpha_k m_k\) (optionally unnormalized so excess capital sits in cash, or renormalized when `renormalize_after_throttle=True`).
2. **Internal Crossing & Pre-TCA Savings Identity**:
   The combined Central Book target is \(w_{\text{net}} = \sum_{k=1}^K \tilde{\alpha}_k w^{(k)} \in \mathbb{R}^N\). By the triangle inequality over pod-level trades \(\Delta w^{(k)} = w^{(k)} - w_{\text{prev}}^{(k)}\):
   \[
   \|\Delta w_{\text{net}}\|_1 = \left\|\sum_{k=1}^K \tilde{\alpha}_k \Delta w^{(k)}\right\|_1 \le \sum_{k=1}^K \tilde{\alpha}_k \|\Delta w^{(k)}\|_1
   \]
   The gross-to-net difference defines **Internal Crossing Volume** and basis-point cost saved (logged per rebalance in `crossing_ledger_df`):
   \[
   \text{CrossedTurnover}_t = \sum_{k=1}^K \tilde{\alpha}_k \|\Delta w^{(k)}\|_1 - \|\Delta w_{\text{net}}\|_1 \ge 0
   \]
3. **Liquid-Instrument Factor Neutralization QP**:
   Given asset factor loadings \(B \in \mathbb{R}^{N \times F}\) (either explicit `factor_loadings` or causally regressed betas against hedge instruments \(H\)) and selector matrix \(E_H \in \{0, 1\}^{N \times |H|}\), `CentralBookOptimizer` adds minimal trades \(h \in \mathbb{R}^{|H|}\) in liquid ETFs/futures to steer total book exposure \(B^\top (w_{\text{net}} + E_H h)\) toward \(\beta_{\text{target}}\):
   \[
   \min_{h \in \mathbb{R}^{|H|}} \; \lambda_{\text{fac}}\big\|B^\top (w_{\text{net}} + E_H h) - \beta_{\text{target}}\big\|_2^2 + \lambda_2\|h\|_2^2 + \lambda_1\|h\|_1
   \]
   subject to optional hard `factor_tolerance`, `max_hedge_weight`, `dollar_neutral` (\(\mathbf{1}^\top(w_{\text{net}} + E_H h) = 0\)), and `max_gross_leverage`. In the unconstrained \(\lambda_1 = 0\) limit, the KKT condition yields the closed-form Ridge hedge:
   \[
   h^* = -\left(E_H^\top B B^\top E_H + \frac{\lambda_2}{\lambda_{\text{fac}}} I\right)^{-1} E_H^\top B \big(B^\top w_{\text{net}} - \beta_{\text{target}}\big)
   \]

```mermaid
flowchart LR
    PODS["K Pod Allocators\nW: (K × N)"] --> META["Capital Weights α_k\n(Fixed or Meta-Weighted)"]
    META --> CROWD["Cosine Overlap Score c_k\nThrottle m_k = exp(-η max(0, c_k - τ))"]
    CROWD --> CROSS["Internal Trade Crossing\nw_net = Σ α̃_k w^(k)\nAudit crossing_ledger_df"]
    CROSS --> HEDGE["Liquid-ETF Factor QP\nh* in R^{|H|} -> w_final = w_net + E_H h*"]
```

#### Worked 2-Pod Internal Crossing Example

Pod A (\(\alpha_A = 0.5\)) buys \(+20\%\) NVDA / sells \(-20\%\) AAPL; Pod B (\(\alpha_B = 0.5\)) sells \(-20\%\) NVDA / buys \(+20\%\) MSFT.
- **Standalone pod turnover**: \(0.5 \times 0.40 + 0.5 \times 0.40 = 0.40\) (\(40\%\)).
- **Central Book net trade**: \(\Delta w_{\text{NVDA}} = 0.5(+0.20) + 0.5(-0.20) = 0\), \(\Delta w_{\text{AAPL}} = -0.10\), \(\Delta w_{\text{MSFT}} = +0.10\), so \(\|\Delta w_{\text{net}}\|_1 = 0.20\) (\(20\%\)) — **50% internal crossing** cutting external spread & market impact in half before factoring in ETF neutralization.

---

## 3. Lot-Level Tax-Aware Direct Indexing & Multi-Account Asset Location

*Reference: [Constantinides (1983); Berkin & Ye (2003); Dammon, Spatt & Zhang (2004)](../references/papers.md#tax-direct-indexing-location).*

### Tax-Lot Relief & Bidirectional IRS Wash-Sale State Machine (`TaxLotLedger`)

Each taxable lot \(\ell \in \mathcal{L}_i\) carries `(shares, cost_basis, acquired_at, account_type)`. Upon selling shares of ticker \(i\) at price \(P_i\) on date \(t_{\text{sell}}\):
- **Holding Period & Rate (`USTaxRules`)**: \(\Delta d = t_{\text{sell}} - t_{\text{acq}}\) classifies short-term (\(\Delta d \le 365\) days, rate \(r_{\text{ST}}\)) vs. long-term (\(\Delta d > 365\) days, rate \(r_{\text{LT}}\)).
- **Lot Relief Ordering**:
  - `fifo` / `lifo`: oldest / newest `acquired_at`.
  - `hifo`: highest `cost_basis` first (maximizes loss / minimizes gain).
  - `min_tax`: ascending **unit tax liability** \(\tau_{i,\ell} = \frac{P_i - B_{i,\ell}}{P_i}\, r_{i,\ell}\) (harvesting short-term losses before long-term losses, and selling low-taxed long-term gains before heavily taxed short-term gains).
- **Bidirectional 61-Day IRS Wash-Sale Window (\(\pm 30\) days)** across `substantially_identical_groups`:
  1. **Lookback Check** (loss sale after a recent acquisition): If a lot \(\ell\) is sold at a loss (\(P_i < B_{i,\ell}\)) and an open lot \(\ell'\) in `related_tickers(i)` was acquired within \([t_{\text{sell}} - 30\text{d},\, t_{\text{sell}}]\), the matched portion \(q_{\text{match}} = \min(q_{\text{sold}}, q_{\ell'})\) has its loss \(L_{\text{dis}} = (B_{i,\ell} - P_i) q_{\text{match}}\) **disallowed**, deferred into the replacement lot's cost basis \(B'_{\ell'} = B_{\ell'} + L_{\text{dis}} / q_{\text{match}}\) with tacked holding period.
  2. **Lookforward Check** (acquisition after a recent loss sale): Buying ticker \(j \in \text{related}(i)\) within \([t_{\text{loss}},\, t_{\text{loss}} + 30\text{d}]\) retroactively adjusts the newly acquired lot's basis upward by the prior unallocated loss and tacks the original loss lot's holding period.

```mermaid
stateDiagram-v2
    [*] --> OpenLot: Buy / Acquire (shares, B, t_acq)
    OpenLot --> SellLot: Sell q shares at P on t_sell
    SellLot --> RealizedGain: P >= B -> Book ST/LT Gain Tax
    SellLot --> LossCheck: P < B (Loss L = (B - P) q)
    LossCheck --> WashLookback: Replacement lot acquired in [t_sell - 30d, t_sell]?
    WashLookback --> DisallowNow: Yes -> Defer L into replacement basis + tack t_acq
    WashLookback --> RecordLossWindow: No -> Book Tax Loss Benefit & Open 30d Lookforward Window
    RecordLossWindow --> LookforwardBuy: Buy related ticker in [t_sell, t_sell + 30d]?
    LookforwardBuy --> RetroactiveDefer: Yes -> Disallow L & step up new lot basis
```

### Tax-Aware Direct Indexing QP & No-Round-Trip Proof (`TaxAwareDirectIndexingAllocator`)

For each open taxable lot \(\ell \in \mathcal{L}_i\) with portfolio fraction \(w_{i,\ell}^{\text{open}} = \frac{q_{i,\ell} P_i}{\text{NAV}}\), embedded gain fraction \(g_{i,\ell} = \frac{P_i - B_{i,\ell}}{P_i}\), and unit tax cost \(\tau_{i,\ell} = g_{i,\ell}\, r_{i,\ell}\) (zeroed out for sub-threshold losses \(|g_{i,\ell}| < \text{min\_loss\_harvest\_pct}\) or lookback-washed lots), introduce lot-disaggregated non-negative sell fractions \(0 \le s_{i,\ell} \le w_{i,\ell}^{\text{open}}\) and per-asset buys \(b_i \ge 0\):

\[
\begin{aligned}
\min_{w, b \ge 0, s \ge 0} \quad & (w - w^{\text{bench}})^\top \Sigma (w - w^{\text{bench}}) + \lambda_{\text{tax}} \sum_{i=1}^N \sum_{\ell \in \mathcal{L}_i} \tau_{i,\ell}\, s_{i,\ell} + c_{\text{tc}} \sum_{i=1}^N \left(b_i + \sum_{\ell \in \mathcal{L}_i} s_{i,\ell}\right) \\
\text{s.t.} \quad & w_i - w_i^{\text{open}} = b_i - \sum_{\ell \in \mathcal{L}_i} s_{i,\ell}, \qquad 0 \le s_{i,\ell} \le w_{i,\ell}^{\text{open}} \\
& \sum_{i=1}^N \sum_{\ell \in \mathcal{L}_i} g_{i,\ell}\, s_{i,\ell} \le G_{\max} \quad \text{(if `capital\_gains\_budget` set)} \\
& \sqrt{(w - w^{\text{bench}})^\top \Sigma (w - w^{\text{bench}})} \le \text{TE}_{\max}, \qquad b_i = 0 \text{ if } i \in \text{Lockout} \cup \text{HarvestableLoss}
\end{aligned}
\]

#### Proposition (Elimination of Same-Day Wash-Sale Round-Trips)

If \(b_i\) were left unconstrained whenever a ticker holds a loss lot (\(\tau_{i,\ell} < 0\) and \(\lambda_{\text{tax}}|\tau_{i,\ell}| > 2 c_{\text{tc}}\)), the optimizer could simultaneously set \(s_{i,\ell} = w_{i,\ell}^{\text{open}}\) and \(b_i = s_{i,\ell}\) so \(w_i = w_i^{\text{open}}\) remains unchanged (\(0\) tracking error!) while harvesting fake tax alpha \((\lambda_{\text{tax}}|\tau_{i,\ell}| - 2 c_{\text{tc}}) s_{i,\ell}\) — which in reality triggers an IRS wash sale disallowing the loss. By enforcing \(b_i = 0\) on every ticker with `has_harvestable_loss[i]` or active `wash_sale_locked` status, every realized loss forces a **strict net reduction** in ticker \(i\)'s weight, redirecting capital smoothly into correlated substitutes (e.g., harvesting `KO` into `PEP`) while staying inside the tracking-error ellipsoid.

### Multi-Account Asset Location (`MultiAccountAssetLocationAllocator`)

*Reference: [Dammon, Spatt & Zhang (2004)](../references/papers.md#tax-direct-indexing-location).*

Consider \(A\) household accounts with balances \(B_1, \dots, B_A > 0\) and normalized capital shares \(c_a = B_a / \sum_{j=1}^A B_j\). Let \(X \in \mathbb{R}^{A \times N}\) denote the fraction of total household wealth placed in account \(a\), asset \(i\), so account budgets require \(\sum_{i=1}^N X_{a,i} = c_a\) and household aggregate weights are \(w^{\text{HH}}_i = \sum_{a=1}^A X_{a,i}\).

Decomposing each asset's pre-tax expected return \(\mu_i\) into ordinary income yield \(y_i^{\text{ord}}\), qualified dividend yield \(y_i^{\text{qual}}\), and residual capital appreciation \(g_i = \max(0, \mu_i - y_i^{\text{ord}} - y_i^{\text{qual}})\) under annual turnover \(\phi_i \in [0, 1]\) and unrealized deferral factor \(\psi_{\text{def}} \in [0, 1]\) defines the **exact \((A \times N)\) after-tax return matrix \(M^{\text{AT}}\)**:

\[
M^{\text{AT}}_{a, i} =
\begin{cases}
\mu_i - r_{\text{ord}}\, y_i^{\text{ord}} - r_{\text{qual}}\, y_i^{\text{qual}} - g_i\big(\phi_i r_{\text{ST}} + (1 - \phi_i)\psi_{\text{def}}\, r_{\text{LT}}\big), & a \text{ is } \texttt{taxable} \\
\mu_i\,(1 - r_{\text{def\_withdraw}}), & a \text{ is } \texttt{tax\_deferred} \\
\mu_i, & a \text{ is } \texttt{tax\_exempt}
\end{cases}
\]

Subject to per-account bounds \(c_a \ell_a \le X_{a,:} \le c_a u_a\) and menu masks \(X_{a,i} = 0\) for \(i \notin \mathcal{M}_a\) (`allowed_assets`):

- **Fixed Household Mix (`exact_target_match=True`)**: \(\max_X \langle M^{\text{AT}}, X \rangle \;\text{s.t.}\; \sum_a X_{a,:} = w^{\text{target}}\) (an exact linear program, falling back softly with quadratic tracking-error penalty if menu restrictions prevent exact matching).
- **Joint Household Mean-Variance**: \(\max_X \langle M^{\text{AT}}, X \rangle - \gamma\,(w^{\text{HH}})^\top \Sigma w^{\text{HH}}\).

**Location Tax Alpha**: Comparing the optimized placement \(X^*\) against pro-rata replication \(X^{\text{prorata}}_{a,i} = c_a w^{\text{HH}}_i\) yields strictly non-negative annual alpha for identical pre-tax household weights:

\[
\alpha_{\text{loc}} = \langle M^{\text{AT}}, X^* \rangle - \langle M^{\text{AT}}, c\,(w^{\text{HH}})^\top \rangle \ge 0
\]

---

## 4. Joint Multi-Currency Allocation & FX Forward Hedging (`CurrencyHedgedAllocator`)

*Reference: [Black (1989); Campbell, Serfaty-de Medeiros & Viceira (2010)](../references/papers.md#fx-hedging-cip).*

### Exact Multiplicative Base-Currency Return & Decomposition

When an asset priced in foreign currency \(c(i)\) generates local return \(r_i^{\text{loc}}\) and the FX spot rate \(S_{c(i)}\) (base currency per 1 unit of foreign currency) moves by \(r_{c(i)}^{\text{fx}}\), an unhedged base-currency investor earns the **exact multiplicative compound return** (`MarketData.to_base_currency_prices()`):

\[
P_i^{\text{base}}(t) = P_i^{\text{loc}}(t) \cdot S_{c(i)}(t) \implies 1 + r_i^{\text{base}} = (1 + r_i^{\text{loc}})(1 + r_{c(i)}^{\text{fx}}) \implies r_i^{\text{base}} = r_i^{\text{loc}} + r_{c(i)}^{\text{fx}} + r_i^{\text{loc}} r_{c(i)}^{\text{fx}}
\]

Conversely, when `prices_in_local_currency=False` (prices already reported in base currency), `CurrencyHedgedAllocator` inverts this identity causally row-by-row to recover pure local asset returns \(r_{t,i}^{\text{loc}} = \frac{1 + r_{t,i}^{\text{base}}}{1 + r_{t,c(i)}^{\text{fx}}} - 1\).

### Covered Interest Parity (CIP) & Forward Carry

Let \(C \in \{0, 1\}^{M \times N}\) map \(N\) assets to \(M\) foreign currencies (\(C_{m,i} = 1 \iff c(i) = m\)), and let \(h \in \mathbb{R}^M\) denote forward FX sale notionals in base-currency units. By Covered Interest Parity, selling foreign currency forward earns the annualized interest-rate differential \(\text{carry}_m = r_{\text{base}} - r_{m}\) (`CovariateKey.FX_RATE_DIFF`) minus forward roll/transaction cost \(c_{\text{hedge}} |h_m|\). With unhedged residual currency exposure \(e = C w - h \in \mathbb{R}^M\):

\[
r_p^{\text{hedged}}(w, h) = w^\top r^{\text{loc}} + (Cw - h)^\top r^{\text{fx}} + \text{carry}^\top h - c_{\text{hedge}}\|h\|_1
\]

### Joint \((N+M)\) Covariance & Optimal Hedge Ratio Derivation

Stack \(z = \begin{bmatrix} w \\ Cw - h \end{bmatrix} \in \mathbb{R}^{N+M}\) against the annualized joint covariance matrix:

\[
\Sigma_{\text{joint}} = \operatorname{Cov}\!\left(\begin{bmatrix} r^{\text{loc}} \\ r^{\text{fx}} \end{bmatrix}\right) = \begin{bmatrix} \Sigma_{LL} & \Sigma_{LF} \\ \Sigma_{FL} & \Sigma_{FF} \end{bmatrix} \in \mathbb{S}_{++}^{(N+M) \times (N+M)}
\]

so portfolio variance is \(\sigma_p^2(w, h) = z^\top \Sigma_{\text{joint}} z = w^\top \Sigma_{LL} w + 2 w^\top \Sigma_{LF} (Cw - h) + (Cw - h)^\top \Sigma_{FF}(Cw - h)\). `CurrencyHedgedAllocator` maximizes mean-variance utility jointly over \((w, h)\):

\[
\max_{w \in \mathcal{W},\; h \in \mathcal{H}(w)} \; \mu^{\text{loc}\top} w + \mu^{\text{fx}\top}(Cw - h) + \text{carry}^\top h - c_{\text{hedge}}\|h\|_1 - \lambda \begin{bmatrix} w \\ Cw - h \end{bmatrix}^\top \Sigma_{\text{joint}} \begin{bmatrix} w \\ Cw - h \end{bmatrix}
\]

**Exact Minimum-Variance Optimal Hedge Ratio**: Fixing \(w\) and setting \(\nabla_h \sigma_p^2(w, h) = 0\) yields Campbell, Serfaty-de Medeiros & Viceira's (2010) celebrated result:

\[
-2\Sigma_{FL} w - 2\Sigma_{FF}(Cw - h) = 0 \implies h^*_{\text{MV}}(w) = C w + \Sigma_{FF}^{-1}\Sigma_{FL}\, w
\]

- When local equities and foreign currency are **uncorrelated** (\(\Sigma_{FL} = 0\)) with zero carry/roll cost, \(h^* = Cw\) (100% hedged).
- For **safe-haven currencies** (e.g., USD/CHF/JPY during risk-off equity drawdowns, \(\Sigma_{FL} < 0\) from a foreign-investor perspective), \(\Sigma_{FF}^{-1}\Sigma_{FL} w < 0\), so leaving part of the currency **unhedged** (\(h^* < Cw\)) lowers total portfolio volatility below a 100%-hedged book!
- For **pro-cyclical / commodity currencies** (AUD, CAD, \(\Sigma_{FL} > 0\)), optimal risk reduction prescribes **over-hedging** (\(h^* > Cw\)) when `hedge_ratio_bounds` permits (`(0.0, 1.5)`).

### Worked 2-Asset US + EUR Equity Example

Hold \(w_{\text{US}} = 0.50\) (USD) and \(w_{\text{EU}} = 0.50\) (EUR), so raw EUR exposure is \(Cw = 0.50\). Suppose annualized volatilities are \(\sigma_{\text{loc, EU}} = 18\%\), \(\sigma_{\text{fx, EURUSD}} = 10\%\), and local EU equity vs. EUR/USD spot correlation is \(\rho = -0.30\) (\(\Sigma_{FL} = (-0.30)(0.18)(0.10) = -0.0054\), \(\Sigma_{FF} = 0.01\)):

- **Minimum-variance EUR forward hedge notional**:
  \[
  h^*_{\text{MV}} = 0.50 + \frac{-0.0054}{0.010}(0.50) = 0.50 - 0.27 = 0.23 \quad \Longrightarrow \quad \text{Hedge Ratio } \frac{h^*_{\text{MV}}}{Cw} = 46\%
  \]
- Because EUR tends to appreciate when local European equities fall in this scenario (\(\rho = -0.30\)), hedging \(46\%\) instead of \(100\%\) achieves strictly lower base-currency variance than a naive \(100\%\) currency hedge, while earning positive CIP carry when \(r_{\text{USD}} > r_{\text{EUR}}\).

---

## Further Reading

- **[Institutional & Orthogonal Paradigms Guide](../user-guide/institutional-and-orthogonal.md)** — runnable recipes for combinatorial MIQP, prime-broker financing, Central Book, tax-aware direct indexing, asset location, and FX hedging.
- **[Backtesting Guide](../user-guide/backtesting.md)** — `WalkForwardEngine(financing_model=..., risk_hooks=..., tax_ledger=...)` and `PerformanceAttributor` frictional drag decomposition.
- **[Optimizers API Reference](../api/optimizers.md)** & **[Core API Reference](../api/core.md)** — exact signatures and dataclass specs.
- **[Academic Papers & References](../references/papers.md#combinatorial-oa-dinkelbach)** — full institutional mandate citations.
