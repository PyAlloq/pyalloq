# Institutional Mandates, Combinatorial & Tax/FX Mathematics

This page documents the exact mathematical formulations implemented in PyAlloq for institutional portfolio mandates across Phase 3.

---

## 1. Combinatorial MIQP / MILP & Dinkelbach Optimization

Given an institutional portfolio universe of \(N\) assets and binary activation indicators \(z \in \{0, 1\}^N\), `CombinatorialConstraintSpec` couples continuous allocations \(w \in \mathbb{R}^N\) with exact discrete decisions:

### Active-Position & Buy-In Constraints
For long-only universes with minimum active holding threshold \(w_{\min}\) and bounds \([\ell_i, u_i]\):

\[
\max(\ell_i, w_{\min})\, z_i \le w_i \le u_i\, z_i, \qquad K_{\min} \le \sum_{i=1}^N z_i \le K_{\max}.
\]

For long-short portfolios, PyAlloq splits \(w_i = w_i^+ - w_i^-\) with disjoint direction binaries \(z_i^+ + z_i^- \le 1\).

### Trade Deadbands (`min_trade` & `max_trades`)
Relative to previous weights \(w^{\text{prev}}\), trades decompose via \(w_i - w_i^{\text{prev}} = d_i^+ - d_i^-\) with tight big-\(M\) bounds:

\[
\delta\, t_i^+ \le d_i^+ \le M_i^+\, t_i^+, \qquad \delta\, t_i^- \le d_i^- \le M_i^-\, t_i^-, \qquad t_i^+ + t_i^- \le 1, \qquad \sum_{i=1}^N (t_i^+ + t_i^-) \le T_{\max}.
\]

### Outer Approximation & Dinkelbach `MAX_SHARPE`
When no commercial MIQP solver (`SCIP`, `GUROBI`, `MOSEK`) is installed, `_miqp_solver.py` solves quadratic/conic combinatorial objectives via Duran–Grossmann Outer Approximation: a `HIGHS` master MILP accumulates supporting hyperplane cuts for \(\frac{1}{2} w^\top Q w\), \(\|L^\top w\|_2\), and quadratic risk constraints \(w^\top G w \le \sigma_{\max}^2\), paired with fixed-binary `CLARABEL` continuous subproblems. Combinatorial `MAX_SHARPE` runs Dinkelbach's parametric iteration:

\[
\theta^{(t+1)} = \frac{(\mu - r_f)^\top w^{(t)} - b^\top \max(0, -w^{(t)})}{\|L^\top w^{(t)}\|_2}, \qquad w^{(t)} \in \arg\min_{w \in \mathcal{C}} \theta^{(t)} \|L^\top w\|_2 - (\mu - r_f)^\top w + b^\top \max(0, -w).
\]

---

## 2. Prime-Broker Financing, Margin Overlays & Central Book Netting

`ScheduleFinancingModel` computes daily net carry drag:

\[
\text{net\_drag}_t = \frac{1}{D}\left(\sum_{i=1}^N \max(0, -w_i)\, b_i + \text{debit}(w)\,(r_f + s_{\text{margin}}) - \phi_{\text{rebate}} \sum_{i=1}^N \max(0, -w_i)\,\max(0, r_f - h_{\text{rebate}})\right).
\]

For multi-manager pod books, `CentralBookOptimizer` aggregates \(K\) pod allocators \(W \in \mathbb{R}^{K \times N}\) with crowding throttles \(m_k = \exp(-\eta \max(0, c_k - \tau))\) based on pairwise cosine overlap, computes pre-TCA crossing savings \(\sum_k \|\tilde{\alpha}_k \Delta w^{(k)}\|_1 - \|\Delta w_{\text{net}}\|_1\), and solves a convex QP in liquid `hedge_instruments` \(H\) to neutralize book factor exposures:

\[
\min_{h \in \mathbb{R}^{|H|}} \; \lambda_{\text{fac}} \| B^\top (w_{\text{net}} + E_H h) - \beta_{\text{target}} \|_2^2 + \lambda_2 \|h\|_2^2 + \lambda_1 \|h\|_1.
\]

---

## 3. Lot-Level Direct Indexing & Multi-Account Asset Location

### Tax-Aware Direct Indexing (`TaxAwareDirectIndexingAllocator`)
Given open taxable tax lots \(\ell \in \mathcal{L}_i\) with basis \(B_{i,\ell}\) and tax rate \(r_{i,\ell} \in \{r_{\text{ST}}, r_{\text{LT}}\}\), each lot carries gain fraction \(g_{i,\ell} = (P_i - B_{i,\ell}) / P_i\) and unit tax cost \(\tau_{i,\ell} = g_{i,\ell} r_{i,\ell}\). Disallowing buys \(b_i = 0\) on wash-sale-locked or loss-harvested names eliminates same-day round-trips inside a convex QP:

\[
\min_{w, b, s} \; (w - w^{\text{bench}})^\top \Sigma (w - w^{\text{bench}}) + \lambda_{\text{tax}} \sum_{i,\ell} \tau_{i,\ell} s_{i,\ell} + c_{\text{tc}} \sum_i \left(b_i + \sum_\ell s_{i,\ell}\right) \quad \text{s.t.} \quad \sum_{i,\ell} g_{i,\ell} s_{i,\ell} \le G_{\max}.
\]

### Multi-Account Asset Location (`MultiAccountAssetLocationAllocator`)
Across accounts \(a \in \{1,\dots,A\}\) with normalized wealth shares \(c_a = B_a / \sum_j B_j\), let \(X_{a,i}\) denote household fraction in asset \(i\) inside account \(a\). Pre-tax yields split into ordinary, qualified dividend, and capital-gain components determine the after-tax return matrix \(M^{\text{AT}}_{a,i}\), maximizing \(\sum_{a,i} M^{\text{AT}}_{a,i} X_{a,i}\) subject to \(\sum_i X_{a,i} = c_a\), menu masks, and household target or mean-variance utility.

---

## 4. Joint Asset + FX Forward Hedging (`CurrencyHedgedAllocator`)

With asset weights \(w \in \mathbb{R}^N\) and foreign-currency forward notionals \(h \in \mathbb{R}^M\) against currency membership matrix \(C \in \{0,1\}^{M \times N}\), unhedged currency exposure is \(e = C w - h\). Using the joint annualized covariance \(\Sigma_{\text{joint}} = \text{Cov}([r^{\text{loc}}, r^{\text{fx}}])\) and CIP interest-rate differential \(\text{carry} = r_{\text{base}} - r_{\text{foreign}}\):

\[
\max_{w, h} \; \mu^{\text{loc}\top} w + \mu^{\text{fx}\top} (Cw - h) + \text{carry}^\top h - c_{\text{hedge}} \|h\|_1 - \lambda \begin{bmatrix} w \\ Cw - h \end{bmatrix}^\top \Sigma_{\text{joint}} \begin{bmatrix} w \\ Cw - h \end{bmatrix}.
\]
