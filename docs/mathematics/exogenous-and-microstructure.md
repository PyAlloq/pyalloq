# Exogenous Data, Bitemporal Alignment & Microstructure Mathematics

Traditional portfolio optimization engines operate exclusively on synchronous, close-to-close equity price panels \(P \in \mathbb{R}_{++}^{T \times N}\). Real institutional pipelines fuse asynchronous macro plumbing, revised credit vintages, delayed off-exchange regulatory filings, corporate share counts, and intraday limit-order-book telemetry. Naively merging these feeds onto trading dates causes **three silent failure modes**: revision lookahead (using revised CPI/OAS numbers before their vintage existed), publication-lag lookahead (using SEC filings or FINRA dark-pool prints before statutory release), and survivorship/rename leakage in identifier joins.

This chapter formalizes the bitemporal causality guarantees in `pyalloq-core` / `pyalloq-features`, the intraday-to-daily microstructure reductions in `pyalloq-data-connector`, and the entity-resolution contracts that project heterogeneous exogenous data into PyAlloq's three-tier feature space.

---

## 1. Bitemporal Point-in-Time (PiT) Alignment & Causal Admissibility

A standard panel timestamp \(t\) conflates *when an economic event occurred* with *when the market observed it*. Every `ExogenousDataset` in PyAlloq enforces a **bitemporal record tuple**:

\[
r = \big(t_{\text{obs}},\; t_{\text{rel}},\; e,\; v\big)
\]

where:
- \(t_{\text{obs}}\) (`observation_date`) is the economic measurement date (e.g., fiscal quarter end for `EDGARSharesOutstandingClient`, Friday reporting week end for `FINRAATSClient`, or effective repo date for `NYFedPlumbingClient`),
- \(t_{\text{rel}}\) (`release_timestamp`) is the exact UTC timestamp at which value \(v \in \mathbb{R}^K\) became publicly observable,
- \(e \in \mathcal{I}_{\text{vendor}} \cup \{\varnothing\}\) is an optional asset/entity key (`FeatureScope.ASSET` vs. `FeatureScope.MACRO`).

### Causal Decision Cutoffs (`DecisionClock`)

At each portfolio rebalance bar indexed by trading date \(t\), `DecisionClock` maps the bar to a UTC decision cutoff timestamp \(t_{\text{dec}}(t)\) (e.g., `16:00 America/New_York` converted to UTC for daily close-aligned US equities). Given an optional statutory or ingestion availability buffer \(\Delta_{\text{lag}} \ge 0\) (`availability_lag_minutes`), the **causally admissible vintage set** at decision bar \(t\) is:

\[
\mathcal{A}(t) = \Big\{ \big(t_{\text{obs}}, t_{\text{rel}}, v\big) \;:\; t_{\text{rel}} + \Delta_{\text{lag}} \le t_{\text{dec}}(t) \Big\}
\]

Among all admissible records \(\mathcal{A}(t)\), `PointInTimeAligner` selects the winning value \(v^*(t)\) by **lexicographic vintage precedence**:

\[
\big(t_{\text{obs}}^*(t),\, t_{\text{rel}}^*(t)\big) = \operatorname*{arg\,max}_{(t_{\text{obs}},\, t_{\text{rel}},\, v) \in \mathcal{A}(t)} \big(t_{\text{obs}},\, t_{\text{rel}}\big)
\]

That is: prioritize the **most recent economic observation period** available at \(t_{\text{dec}}(t)\), and break ties within the same `observation_date` (such as ALFRED/FRED revisions or 10-Q/10-K amendments) by taking the **latest admissible release**.

### Paired Staleness, Expiration & Revision Channels

Forward-filling macro or fundamental series without staleness metadata misleads models into treating a 60-day-old print identically to a fresh print. For every aligned value \(v^*(t)\), `PointInTimeAligner` emits three diagnostic channels:

1. **Staleness Age (`*_age_days`)**:
   \[
   \text{age}(t) = \frac{t_{\text{dec}}(t) - t_{\text{rel}}^*(t)}{86{,}400\text{ s}} \ge 0
   \]
2. **Maximum Staleness Expiration (`max_staleness_days`)**: If \(\text{age}(t) > \tau_{\max}\), the aligned feature \(v^*(t)\) is masked to `NaN` (`*_is_stale = True`) rather than propagating stale data indefinitely.
3. **Vintage Revision Delta (`*_revision_delta`)**: When consecutive decision bars jump to a newer revision of the same `observation_date` (i.e., \(t_{\text{obs}}^*(t) = t_{\text{obs}}^*(t-1)\) with \(t_{\text{rel}}^*(t) > t_{\text{rel}}^*(t-1)\)), the revision shock is captured via:
   \[
   \Delta v_{\text{rev}}(t) = v^*(t) - v^*(t-1)
   \]

### End-to-End Bitemporal Ingestion Architecture

```mermaid
flowchart LR
    RAW["Exogenous Feed\n(observation_date, release_timestamp, entity_id, values)"] --> LAG["Statutory Lag & Normalization\nBaseExogenousClient -> ExogenousDataset"]
    LAG --> MAP["Entity Resolution (optional)\nTabularSecurityMasterMapper /\nOpenFIGIMapper / SectorETFProxyMapper"]
    MAP --> BRIDGE["ExogenousFeatureBridge\n+ PointInTimeAligner(DecisionClock)"]
    BRIDGE --> TIER1["ASSET (T × N)\nOFI, VPIN, SV, ATS, Market Cap"]
    BRIDGE --> TIER2["MACRO (T × K)\nSOFR-BGCR, HY OAS, COT, Stablecoins"]
    BRIDGE --> TIER3["*_age_days & *_revision_delta\nStaleness & Revision Controls"]
    TIER1 --> MD["MarketData.features + FeatureMeta"]
    TIER2 --> MD
    TIER3 --> MD
```

### Worked Numerical Example: ALFRED Revision & FINRA ATS Statutory Lag

Suppose \(t_{\text{dec}}(t)\) falls at `2025-05-02 20:00 UTC` (Friday US equity close) and `2025-05-09 20:00 UTC` (next Friday). Consider two feeds:

1. **ALFRED High-Yield OAS (`ALFREDCreditClient`, \(\Delta_{\text{lag}} = 0\))**:
   - Record A: `obs = 2025-05-01`, `rel = 2025-05-02 20:00 UTC`, `hy_oas = 0.0345`.
   - Record B (revision of `2025-05-01`): `obs = 2025-05-01`, `rel = 2025-05-05 20:00 UTC`, `hy_oas = 0.0352`.
   - On `2025-05-02 20:00 UTC`: only Record A satisfies \(t_{\text{rel}} \le t_{\text{dec}}\), so \(v^* = 0.0345\), \(\text{age} = 0.0\), \(\Delta v_{\text{rev}} = 0\).
   - On `2025-05-09 20:00 UTC`: both A and B are admissible; both share `obs = 2025-05-01`, tie-broken by latest `rel`, giving \(v^* = 0.0352\), \(\text{age} = 4.0\text{ days}\), and \(\Delta v_{\text{rev}} = +0.0007\) (`+7 bps` upward revision).

2. **FINRA Weekly ATS Dark-Pool Ratio (`FINRAATSClient`)**:
   - Week ending `2025-04-25` has `publishedDate` (and stamped `release_timestamp`) on `2025-05-12` (Tier-1 2-week statutory delay) or `2025-05-26` (Tier-2 4-week delay).
   - On `2025-05-09 20:00 UTC`, \(t_{\text{rel}} > t_{\text{dec}}\), so \(\mathcal{A}(t) = \varnothing\) — the week-ending `2025-04-25` report is **strictly invisible** regardless of whether backtest data was downloaded months later.

---

## 2. Intraday-to-Daily Microstructure Reductions

Multi-day portfolio allocators consume \(T \times N\) daily panels rather than gigabytes of Level-1/Level-2 tick feeds. `BaseMicrostructureClient` bridges tick-level events \((P_n^b, q_n^b, P_n^a, q_n^a)\) and trade prints \((P_n, V_n, \text{side}_n, \text{venue}_n)\) onto daily decision grids without sacrificing microstructure information content.

### 2a. Cont–Kukanov–Stoikov Order Flow Imbalance (`aggregate_ofi`)

*Reference: [Cont, Kukanov & Stoikov (2014)](../references/papers.md#cont-ofi-2014).*

At each top-of-book quote update \(n = 1, \dots, M_t\) within trading day \(t\), let \(\Delta P_n^b = P_n^b - P_{n-1}^b\) and \(\Delta P_n^a = P_n^a - P_{n-1}^a\). Bid and ask supply shifts measure whether net standing liquidity increased (passive bids stepping up or resting size growing) or depleted (lifts/cancellations):

\[
e_n^{\text{bid}} =
\begin{cases}
q_n^b, & \Delta P_n^b > 0 \\
q_n^b - q_{n-1}^b, & \Delta P_n^b = 0 \\
-q_{n-1}^b, & \Delta P_n^b < 0
\end{cases}
\qquad
e_n^{\text{ask}} =
\begin{cases}
-q_{n-1}^a, & \Delta P_n^a > 0 \\
q_n^a - q_{n-1}^a, & \Delta P_n^a = 0 \\
q_n^a, & \Delta P_n^a < 0
\end{cases}
\]

Intuitively, a higher bid price (\(\Delta P_n^b > 0\)) adds full new bid queue depth \(+q_n^b\), whereas a higher ask price (\(\Delta P_n^a > 0\)) represents the entire prior ask level \(-q_{n-1}^a\) being lifted or cancelled. Summing signed net pressure over the day and normalizing by total top-of-book quoted depth yields a bounded, cross-sectionally comparable daily imbalance \(\text{OFI}_t \in [-1, 1]\):

\[
\text{OFI}_t = \frac{\sum_{n=2}^{M_t} \left(e_n^{\text{bid}} - e_n^{\text{ask}}\right)}{\sum_{n=2}^{M_t} \left(q_n^b + q_n^a\right)}
\]

Empirically, mid-price changes satisfy \(\Delta P_t^{\text{mid}} \approx \lambda_{\text{OFI}} \cdot \text{OFI}_t + \varepsilon_t\), making lagged \(\text{OFI}_t\) both a short-horizon alpha signal (e.g., inside `GarleanuPedersenAllocator`) and a depth-normalized liquidity pressure covariate.

#### Worked 4-Quote Numerical Example

Suppose a stock emits four NBBO quote updates on day \(t\):

| Tick \(n\) | Bid \((P_n^b, q_n^b)\) | Ask \((P_n^a, q_n^a)\) | \(\Delta P^b, \Delta P^a\) | \(e_n^{\text{bid}}\) | \(e_n^{\text{ask}}\) | \(e_n^{\text{bid}} - e_n^{\text{ask}}\) |
|---|---|---|---|---|---|---|
| 1 | \((100.00,\, 200)\) | \((100.02,\, 300)\) | — | — | — | — |
| 2 | \((100.00,\, 350)\) | \((100.02,\, 250)\) | \((0,\, 0)\) | \(350 - 200 = +150\) | \(250 - 300 = -50\) | \(+200\) |
| 3 | \((100.01,\, 150)\) | \((100.02,\, 250)\) | \((+, 0)\) | \(+150\) | \(250 - 250 = 0\) | \(+150\) |
| 4 | \((100.01,\, 150)\) | \((100.03,\, 400)\) | \((0, +)\) | \(0\) | \(-250\) | \(+250\) |

Cumulative net order flow is \(200 + 150 + 250 = +600\), total denominator size over ticks \(2\dots 4\) is \((350+250) + (150+250) + (150+400) = 1{,}550\), yielding \(\text{OFI}_t = 600 / 1550 = +0.3871\) (strong net buying pressure).

---

### 2b. Top-of-Book Size Imbalance (`aggregate_book_imbalance`)

Complementing flow transitions, mean standing queue asymmetry is:

\[
\text{BI}_t = \frac{1}{M_t} \sum_{n=1}^{M_t} \frac{q_n^b - q_n^a}{q_n^b + q_n^a} \in [-1, 1]
\]

---

### 2c. Volume-Synchronized Probability of Informed Trading (`aggregate_vpin`)

*Reference: [Easley, López de Prado & O'Hara (2012)](../references/papers.md#vpin-2012).*

Physical clock bars mix quiet overnight/midday periods with high-information bursts. `aggregate_vpin` converts day \(t\)'s trade tape (total volume \(V_{\text{total}} = \sum_n V_n\)) into \(n_b = \min(n_{\text{buckets}}, \text{n\_trades})\) equal-volume buckets of size \(V_{\text{bucket}} = V_{\text{total}} / n_b\).

1. **Trade Classification**: If an explicit aggressor side column is supplied (`"B"`/`"S"`), buys receive \(s_n = +1\) and sells \(s_n = -1\). Otherwise, the standard tick rule propagates the last non-zero price sign:
   \[
   s_n =
   \begin{cases}
   \operatorname{sgn}(P_n - P_{n-1}), & P_n \neq P_{n-1} \\
   s_{n-1}, & P_n = P_{n-1}
   \end{cases}
   \]
   giving \(V_n^B = V_n \cdot \mathbb{I}_{\{s_n \ge 0\}}\) and \(V_n^S = V_n \cdot \mathbb{I}_{\{s_n < 0\}}\).
2. **Volume-Bucket Assignment & Toxicity Metric**: Trade \(n\) maps to bucket \(b(n) = \min\big(n_b - 1,\, \lfloor C_n / V_{\text{bucket}} \rfloor\big)\) where \(C_n = \sum_{j=1}^n V_j\). Across populated buckets \(\mathcal{B}_t\):
   \[
   \text{VPIN}_t = \frac{1}{|\mathcal{B}_t|} \sum_{\tau \in \mathcal{B}_t} \frac{\big|V_\tau^B - V_\tau^S\big|}{V_\tau^B + V_\tau^S} \in [0, 1]
   \]

High \(\text{VPIN}_t \to 1\) signals extreme one-sided order-flow toxicity and adverse selection; because adverse selection widens effective spread and elevates temporary/permanent market impact, \(\text{VPIN}_t\) is a natural scaling state for `AlmgrenChrissCostModel` and risk-off overlays.

---

### 2d. Off-Exchange Dark-Pool & Reg SHO Short-Volume Ratios

1. **TRF Dark-Pool Share** (`BaseMicrostructureClient.aggregate_trf_dark_pool_ratio`, `DatabentoMicrostructureClient`):
   \[
   \text{ATS}^{\text{T+0}}_t = \frac{\sum_{n:\, \text{venue}_n \in \mathcal{V}_{\text{TRF}}} V_n}{\sum_n V_n}
   \]
   using SIP Trade Reporting Facility venue codes (`D`, `TRF`, `FINRA`).
2. **FINRA Consolidated Short Volume** (`FINRARegSHOClient`):
   \[
   \text{SV}_t = \frac{V_t^{\text{ShortVolume}}}{V_t^{\text{TotalVolume}}} \in [0, 1]
   \]
   reflecting market-maker short-sale facilitation and directional shorting pressure on day \(t\) (released at `18:30 America/New_York`).
3. **FINRA Weekly ATS Share** (`FINRAATSClient`):
   \[
   \text{ATS}^{\text{weekly}}_w = \frac{V_w^{\text{ATS}}}{V_w^{\text{NonATS}} + V_w^{\text{ATS}}}
   \]

!!! warning "Statutory Lag & Free-Dataset Coverage"
    FINRA ATS (`FINRAATSClient`) enforces a 2-week delay on Tier-1 NMS stocks and a 4-week delay on Tier-2 / OTC stocks — do **not** align it on observation Friday. Similarly, `DatabentoMicrostructureClient` defaults to free/low-cost `dataset="DBEQ.BASIC"` (IEX-only), where off-exchange TRF prints (`D`) are absent unless upgrading to full SIP/TAQ datasets (`XNAS.ITCH` / consolidated SIP).

---

## 3. Credit Plumbing, Macro Funding & Cross-Market Signals

Funding stress and credit repricing frequently lead equity drawdowns by multiple trading sessions:

| Client | Signal / Formula | Role & Scope | Causal Release Stamp |
|---|---|---|---|
| `NYFedPlumbingClient` | \(\text{SOFR} - \text{BGCR}\), \(\text{SOFR} - \text{EFFR}\) (tri-party vs. broad GC repo dispersion & bank funding spread) | `MACRO`, `REGIME` | \(T+1\) `08:00 ET` \(\to\) UTC |
| `OFRFundingClient` | \(\text{repo\_spread} = \text{Repo}_{\text{DVP}} - \text{Repo}_{\text{TriParty}}\) (collateralized dealer scarcity premium) | `MACRO`, `REGIME` | \(T+1\) `16:00 ET` \(\to\) UTC |
| `ALFREDCreditClient` | True vintage ICE BofA \(\text{OAS}_{\text{HY}}\), \(\text{OAS}_{\text{IG}}\), \(\text{OAS}_{\text{CCC}}\), `curve_2s10s`, `curve_3m10y` | `MACRO`, `REGIME` | ALFRED `realtime_start` `16:00 ET` \(\to\) UTC |
| `EDGARSharesOutstandingClient` | Filing-stamped \(S_i^{\text{PiT}}(t)\); `ExogenousFeatureBridge` computes \(C_i(t) = S_i^{\text{PiT}}(t) \cdot P_i(t)\) | `ASSET`, `CONTEXT` | SEC `filed` date `17:30 ET` \(\to\) UTC |
| `CFTCCOTClient` | Disaggregated Managed Money vs. Commercial Hedger net positioning \(\frac{L - S}{L + S}\) | `ASSET` / `MACRO`, `POSITIONING` | Friday `15:30 ET` \(\to\) UTC (for Tuesday obs) |
| `OptionChainClient` | Put/Call OI ratios, implied vol skew, option-implied dealer gamma exposure (`DealerGEXAndOITransformer`) | `ASSET`, `DERIVATIVES` | Live snapshot (`yahoo`) or quote-stamped archive (`local`) |
| `CCXTDerivativesClient` | Daily mean perpetual swap funding rate \(\bar{f}_t\) (`fetch`) and live L2/OI snapshot (`fetch_live_snapshot`) | `ASSET`, `RISK` | Exact UTC funding settlement timestamp |
| `DeFiLlamaClient` | Circulating stablecoin supply \(U_t\) and 7-day liquidity velocity \((U_t - U_{t-7})/U_{t-7}\) | `MACRO`, `REGIME` | `observation_date + 1d 00:00 UTC` |

### Why Point-in-Time Market Capitalization Matters for SPT

A common subtlety in quantitative backtesting is reconstructing historical market-cap weights \(\mu_i(t) = C_i(t) / \sum_j C_j(t)\) using **today's** share count \(S_i(T) \cdot P_i(t)\), which leaks post-sample buybacks, secondary issuances, and M&A stock-for-stock dilutions backward through time. Pairing `EDGARSharesOutstandingClient` with `ExogenousFeatureBridge(compute_market_cap=True)` computes:

\[
C_i^{\text{PiT}}(t) = S_i^*(t_{\text{dec}}(t)) \cdot P_i(t)
\]

using only XBRL share counts already filed (`filed <= decision_timestamp`) — making `DiversityWeightedAllocator`, `EntropyWeightedAllocator`, and `RankBasedFGPAllocator` strictly free of capital-structure lookahead.

---

## 4. Entity Resolution & Survivorship Mathematics

Alternative datasets arrive keyed by vendor identifiers \(e \in \mathcal{I}_{\text{vendor}}\) (CUSIP, ISIN, FIGI, SEC CIK, or geographic polygon ID) rather than exchange tickers. Formally, a **Point-in-Time Security Master** defines a time-indexed partial map:

\[
\phi_t : \mathcal{I}_{\text{vendor}} \longrightarrow \mathcal{U}_t \cup \{\varnothing\}
\]

`TabularSecurityMasterMapper` implements \(\phi_t\) over effective intervals \([t_{\text{start}}^{(r)}, t_{\text{end}}^{(r)}]\) for every row \(r\) matching `vendor_id`:

\[
\phi(e, t_{\text{as\_of}}) = \text{ticker}_r \quad \text{for the latest matching row } r \text{ with } t_{\text{start}}^{(r)} \le t_{\text{as\_of}} \le t_{\text{end}}^{(r)}
\]

- **Ticker Reassignments & Mergers**: If ticker `FB` maps to Meta Platforms (`CIK 0001326801`) on `[2012-05-18, 2022-06-08]` and `META` on `[2022-06-09, ∞)`, `TabularSecurityMasterMapper` joins pre-2022 filings/quotes to `FB` and post-2022 records to `META` cleanly.
- **Unmapped Dropping (`drop_unmapped=True`)**: Delisted or out-of-interval records yield \(\varnothing\) rather than leaking forward to surviving acquirers.

!!! warning "Snapshot Mappers (`EDGARCIKMapper` & `OpenFIGIMapper`) vs. Historical Backtests"
    `EDGARCIKMapper` pulls the SEC's current `company_tickers.json` map (active registrants only), and `OpenFIGIMapper` queries current OpenFIGI active identifiers. Both are ideal for live production and prototyping, but carry **delisting/rename survivorship bias** over multi-decade historical studies. For research backtests spanning corporate actions, prefer `TabularSecurityMasterMapper` backed by a historical security-master CSV or Parquet table.

- **Macro ETF Proxy Mapping (`SectorETFProxyMapper`)**: When physical or regional signals (e.g., Cushing oil inventory or regional port congestion) have no single-equity entity key, `SectorETFProxyMapper` broadcasts each `source_id` onto liquid investable ETF proxies (e.g., `USO`/`XLE` or `XLI`) so any downstream `ASSET`-scoped pipeline consumes them uniformly.

---

## Further Reading

- **[Data Connectors User Guide](../user-guide/data-connectors.md)** — installation extras (`[microstructure]`, `[crypto]`, `[all-exogenous]`), free vs. paid endpoints, and practical ingestion code.
- **[Data Connector API Reference](../api/data-connector.md)** & **[Features API Reference](../api/features.md)** — full class signatures for every client, mapper, and aligner.
- **[Academic Papers & References](../references/papers.md#cont-ofi-2014)** — Cont–Kukanov–Stoikov (2014), Easley–López de Prado–O'Hara (2012), and bitemporal alignment literature.
